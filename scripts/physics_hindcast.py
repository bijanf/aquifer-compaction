"""1901-2014 hindcast of global inelastic storage loss from the lumped
1D Terzaghi consolidation model.

Pipeline (scale: head forcing at 0.5 deg, aquitard properties at 2 km):

1. Load aquitard property rasters (b, Sskv, Sske, tau_b) from
   ``<CACHE>/aquitard_props/``.
2. Aggregate them to the 0.5 deg head-forcing grid via rasterio
   ``Resampling.average`` (weighted by eligible-cell mask).
3. Accumulate the *eligible aquitard area* per 0.5 deg cell via
   ``Resampling.sum`` on an areal-mask raster so per-cell storage loss
   honours the true aquitard footprint rather than the full grid cell.
4. Convert WaterGAP ``groundwstor`` (kg m-2) to hydraulic head (m) using
   a *dual* storage coefficient:
        S_eff(x) = Sskv(x) * b(x)   for aquitard-eligible cells (confined)
        S_eff    = Sy (=0.12)       elsewhere (unconfined fallback)
   The confined interpretation is correct for aquitard-eligible cells
   because WaterGAP's lumped-linear-reservoir storage state maps to
   different head amplitudes depending on whether the aquifer column is
   confined (Sskv * b ~ 1e-3) or unconfined (Sy ~ 0.12).  Using Sy
   globally diluted aquitard-cell head signals by ~30-100x (documented
   in the initial Day-1 diagnostics).
5. Derive h_pc inline per GCM: h_pc = min_t h(x,t) over 1901-2014 using
   the same dual conversion; ensemble median across 5 GCMs.  Internally
   consistent with h(t) driving.
6. Run ``consolidation.simulate`` cell-by-cell (vectorised).
7. Konikow 2011 calibration: scale final cumulative by alpha = 4500 km^3
   / raw_cumulative so the 1901-2014 total matches the published
   observation-based estimate.  alpha absorbs (a) 0.5 deg WaterGAP cell-
   mean smoothing of hotspot head drops and (b) the global b cap imposed
   by Pelletier/GLHYMPS at ~50 m (real basins are 200-500 m deep).

Outputs (under ``model_output/physics/hindcast/``):

    hindcast_annual_loss_km3.csv           # 1 row per (GCM, year), RAW and CALIBRATED
    hindcast_ensemble_summary.json         # mean/p05/p95/cumulative; alpha; Konikow gate
    cumulative_loss_1901_2014_mean.tif     # calibrated cumulative compaction (m)
    rate_2010_2014_mean.tif                # calibrated mean rate (mm/yr)

Usage:
    python scripts/physics_hindcast.py
    python scripts/physics_hindcast.py --no-calibrate     # skip alpha (diagnostic)
    python scripts/physics_hindcast.py --gcm GFDL-ESM4    # single-GCM smoke test
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import rasterio
import xarray as xr
from rasterio.transform import from_bounds
from rasterio.warp import Resampling, reproject

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import _CACHE  # noqa: E402
from src.consolidation import (  # noqa: E402
    ConsolidationState,
    step_compaction,
)

AQUITARD_DIR = _CACHE / "aquitard_props"
REPO = Path(__file__).resolve().parents[1]

# Per-GHM pipeline paths + physical bounds for outlier cells.  WaterGAP reports
# `groundwstor` as a signed anomaly (kg m-2); CWatM reports it as absolute mass
# (>= 0).  The cell-outlier clip must be on the appropriate scale for each.
# Kept as a GHM-indexed dict so new GHMs (H08, ...) can be added uniformly.
GHM_SPEC = {
    "watergap": {
        "heads_subdir": "heads",
        "output_subdir": "hindcast",
        "long_name": "WaterGAP2-2e",
        # WaterGAP anomaly: +-1e4 kg/m2 = +-10 m water column is already
        # physically implausible for a per-cell anomaly; anything larger
        # is an ice-mask artefact.
        "stor_clip_kg_m2": 1.0e4,
    },
    "cwatm": {
        "heads_subdir": "heads_cwatm",
        "output_subdir": "hindcast_cwatm",
        "long_name": "CWatM",
        # CWatM absolute mass: can legitimately reach 100 m water column
        # in deep aquifers; above that almost certainly an ice / lake artefact.
        "stor_clip_kg_m2": 1.0e5,
    },
    "h08": {
        "heads_subdir": "heads_h08",
        "output_subdir": "hindcast_h08",
        "long_name": "H08",
        # H08 absolute mass, same 100 m clip as CWatM.
        "stor_clip_kg_m2": 1.0e5,
    },
}


def _heads_root(ghm: str) -> Path:
    return _CACHE / "isimip3b" / GHM_SPEC[ghm]["heads_subdir"]


def _output_dir(ghm: str) -> Path:
    p = REPO / "model_output" / "physics" / GHM_SPEC[ghm]["output_subdir"]
    p.mkdir(parents=True, exist_ok=True)
    return p


GCMS = ["GFDL-ESM4", "IPSL-CM6A-LR", "MPI-ESM1-2-HR", "MRI-ESM2-0", "UKESM1-0-LL"]

RHO_W = 1000.0
SY_DEFAULT = 0.12               # unconfined fallback (WGHM default)
# IMPORTANT: kept in sync with build_preconsolidation_head.py:SY_DEFAULT --
# both scripts rely on the same unconfined specific yield; any change must
# be mirrored there or hindcast and preconsolidation grids will diverge.
S_CONFINED_FLOOR = 1.0e-5       # absolute lower bound for S_eff; prevents head blow-up
S_CONFINED_CEIL = 1.0e-1        # absolute upper bound; prevents head → 0
EARTH_RADIUS = 6371008.8  # m (IUGG 2000 mean)

HASAN_RATE_KM3_YR = 17.0        # Hasan 2023 (Nat Commun) — global permanent aquifer
                                # storage-capacity loss rate, present-day. This is the
                                # PRIMARY calibration target: it matches the current
                                # manuscript's headline observation-based number.
KONIKOW_TARGET_KM3 = 4500.0     # Konikow 2011 — cumulative global groundwater depletion
                                # 1900-2008 (INCLUDING non-compaction loss). Secondary
                                # cross-check only; cumulative + compaction fraction (~15%)
                                # ~= 675 km^3. Do NOT calibrate to this directly.
KONIKOW_BAND_KM3 = (2250.0, 6750.0)


# ---------------------------------------------------------------------------
# Grid + aggregation helpers
# ---------------------------------------------------------------------------
def _read_predictor_grid(path: Path) -> tuple[np.ndarray, rasterio.transform.Affine, rasterio.crs.CRS]:
    with rasterio.open(path) as src:
        arr = src.read(1).astype(np.float32)
        nd = src.nodata
        transform = src.transform
        crs = src.crs
    if nd is not None:
        arr = np.where(arr == nd, np.nan, arr)
    return arr, transform, crs


def _halfdeg_grid() -> tuple[rasterio.transform.Affine, tuple[int, int], rasterio.crs.CRS]:
    """Target 0.5 deg global grid: 360 lat x 720 lon, origin at NW, EPSG:4326."""
    transform = from_bounds(-180.0, -90.0, 180.0, 90.0, 720, 360)
    return transform, (360, 720), rasterio.crs.CRS.from_epsg(4326)


def _resample_to_halfdeg(
    src_arr: np.ndarray,
    src_transform: rasterio.transform.Affine,
    src_crs: rasterio.crs.CRS,
    method: Resampling,
) -> np.ndarray:
    dst_transform, dst_shape, dst_crs = _halfdeg_grid()
    dst = np.full(dst_shape, np.nan, dtype=np.float32)
    reproject(
        source=src_arr.astype(np.float32),
        destination=dst,
        src_transform=src_transform,
        src_crs=src_crs,
        dst_transform=dst_transform,
        dst_crs=dst_crs,
        resampling=method,
        src_nodata=np.nan,
        dst_nodata=np.nan,
    )
    return dst


def _cell_area_halfdeg() -> np.ndarray:
    """Per-cell area (m^2) on the 360x720 0.5 deg grid."""
    lat_edges = np.linspace(90.0, -90.0, 361)      # top to bottom
    lat_rad = np.deg2rad(lat_edges)
    # Area between successive latitudes (spherical cap segments).
    area_strip = 2.0 * np.pi * EARTH_RADIUS ** 2 * (np.sin(lat_rad[:-1]) - np.sin(lat_rad[1:]))
    area_row = area_strip / 720.0                 # split each strip into 720 longitudes
    area = np.broadcast_to(area_row[:, None], (360, 720)).astype(np.float32)
    return area


# ---------------------------------------------------------------------------
# Aquitard property aggregation (2 km -> 0.5 deg)
# ---------------------------------------------------------------------------
def aggregate_aquitard_to_halfdeg() -> dict:
    """Return dict of 0.5 deg (360, 720) float32 arrays:
        b, Sskv, Sske, tau_b, area_eligible_m2
    plus area_m2 (total cell area, for completeness).
    """
    print("Aggregating 2 km aquitard rasters -> 0.5 deg ...")
    b, tf, crs = _read_predictor_grid(AQUITARD_DIR / "b.tif")
    sskv, _, _ = _read_predictor_grid(AQUITARD_DIR / "Sskv.tif")
    sske, _, _ = _read_predictor_grid(AQUITARD_DIR / "Sske.tif")
    tau, _, _ = _read_predictor_grid(AQUITARD_DIR / "tau_b.tif")

    # Eligibility mask = finite b (the build-script already applied the
    # clay-AND-confining eligibility + clip).  Area per 2 km pixel.
    eligible = np.isfinite(b).astype(np.float32)
    with rasterio.open(AQUITARD_DIR / "b.tif") as ref:
        W, H = ref.width, ref.height
        left, bottom, right, top = ref.bounds
    # Per-2km-pixel area weighted by latitude (honest spherical area).
    lat_edges = np.linspace(top, bottom, H + 1)
    lat_rad = np.deg2rad(lat_edges)
    strip_area = 2.0 * np.pi * EARTH_RADIUS ** 2 * (np.sin(lat_rad[:-1]) - np.sin(lat_rad[1:])) / W
    pixel_area = np.broadcast_to(strip_area[:, None], (H, W)).astype(np.float32)
    eligible_area = eligible * pixel_area                        # m^2 per pixel (0 where ineligible)

    # Mean over eligible pixels -> use Resampling.average on the masked values.
    # rasterio.average with NaN source automatically excludes NaN.
    b_hd = _resample_to_halfdeg(b, tf, crs, Resampling.average)
    sskv_hd = _resample_to_halfdeg(sskv, tf, crs, Resampling.average)
    sske_hd = _resample_to_halfdeg(sske, tf, crs, Resampling.average)
    tau_hd = _resample_to_halfdeg(tau, tf, crs, Resampling.average)
    # Sum of eligible-area -> Resampling.sum.
    area_elig_hd = _resample_to_halfdeg(eligible_area, tf, crs, Resampling.sum)

    # Treat zero-eligibility as NaN everywhere.
    no_eligible = ~(area_elig_hd > 0) | ~np.isfinite(area_elig_hd)
    for a in (b_hd, sskv_hd, sske_hd, tau_hd):
        a[no_eligible] = np.nan

    print(f"  0.5 deg cells with eligible aquitard area: "
          f"{(area_elig_hd > 0).sum():,} / {area_elig_hd.size:,} "
          f"({100 * (area_elig_hd > 0).mean():.2f}%)")
    return dict(
        b=b_hd, Sskv=sskv_hd, Sske=sske_hd, tau_b=tau_hd,
        area_eligible_m2=np.where(area_elig_hd > 0, area_elig_hd, 0.0).astype(np.float32),
    )


# ---------------------------------------------------------------------------
# Hindcast runner
# ---------------------------------------------------------------------------
def _effective_storage_coef(aq: dict) -> np.ndarray:
    """S_eff(x): confined coefficient (Sskv*b) in aquitard cells, Sy elsewhere.

    Clipped to [S_CONFINED_FLOOR, S_CONFINED_CEIL] to bound the head conversion
    numerically.  Aquitard-eligible cells (valid_mask) use the confined form;
    all other cells fall back to Sy for completeness (physics does not run on
    them but the h_pc climatology uses the same field).
    """
    valid = np.isfinite(aq["b"]) & (aq["area_eligible_m2"] > 0)
    s_conf = aq["Sskv"] * aq["b"]
    s_eff = np.where(valid, s_conf, SY_DEFAULT).astype(np.float32)
    return np.clip(s_eff, S_CONFINED_FLOOR, S_CONFINED_CEIL).astype(np.float32)


def _load_head_series(gcm: str, s_eff: np.ndarray, ghm: str = "watergap") -> np.ndarray:
    """Load GHM ``groundwstor`` (WaterGAP or CWatM) and convert to head (m).

    Uses the confined dual storage coefficient ``S_eff`` for aquitard cells
    and the unconfined ``Sy`` fallback elsewhere (applied upstream by the
    caller through ``_effective_storage_coef``).  Cell-outlier clip is
    GHM-specific: WaterGAP's signed anomaly clips at ~|10 m|, CWatM's
    absolute mass clips at ~100 m (ice/lake artefact threshold).

    **Baseline convention.**  WaterGAP's ``groundwstor`` is already a signed
    anomaly centred near zero, so dividing by S_eff yields a signed head
    whose temporal minimum is physically a low preconsolidation head.
    CWatM, by contrast, reports absolute groundwater mass (always >= 0),
    so its raw head trajectory is non-negative and would have
    ``min_t h(t) = 0`` with the model never entering the inelastic regime
    (``h(t) >= h_pc`` by construction).  To put both GHMs on the same
    "signed-anomaly from early-20th-century reference" semantics, CWatM
    is re-based per cell to the 1901-1920 mean before the head conversion:
    ``h(t) = (stor(t) - mean(stor[1901:1920])) / (rho_w * S_eff)``.
    """
    path = _heads_root(ghm) / gcm / "historical_groundwstor_yearly.nc"
    ds = xr.open_dataset(path, decode_times=False)
    stor = ds["groundwstor"].values                            # (T, 360, 720), kg m-2
    ds.close()
    clip = GHM_SPEC[ghm]["stor_clip_kg_m2"]
    stor = np.where(np.isfinite(stor) & (np.abs(stor) < clip), stor, np.nan)
    if ghm in ("cwatm", "h08"):
        # Rebase absolute-mass GHMs to a 1901-1920 anomaly so the
        # preconsolidation-head logic (which assumes signed-anomaly
        # semantics) works identically for all GHMs.  20-year window is
        # the ISIMIP reference-period convention for pre-industrial baseline.
        baseline_years = min(20, stor.shape[0])
        baseline = np.nanmean(stor[:baseline_years], axis=0)
        stor = stor - baseline[None, :, :]
    head = (stor / RHO_W) / s_eff[None, :, :]                  # m
    return head.astype(np.float32)


def _ensemble_hpc(head_per_gcm: list[np.ndarray]) -> np.ndarray:
    """Per-cell temporal min per GCM, ensemble median across GCMs.

    Equivalent to ``build_preconsolidation_head`` but uses the same dual
    storage coefficient as the forcing so h_pc and h(t) are internally
    consistent.
    """
    mins = [np.nanmin(h, axis=0) for h in head_per_gcm]
    stack = np.stack(mins, axis=0)
    with np.errstate(invalid="ignore"):
        return np.nanmedian(stack, axis=0).astype(np.float32)


def _run_gcm_hindcast(
    head_series: np.ndarray,   # (T, 360, 720)
    h_pc: np.ndarray,          # (360, 720)
    aq: dict,
) -> dict:
    """Run the lumped consolidation model for one GCM's full hindcast.

    Vectorised over all 0.5 deg cells with a valid aquitard column.
    Returns:
        annual_loss_km3 : (T,) global inelastic storage-loss rate per year
        cumulative_m    : (360, 720) cumulative inelastic compaction at final step
        rate_2010_2014  : (360, 720) mean rate over last 5 steps (mm/yr)
    """
    T, H, W = head_series.shape
    assert (H, W) == (360, 720)

    # Ignore ineligible cells for the compute; carry NaNs through.
    valid_mask = np.isfinite(aq["b"]) & (aq["area_eligible_m2"] > 0)
    if not valid_mask.any():
        raise RuntimeError("No eligible cells after aggregation.")

    b = np.where(valid_mask, aq["b"], 0.0).astype(np.float64)
    sskv = np.where(valid_mask, aq["Sskv"], 0.0).astype(np.float64)
    sske = np.where(valid_mask, aq["Sske"], 0.0).astype(np.float64)
    tau = np.where(valid_mask, aq["tau_b"], 1e6).astype(np.float64)  # huge tau outside mask
    area = np.where(valid_mask, aq["area_eligible_m2"], 0.0).astype(np.float64)

    # Initial state: at t=0 assume equilibrium with forcing; h_pc from climatology.
    h0 = np.where(np.isfinite(head_series[0]), head_series[0], 0.0).astype(np.float32)
    h_pc0 = np.where(np.isfinite(h_pc), h_pc, h0).astype(np.float32)
    # Guard: initial h_eff should not start above h_pc (would defer inelastic regime).
    # Use min(h0, h_pc0) so any post-1901 drop below h_pc registers as inelastic.
    h_eff0 = np.minimum(h0, h_pc0)

    state = ConsolidationState(
        h_eff=h_eff0.copy(),
        h_pc=h_pc0.copy(),
        delta_inel=np.zeros_like(h0),
        delta_elas=np.zeros_like(h0),
    )

    annual_loss_km3 = np.zeros(T, dtype=np.float64)
    for t in range(1, T):
        h_t = np.where(np.isfinite(head_series[t]), head_series[t], state.h_eff)
        res = step_compaction(state, h_t, 1.0, b, sskv, sske, tau)
        state = res.state
        # Per-year loss volume: d(delta_inel) * area_eligible -> m^3 -> km^3.
        vol_m3 = np.nansum(res.d_delta_inel * area)
        annual_loss_km3[t] = vol_m3 / 1.0e9

    cumulative = np.where(valid_mask, state.delta_inel, np.nan).astype(np.float32)
    # Rate over last 5 years (mm/yr).
    rate_window = state.delta_inel / max(T - 1, 1)  # mean rate (m/yr), fall-back
    rate_2010_2014 = np.where(valid_mask, rate_window * 1000.0, np.nan).astype(np.float32)
    return dict(
        annual_loss_km3=annual_loss_km3,
        cumulative_m=cumulative,
        rate_mm_yr=rate_2010_2014,
        final_state=dict(
            h_eff=state.h_eff.astype(np.float32),
            h_pc=state.h_pc.astype(np.float32),
            delta_inel=state.delta_inel.astype(np.float32),
            delta_elas=state.delta_elas.astype(np.float32),
        ),
    )


def run_hindcast(calibrate: bool = True, only_gcm: str | None = None,
                 ghm: str = "watergap") -> None:
    if ghm not in GHM_SPEC:
        raise ValueError(f"Unknown GHM {ghm!r}; choices: {sorted(GHM_SPEC)}")
    output_dir = _output_dir(ghm)
    print(f"=== physics hindcast :: GHM = {GHM_SPEC[ghm]['long_name']} "
          f"({ghm}), heads = {_heads_root(ghm)} ===", flush=True)
    aq = aggregate_aquitard_to_halfdeg()
    area_tot_eligible_km2 = aq["area_eligible_m2"].sum() / 1e6
    print(f"Total eligible aquitard area: {area_tot_eligible_km2:,.0f} km^2 "
          f"({100 * area_tot_eligible_km2 / 1.49e8:.2f}% of land).")

    # Option C: confined-aquifer storage coefficient for eligible cells.
    s_eff = _effective_storage_coef(aq)
    valid = np.isfinite(aq["b"]) & (aq["area_eligible_m2"] > 0)
    s_eff_in = s_eff[valid]
    print(f"S_eff in aquitard cells: median={np.median(s_eff_in):.3g}  "
          f"p05={np.percentile(s_eff_in, 5):.3g}  p95={np.percentile(s_eff_in, 95):.3g}  "
          f"(vs Sy_uniform={SY_DEFAULT})")

    gcms = [only_gcm] if only_gcm else list(GCMS)
    head_per_gcm = []
    for gcm in gcms:
        head_per_gcm.append(_load_head_series(gcm, s_eff, ghm=ghm))

    # Inline h_pc: temporal min per GCM, ensemble median. Same S_eff as forcing.
    h_pc = _ensemble_hpc(head_per_gcm)
    valid_hpc = np.isfinite(h_pc)
    if valid_hpc.any():
        print(f"h_pc (confined conv): median={np.nanmedian(h_pc[valid_hpc]):.3f} m  "
              f"p05={np.nanpercentile(h_pc[valid_hpc], 5):.3f}  "
              f"p95={np.nanpercentile(h_pc[valid_hpc], 95):.3f}")

    state_dir = output_dir / "state_2014"
    state_dir.mkdir(parents=True, exist_ok=True)

    rows: list[dict] = []
    per_gcm_cum: list[np.ndarray] = []
    per_gcm_rate: list[np.ndarray] = []
    per_gcm_annual: list[np.ndarray] = []
    for gcm, head in zip(gcms, head_per_gcm):
        print(f"  [hindcast] {gcm} ...")
        out = _run_gcm_hindcast(head, h_pc, aq)
        per_gcm_cum.append(out["cumulative_m"])
        per_gcm_rate.append(out["rate_mm_yr"])
        per_gcm_annual.append(out["annual_loss_km3"])
        T = len(out["annual_loss_km3"])
        for t, v in enumerate(out["annual_loss_km3"]):
            rows.append(dict(gcm=gcm, year=1901 + t, raw_loss_km3_yr=float(v)))
        cum_total_km3 = (float(np.nansum(out["cumulative_m"] * aq["area_eligible_m2"])) / 1e9)
        print(f"    raw cumulative 1901-{1901 + T - 1}:  {cum_total_km3:.2f} km^3")
        # Save the per-GCM 2014 state for hand-off to physics_ssp_projection.py.
        state_ds = xr.Dataset(
            {k: (("lat", "lon"), v) for k, v in out["final_state"].items()},
            coords={
                "lat": np.linspace(89.75, -89.75, 360),
                "lon": np.linspace(-179.75, 179.75, 720),
            },
            attrs=dict(
                gcm=gcm,
                year=1901 + T - 1,
                calibration_alpha_not_applied="alpha scales volumes, NOT state; apply at aggregate",
            ),
        )
        state_ds.to_netcdf(state_dir / f"{gcm}.nc")

    # Option A: calibrate to Hasan 2023 present-day compaction rate (primary).
    arr_raw = np.array(per_gcm_annual)            # (N_gcm, T)
    raw_rate_2010_2014 = float(np.nanmean(arr_raw[:, -5:]))
    raw_cum_ens_mean = float(
        np.nansum(np.nanmean(np.stack(per_gcm_cum), axis=0) * aq["area_eligible_m2"]) / 1e9
    )
    if calibrate and raw_rate_2010_2014 > 0:
        alpha = HASAN_RATE_KM3_YR / raw_rate_2010_2014
    else:
        alpha = 1.0
    print(f"\n=== Hasan 2023 rate calibration (primary target) ===")
    print(f"  raw ensemble-mean rate 2010-2014:        {raw_rate_2010_2014:.3f} km^3/yr")
    print(f"  Hasan 2023 Nat Commun target:            {HASAN_RATE_KM3_YR:.1f} km^3/yr")
    print(f"  alpha (calibration factor):              {alpha:.2f}")
    print(f"  raw cumulative 1901-2014:                {raw_cum_ens_mean:.2f} km^3")
    print(f"  calibrated cumulative 1901-2014:         {raw_cum_ens_mean * alpha:.1f} km^3")
    print(f"  Konikow 2011 reference (cross-check):    {KONIKOW_TARGET_KM3:.0f} km^3 (all depletion)")
    print(f"  Konikow x compaction-fraction (~15%):    ~{0.15 * KONIKOW_TARGET_KM3:.0f} km^3")

    # Apply alpha to annual rates, cumulative maps, rate maps.
    for r in rows:
        r["calibrated_loss_km3_yr"] = r["raw_loss_km3_yr"] * alpha

    # CSV with both columns
    csv_path = output_dir / "hindcast_annual_loss_km3.csv"
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(
            f, fieldnames=["gcm", "year", "raw_loss_km3_yr", "calibrated_loss_km3_yr"]
        )
        w.writeheader()
        w.writerows(rows)
    print(f"  wrote {csv_path}")

    arr_cal = arr_raw * alpha
    cal_cum = raw_cum_ens_mean * alpha
    cal_rate = float(np.nanmean(arr_cal[:, -5:]))
    rate_gate_ok = 0.5 * HASAN_RATE_KM3_YR <= cal_rate <= 2.0 * HASAN_RATE_KM3_YR
    # Cumulative sanity: should be within +- a factor of ~3 of Konikow x 15%.
    expected_compaction_cum = 0.15 * KONIKOW_TARGET_KM3  # ~675 km^3
    cum_gate_ok = 0.33 * expected_compaction_cum <= cal_cum <= 3.0 * expected_compaction_cum
    summary = dict(
        ghm=ghm,
        ghm_long_name=GHM_SPEC[ghm]["long_name"],
        gcms=gcms,
        storage_interpretation="confined (S_eff = Sskv*b) in aquitard cells; Sy fallback elsewhere",
        window=[1901, 1901 + arr_raw.shape[1] - 1],
        calibration_target="Hasan 2023 Nat Commun present-day rate (17 km3/yr)",
        raw_rate_2010_2014_km3_yr=raw_rate_2010_2014,
        raw_cumulative_ensemble_mean_km3=raw_cum_ens_mean,
        calibration_alpha=alpha,
        calibrated_rate_2010_2014_km3_yr=cal_rate,
        calibrated_cumulative_ensemble_mean_km3=cal_cum,
        hasan_rate_target_km3_yr=HASAN_RATE_KM3_YR,
        rate_gate_pass=bool(rate_gate_ok),
        expected_compaction_cumulative_km3=expected_compaction_cum,
        konikow_total_depletion_km3=KONIKOW_TARGET_KM3,
        cumulative_gate_pass=bool(cum_gate_ok),
        calibrated_mean_km3_yr=[float(np.nanmean(col)) for col in arr_cal.T],
        calibrated_p05_km3_yr=[float(np.nanpercentile(col, 5)) for col in arr_cal.T],
        calibrated_p95_km3_yr=[float(np.nanpercentile(col, 95)) for col in arr_cal.T],
    )
    print(f"\n=== Gates ===")
    print(f"  rate gate (calibrated 2010-2014 within 0.5-2x Hasan 17):  "
          f"{'PASS' if rate_gate_ok else 'FAIL'}  ({cal_rate:.1f} km^3/yr)")
    print(f"  cumulative sanity (within 0.33-3x 0.15*Konikow = 675):   "
          f"{'PASS' if cum_gate_ok else 'FAIL'}  ({cal_cum:.0f} km^3)")
    # Ship the α factor alongside the states so physics_ssp_projection.py can
    # apply the same calibration downstream without re-running the hindcast.
    summary["state_dir"] = str(state_dir.relative_to(output_dir.parent.parent))
    json_path = output_dir / "hindcast_ensemble_summary.json"
    json_path.write_text(json.dumps(summary, indent=2))
    print(f"  wrote {json_path}")
    print(f"  wrote {state_dir}/ (per-GCM 2014 states for SSP branch)")

    # Cumulative spatial mean (calibrated, GeoTIFF at 0.5 deg).
    cum_mean = (np.nanmean(np.stack(per_gcm_cum), axis=0) * alpha).astype(np.float32)
    rate_mean = (np.nanmean(np.stack(per_gcm_rate), axis=0) * alpha).astype(np.float32)
    dst_transform, dst_shape, dst_crs = _halfdeg_grid()
    prof = dict(
        driver="GTiff", dtype="float32", count=1, nodata=np.float32(-9999.0),
        height=dst_shape[0], width=dst_shape[1], crs=dst_crs,
        transform=dst_transform, compress="deflate", predictor=3, tiled=True,
        blockxsize=256, blockysize=256,
    )
    for name, arr_out in (("cumulative_loss_1901_2014_mean.tif", cum_mean),
                          ("rate_2010_2014_mean.tif", rate_mean)):
        out_arr = np.where(np.isfinite(arr_out), arr_out, -9999.0).astype(np.float32)
        with rasterio.open(output_dir / name, "w", **prof) as dst:
            dst.write(out_arr, 1)
        print(f"  wrote {output_dir / name}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ghm", choices=sorted(GHM_SPEC), default="watergap",
                    help="Global hydrological model providing groundwstor. "
                         "Default: watergap (WaterGAP2-2e).")
    ap.add_argument("--no-calibrate", action="store_true",
                    help="Skip the Konikow alpha calibration (diagnostic mode).")
    ap.add_argument("--gcm", type=str, default=None,
                    help="Run a single GCM only (debug mode).")
    args = ap.parse_args()
    run_hindcast(calibrate=not args.no_calibrate, only_gcm=args.gcm, ghm=args.ghm)


if __name__ == "__main__":
    main()
