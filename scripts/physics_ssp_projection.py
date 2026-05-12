"""2015-2100 SSP projection of the physics-based storage-loss model.

Hand-off pipeline from ``physics_hindcast.py``:

1. Load aggregated 2 km -> 0.5 deg aquitard properties (same as hindcast).
2. Load the per-GCM 2014 consolidation state saved by the hindcast
   (``model_output/physics/hindcast/state_2014/<GCM>.nc``).
3. Load the per (GCM, SSP) head series from
   ``<CACHE>/isimip3b/heads/<GCM>/<ssp>_groundwstor_yearly.nc``, convert
   to head using the same dual S_eff as the hindcast, and run
   ``consolidation.simulate`` forward 2015-2100 initialised from the
   hindcast state.
4. Apply the hindcast's Hasan-2023 calibration factor alpha to volumes.
5. Write per-GCM per-SSP time series, ensemble aggregates, cumulative
   maps, and a JSON summary.

The hand-off preserves:
    * the preconsolidation head h_pc built from historical 1901-2014
      (the future is compared against the historical minimum);
    * the effective mid-aquitard head h_eff at 2014;
    * the cumulative inelastic/elastic compaction state at 2014.

That means any legacy compaction still in transit through the aquitard
delay keeps propagating through 2015-2100 even if future head decline
slows — the *committed* subsidence signal that static RF cannot capture.

Usage:
    python scripts/physics_ssp_projection.py
    python scripts/physics_ssp_projection.py --ssp ssp126
    python scripts/physics_ssp_projection.py --gcm GFDL-ESM4 --ssp ssp585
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

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import _CACHE  # noqa: E402
from src.consolidation import ConsolidationState, step_compaction  # noqa: E402
from scripts.physics_hindcast import (  # noqa: E402
    GCMS,
    GHM_SPEC,
    _effective_storage_coef,
    _halfdeg_grid,
    _heads_root,
    _output_dir as _hindcast_output_dir,
    aggregate_aquitard_to_halfdeg,
)

SSPS = ["ssp126", "ssp370", "ssp585"]
REPO = Path(__file__).resolve().parents[1]
# HINDCAST_DIR / STATE_DIR / HINDCAST_JSON / OUTPUT_DIR / PER_MODEL_DIR are
# resolved per-GHM inside run_projection() (see _ghm_paths) because the
# hindcast output directory differs between WaterGAP and CWatM.
DEMAND_ROOT = _CACHE / "isimip3b" / "demand"
POP_ROOT = _CACHE / "isimip3b" / "pop"


def _ghm_paths(ghm: str, cascade: bool) -> dict[str, Path]:
    """Resolve per-GHM hindcast input + SSP output directories.

    Under WaterGAP the SSP output lands in model_output/physics/ssp/
    (or ssp_cascade/) for backward compatibility with downstream plotters.
    Under any other GHM we postfix the directory with `_<ghm>`.
    """
    hindcast_dir = _hindcast_output_dir(ghm)
    state_dir = hindcast_dir / "state_2014"
    hindcast_json = hindcast_dir / "hindcast_ensemble_summary.json"
    if ghm == "watergap":
        ssp_subdir = "ssp_cascade" if cascade else "ssp"
    else:
        ssp_subdir = f"ssp_cascade_{ghm}" if cascade else f"ssp_{ghm}"
    output_dir = REPO / "model_output" / "physics" / ssp_subdir
    output_dir.mkdir(parents=True, exist_ok=True)
    per_model_dir = output_dir / "per_model"
    per_model_dir.mkdir(parents=True, exist_ok=True)
    return dict(
        hindcast_dir=hindcast_dir,
        state_dir=state_dir,
        hindcast_json=hindcast_json,
        output_dir=output_dir,
        per_model_dir=per_model_dir,
    )

RHO_W = 1000.0

# Socio-economic cascade sensitivity (Gemini Option A, refined): amplify
# post-2014 head anomaly by the SSP population ratio (2041-2060/1995-2014)
# multiplied by the WaterGAP2-2e ptotwwgw demand ratio.  Population varies
# meaningfully across SSPs (SSP3-7.0 has the largest growth under regional-
# rivalry) while WaterGAP-2015soc-frozen demand ratios are ~1.003 (climate
# signal only), so the cascade is dominated by pop_ratio in practice.
# Linear ramp 2015 -> 2050 then constant.  Cap at 3x to avoid spurious
# amplification in sparsely populated cells.
CASCADE_RAMP_YEARS = 35
CASCADE_CAP = 3.0


def _load_hindcast_calib(hindcast_json: Path) -> tuple[float, float]:
    """Return (alpha_hindcast, hindcast_reference_rate_km3_yr).

    The reference rate is Hasan-2023's 17 km^3/yr (the hindcast's 2010-2014
    calibrated mean).  This is the anchor against which we renormalise the
    SSP branch so the histsoc -> 2015soc-from-histsoc forcing-dataset
    shift does not leak into absolute projection numbers.
    """
    if not hindcast_json.exists():
        raise FileNotFoundError(
            f"{hindcast_json} missing. Run physics_hindcast.py --ghm <ghm> "
            "before projecting."
        )
    data = json.loads(hindcast_json.read_text())
    alpha = float(data["calibration_alpha"])
    ref_rate = float(data["calibrated_rate_2010_2014_km3_yr"])
    return alpha, ref_rate


def _load_state(gcm: str, state_dir: Path) -> ConsolidationState:
    path = state_dir / f"{gcm}.nc"
    if not path.exists():
        raise FileNotFoundError(
            f"{path} missing. Re-run physics_hindcast.py --ghm <ghm> to write "
            "per-GCM states."
        )
    ds = xr.open_dataset(path)
    state = ConsolidationState(
        h_eff=ds["h_eff"].values.astype(np.float64),
        h_pc=ds["h_pc"].values.astype(np.float64),
        delta_inel=ds["delta_inel"].values.astype(np.float64),
        delta_elas=ds["delta_elas"].values.astype(np.float64),
    )
    ds.close()
    return state


def _load_ssp_head_series(
    gcm: str, ssp: str, s_eff: np.ndarray, ghm: str = "watergap",
    hist_baseline: np.ndarray | None = None,
    h08_splice_bias: np.ndarray | None = None,
) -> np.ndarray:
    """Load future SSP ``groundwstor`` and convert to head (m).

    Per-GHM handling:
    - WaterGAP2-2e: signed anomaly, no rebase needed.
    - CWatM: absolute mass, rebased by subtracting the 1901-1920 per-cell
      historical mean (passed in as ``hist_baseline``).
    - H08: absolute mass, forced by the ``2015soc`` (not `2015soc-from-
      histsoc`) variant, so the future trajectory is NOT continuous with
      the rebased histsoc hindcast at 2014/2015.  We splice by computing
      a per-cell bias = mean(histsoc[2010:2014]) - mean(2015soc[2010:2014])
      from the paired historical files (``hist_baseline`` carries the
      1901-1920 rebasing; ``h08_splice_bias`` carries the socio-economic
      continuity correction) and add both to the future series.
    """
    path = _heads_root(ghm) / gcm / f"{ssp}_groundwstor_yearly.nc"
    if not path.exists():
        stager = ("scripts/isimip3b_stage_heads.py" if ghm == "watergap"
                  else f"scripts/isimip3b_stage_heads_{ghm}.py")
        raise FileNotFoundError(
            f"{path} missing. Run {stager} {gcm} {ssp}."
        )
    ds = xr.open_dataset(path, decode_times=False)
    stor = ds["groundwstor"].values
    ds.close()
    clip = GHM_SPEC[ghm]["stor_clip_kg_m2"]
    stor = np.where(np.isfinite(stor) & (np.abs(stor) < clip), stor, np.nan)

    if ghm in ("cwatm", "h08"):
        if hist_baseline is None:
            raise RuntimeError(
                f"{ghm!r} future branch requires hist_baseline (1901-1920 "
                "mean) from the historical file for head continuity."
            )
        # Rebase absolute mass -> 1901-1920 anomaly (same as hindcast).
        stor = stor - hist_baseline[None, :, :]

    if ghm == "h08":
        if h08_splice_bias is None:
            raise RuntimeError(
                "H08 future branch requires h08_splice_bias (histsoc vs "
                "2015soc per-cell 2010-2014 mean difference) for 2014/2015 "
                "socio-economic continuity."
            )
        # Add the socio-economic-variant bias so the future series is
        # continuous with the histsoc-hindcast head at 2014/2015.
        stor = stor + h08_splice_bias[None, :, :]

    return ((stor / RHO_W) / s_eff[None, :, :]).astype(np.float32)


def _historical_baseline(gcm: str, ghm: str) -> np.ndarray | None:
    """For absolute-mass GHMs (CWatM, H08), return the 1901-1920 per-cell
    mean of ``groundwstor`` (kg m-2) from the historical file; else None.
    """
    if ghm not in ("cwatm", "h08"):
        return None
    path = _heads_root(ghm) / gcm / "historical_groundwstor_yearly.nc"
    if not path.exists():
        raise FileNotFoundError(f"{path} missing; stage historical first.")
    ds = xr.open_dataset(path, decode_times=False)
    stor = ds["groundwstor"].values
    ds.close()
    clip = GHM_SPEC[ghm]["stor_clip_kg_m2"]
    stor = np.where(np.isfinite(stor) & (np.abs(stor) < clip), stor, np.nan)
    n = min(20, stor.shape[0])
    return np.nanmean(stor[:n], axis=0).astype(np.float32)


def _h08_splice_bias(gcm: str) -> np.ndarray:
    """H08-specific: per-cell bias between histsoc and 2015soc over 2010-2014.

    We cannot use `2015soc-from-histsoc` for H08's future branch (ISIMIP3b
    did not provide that variant), so the future run under plain `2015soc`
    starts at a 2015 value that is NOT continuous with the histsoc-hindcast
    head at 2014.  The fix: add a per-cell DC offset to the future series
    equal to the histsoc-vs-2015soc mean-state difference averaged over
    2010-2014 (the last 5 historical years, where both variants overlap).
    """
    histsoc_path = _heads_root("h08") / gcm / "historical_groundwstor_yearly.nc"
    v2015_path = _heads_root("h08") / gcm / "historical_2015soc_groundwstor_yearly.nc"
    if not histsoc_path.exists() or not v2015_path.exists():
        raise FileNotFoundError(
            f"H08 splice anchor files missing for {gcm}: need both "
            f"{histsoc_path.name} and {v2015_path.name}. Re-run "
            "scripts/isimip3b_stage_heads_h08.py."
        )
    clip = GHM_SPEC["h08"]["stor_clip_kg_m2"]

    def _read_last5_mean(path: Path) -> np.ndarray:
        ds = xr.open_dataset(path, decode_times=False)
        stor = ds["groundwstor"].values
        ds.close()
        stor = np.where(np.isfinite(stor) & (np.abs(stor) < clip), stor, np.nan)
        # Last 5 years of the historical file = 2010-2014 (files run 1901-2014).
        return np.nanmean(stor[-5:], axis=0).astype(np.float32)

    histsoc_2010_14 = _read_last5_mean(histsoc_path)
    v2015_2010_14 = _read_last5_mean(v2015_path)
    bias = histsoc_2010_14 - v2015_2010_14  # add to 2015soc future -> ~histsoc
    return bias.astype(np.float32)


def _load_demand_ratio(gcm: str, ssp: str) -> np.ndarray | None:
    path = DEMAND_ROOT / gcm / f"{ssp}_demand_ratio.nc"
    if not path.exists():
        return None
    ds = xr.open_dataset(path, decode_times=False)
    r = ds["demand_ratio"].values.astype(np.float32)
    ds.close()
    r = np.where(np.isfinite(r) & (r >= 0.0) & (r <= 10.0), r, 1.0)
    return r


def _load_pop_ratio(ssp: str) -> np.ndarray | None:
    path = POP_ROOT / f"{ssp}_pop_ratio.nc"
    if not path.exists():
        return None
    ds = xr.open_dataset(path, decode_times=False)
    r = ds["pop_ratio"].values.astype(np.float32)
    ds.close()
    r = np.where(np.isfinite(r) & (r >= 0.0) & (r <= CASCADE_CAP), r, 1.0)
    return r


def _apply_cascade(head: np.ndarray, gcm: str, ssp: str) -> np.ndarray:
    """Amplify post-2014 head anomaly by the SSP socio-economic cascade.

    cascade_factor = clip(pop_ratio * demand_ratio, 0, CASCADE_CAP)
    where pop_ratio is SSP-specific (shared across GCMs) and demand_ratio
    is WaterGAP2-2e ptotwwgw future/historical.  Linear ramp 2015-2050,
    then held constant.  Cells with cascade_factor > 1 see amplified head
    decline -> more compaction; factor < 1 damps.
    """
    pop = _load_pop_ratio(ssp)
    dem = _load_demand_ratio(gcm, ssp)
    if pop is None and dem is None:
        return head
    if pop is None:
        cascade = dem
    elif dem is None:
        cascade = pop
    else:
        cascade = np.clip(pop * dem, 0.0, CASCADE_CAP).astype(np.float32)

    T = head.shape[0]
    t_idx = np.arange(T, dtype=np.float32)
    ramp = np.clip(t_idx / CASCADE_RAMP_YEARS, 0.0, 1.0)
    mult = 1.0 + (cascade[None, :, :] - 1.0) * ramp[:, None, None]
    head0 = head[0:1]
    anomaly = head - head0
    return (head0 + anomaly * mult).astype(np.float32)


def _run_ssp_one(
    state: ConsolidationState,
    head_series: np.ndarray,      # (T=86, 360, 720)
    aq: dict,
) -> dict:
    T, H, W = head_series.shape
    assert (H, W) == (360, 720)

    valid_mask = np.isfinite(aq["b"]) & (aq["area_eligible_m2"] > 0)
    b = np.where(valid_mask, aq["b"], 0.0).astype(np.float64)
    sskv = np.where(valid_mask, aq["Sskv"], 0.0).astype(np.float64)
    sske = np.where(valid_mask, aq["Sske"], 0.0).astype(np.float64)
    tau = np.where(valid_mask, aq["tau_b"], 1e6).astype(np.float64)
    area = np.where(valid_mask, aq["area_eligible_m2"], 0.0).astype(np.float64)

    annual_loss_km3 = np.zeros(T, dtype=np.float64)
    annual_rate_m = np.zeros((T, H, W), dtype=np.float32)

    # T=86 timesteps. t=0 is year 2015 (first forward step from 2014 state).
    # step_compaction advances from previous state to current timestep.
    for t in range(T):
        h_t = np.where(np.isfinite(head_series[t]), head_series[t], state.h_eff)
        res = step_compaction(state, h_t, 1.0, b, sskv, sske, tau)
        state = res.state
        vol_m3 = np.nansum(res.d_delta_inel * area)
        annual_loss_km3[t] = vol_m3 / 1.0e9
        annual_rate_m[t] = res.d_delta_inel.astype(np.float32)

    cumulative = np.where(valid_mask, state.delta_inel, np.nan).astype(np.float32)
    return dict(
        annual_loss_km3=annual_loss_km3,
        cumulative_m_at_2100=cumulative,
    )


def _write_halfdeg_tif(path: Path, arr: np.ndarray) -> None:
    dst_transform, dst_shape, dst_crs = _halfdeg_grid()
    prof = dict(
        driver="GTiff", dtype="float32", count=1, nodata=np.float32(-9999.0),
        height=dst_shape[0], width=dst_shape[1], crs=dst_crs,
        transform=dst_transform, compress="deflate", predictor=3, tiled=True,
        blockxsize=256, blockysize=256,
    )
    out = np.where(np.isfinite(arr), arr, -9999.0).astype(np.float32)
    with rasterio.open(path, "w", **prof) as dst:
        dst.write(out, 1)


def run_projection(only_gcm: str | None = None, only_ssp: str | None = None,
                   cascade: bool = False, ghm: str = "watergap") -> None:
    if ghm not in GHM_SPEC:
        raise ValueError(f"Unknown GHM {ghm!r}; choices: {sorted(GHM_SPEC)}")
    paths = _ghm_paths(ghm, cascade)
    output_dir = paths["output_dir"]
    per_model_dir = paths["per_model_dir"]
    print(f"=== physics SSP projection :: GHM = {GHM_SPEC[ghm]['long_name']} "
          f"({ghm}) ===", flush=True)
    _alpha_hind, ref_rate = _load_hindcast_calib(paths["hindcast_json"])
    print(f"Hindcast reference rate (2010-2014, calibrated): {ref_rate:.2f} km^3/yr")
    print(f"Cascade sensitivity: {'ON — amplifying post-2014 head anomaly by demand_ratio' if cascade else 'OFF — climate-only SSP forcing'}")
    print(f"Output dir: {output_dir}")
    aq = aggregate_aquitard_to_halfdeg()
    s_eff = _effective_storage_coef(aq)

    gcms = [only_gcm] if only_gcm else list(GCMS)
    ssps = [only_ssp] if only_ssp else list(SSPS)

    rows: list[dict] = []
    per_combo_cum: dict[tuple[str, str], np.ndarray] = {}
    per_combo_annual: dict[tuple[str, str], np.ndarray] = {}
    per_combo_raw_annual: dict[tuple[str, str], np.ndarray] = {}

    # First pass: run the physics, collect raw annual loss per (GCM, SSP).
    for gcm in gcms:
        state = _load_state(gcm, paths["state_dir"])
        baseline = _historical_baseline(gcm, ghm)  # None for WaterGAP
        splice_bias = _h08_splice_bias(gcm) if ghm == "h08" else None
        for ssp in ssps:
            print(f"  [project] {gcm}  {ssp} ...")
            try:
                head = _load_ssp_head_series(
                    gcm, ssp, s_eff, ghm=ghm, hist_baseline=baseline,
                    h08_splice_bias=splice_bias,
                )
            except FileNotFoundError as e:
                print(f"    SKIP — {e}")
                continue
            if cascade:
                head = _apply_cascade(head, gcm, ssp)
            state_init = ConsolidationState(
                h_eff=state.h_eff.copy(), h_pc=state.h_pc.copy(),
                delta_inel=state.delta_inel.copy(), delta_elas=state.delta_elas.copy(),
            )
            out = _run_ssp_one(state_init, head, aq)
            per_combo_cum[(gcm, ssp)] = out["cumulative_m_at_2100"]
            per_combo_raw_annual[(gcm, ssp)] = out["annual_loss_km3"]

    # Normalisation step: choose alpha_ssp so SSP-2015 ensemble mean matches
    # the hindcast's 2014 reference rate.  This absorbs the forcing-dataset
    # shift between histsoc (historical) and 2015soc-from-histsoc (future).
    first_year_raw = np.nanmean([
        per_combo_raw_annual[(g, s)][0]
        for (g, s) in per_combo_raw_annual
    ])
    if first_year_raw > 0:
        alpha = ref_rate / first_year_raw
    else:
        alpha = 1.0
    print(f"\nDual-alpha normalisation (committed-subsidence framing):")
    print(f"  SSP 2015 raw ensemble mean:              {first_year_raw:.3f} km^3/yr")
    print(f"  Hindcast 2010-2014 reference rate:       {ref_rate:.2f} km^3/yr")
    print(f"  alpha_ssp (normalises SSP to hindcast):  {alpha:.2f}")

    # Second pass: apply alpha, write outputs.
    for (gcm, ssp), raw in per_combo_raw_annual.items():
        per_combo_annual[(gcm, ssp)] = raw * alpha
        for t, v in enumerate(raw):
            rows.append(dict(
                gcm=gcm, ssp=ssp, year=2015 + t,
                raw_loss_km3_yr=float(v),
                calibrated_loss_km3_yr=float(v * alpha),
            ))
        final_cum = float(np.nansum(per_combo_cum[(gcm, ssp)] * aq["area_eligible_m2"])) / 1e9
        hindcast_cum_2014 = float(
            np.nansum(_load_state(gcm, paths["state_dir"]).delta_inel * aq["area_eligible_m2"])
        ) / 1e9
        future_incr = (final_cum - hindcast_cum_2014) * alpha
        mean_rate_2040_2060 = float(np.nanmean(raw[25:46])) * alpha
        mean_rate_2081_2100 = float(np.nanmean(raw[-20:])) * alpha
        _write_halfdeg_tif(
            per_model_dir / f"cumulative_2100_{gcm}_{ssp}.tif",
            per_combo_cum[(gcm, ssp)] * alpha,
        )
        print(f"    [{gcm} {ssp}]  +cumulative 2015-2100: {future_incr:.1f} km^3   "
              f"rate 2040-60: {mean_rate_2040_2060:.2f}   "
              f"rate 2081-2100: {mean_rate_2081_2100:.2f} km^3/yr")

    # CSV
    csv_path = output_dir / "ssp_annual_loss_km3.csv"
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(
            f, fieldnames=["gcm", "ssp", "year",
                           "raw_loss_km3_yr", "calibrated_loss_km3_yr"],
        )
        w.writeheader()
        w.writerows(rows)
    print(f"  wrote {csv_path}")

    # Ensemble summary per SSP.
    # NOTE: per_combo_annual already has alpha applied.  Do NOT re-apply.
    summary_per_ssp: dict = {}
    for ssp in ssps:
        cal = np.stack([per_combo_annual[(g, ssp)] for g in gcms
                        if (g, ssp) in per_combo_annual], axis=0)
        if cal.size == 0:
            continue
        cum_stack = np.stack(
            [per_combo_cum[(g, ssp)] for g in gcms if (g, ssp) in per_combo_cum],
            axis=0,
        )
        cum_mean_2100 = np.nanmean(cum_stack, axis=0) * alpha
        _write_halfdeg_tif(output_dir / f"ensemble_cum_2100_{ssp}.tif", cum_mean_2100)
        years = [2015 + t for t in range(cal.shape[1])]
        summary_per_ssp[ssp] = dict(
            gcms=[g for g in gcms if (g, ssp) in per_combo_annual],
            years=years,
            mean_km3_yr=[float(np.nanmean(col)) for col in cal.T],
            p05_km3_yr=[float(np.nanpercentile(col, 5)) for col in cal.T],
            p95_km3_yr=[float(np.nanpercentile(col, 95)) for col in cal.T],
            mean_rate_2040_2060_km3_yr=float(np.nanmean(cal[:, 25:46])),
            mean_rate_2081_2100_km3_yr=float(np.nanmean(cal[:, -20:])),
        )
        m = summary_per_ssp[ssp]
        print(f"  [{ssp}] 2040-2060 mean: {m['mean_rate_2040_2060_km3_yr']:.2f} km^3/yr  "
              f"2081-2100 mean: {m['mean_rate_2081_2100_km3_yr']:.2f} km^3/yr")

    # SSP-spread gate (Risk #3 in plan): SSP585 / SSP126 rate ratio at 2081-2100 >= 1.3?
    gate_ok = False
    if all(s in summary_per_ssp for s in ("ssp126", "ssp585")):
        r585 = summary_per_ssp["ssp585"]["mean_rate_2081_2100_km3_yr"]
        r126 = summary_per_ssp["ssp126"]["mean_rate_2081_2100_km3_yr"]
        if r126 > 0:
            ratio = r585 / r126
            gate_ok = ratio >= 1.3
            print(f"\n=== SSP-spread gate (Risk #3) ===")
            print(f"  rate SSP5-8.5 (2081-2100): {r585:.2f} km^3/yr")
            print(f"  rate SSP1-2.6 (2081-2100): {r126:.2f} km^3/yr")
            print(f"  ratio SSP585/SSP126: {ratio:.2f}   "
                  f"{'PASS (>=1.3 real SSP signal)' if gate_ok else 'WEAK (<1.3 — physics lumped tau_b may be degenerate; widen prior or switch hot cells to 1D PDE)'}")

    summary = dict(
        ghm=ghm,
        ghm_long_name=GHM_SPEC[ghm]["long_name"],
        alpha=alpha,
        per_ssp=summary_per_ssp,
        ssp_spread_gate_pass=bool(gate_ok),
        notes="Calibrated with hindcast Hasan-2023 alpha; hand-off initial state from hindcast 2014.",
    )
    json_path = output_dir / "ssp_ensemble_summary.json"
    json_path.write_text(json.dumps(summary, indent=2))
    print(f"  wrote {json_path}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ghm", choices=sorted(GHM_SPEC), default="watergap",
                    help="Global hydrological model providing groundwstor. "
                         "Must match the hindcast GHM (alpha + 2014 state). "
                         "Default: watergap.")
    ap.add_argument("--gcm", type=str, default=None)
    ap.add_argument("--ssp", type=str, default=None, choices=[*SSPS, None])
    ap.add_argument("--cascade", action="store_true",
                    help="Apply demand-cascade sensitivity: amplify post-2014 "
                         "head anomaly by WaterGAP ptotwwgw demand ratio. "
                         "Output directory is postfixed with '_cascade' "
                         "(and '_<ghm>' for non-WaterGAP).")
    args = ap.parse_args()
    run_projection(only_gcm=args.gcm, only_ssp=args.ssp,
                   cascade=args.cascade, ghm=args.ghm)


if __name__ == "__main__":
    main()
