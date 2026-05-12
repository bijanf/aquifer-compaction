"""Regional-alpha headline rescaling on the existing model output.

Reviewer-#1 deeper TODO (2026-05-05): the manuscript's S1.B path applied
the regional-alpha field only to the breach classification (where it
shifted the 76% headline by ~0--10 percentage points).  This script
extends the same regional-alpha scheme to the GLOBAL INTEGRATED
QUANTITIES (km^3 cumulative 1901--2014, km^3/yr present-day rate, km^3
SSP-3-7.0 cumulative 2025--2100) without rerunning the consolidation
pipeline.

Key insight: alpha is a multiplicative scale factor applied per-cell at
the calibration step.  The currently-stored per-GCM delta_inel(2014) and
per-(GCM, SSP) cumulative_2100 rasters are the RAW physics output (alpha
=1).  The calibrated headline numbers come from sum_{i,j}(raw * alpha).
A spatially varying alpha simply means sum_{i,j}(raw * alpha_field(i,j)).

The relevant analytical identity is

    new_total = ∑_{i,j} loss_per_cell(i,j) × α_field(i,j)
              = old_total_calibrated × ⟨α_field⟩_loss-weighted / α_global,

where ⟨α_field⟩_loss-weighted is the loss-weighted mean of the alpha
field across all cells.  The loss-weighting is critical: cells with
small loss but extreme alpha (e.g. North China Plain, NCP α=37 over a
small area) get correctly down-weighted compared to cells with larger
loss (which dominate the global integral).

We use the same alpha field as compute_alpha_reweighted_breach.py
(5 basin polygons with their published per-basin alpha; alpha_global=9
elsewhere).

Outputs
-------
- model_output/physics/regional_alpha_headline.json
- prints comparison table: old vs new for cumulative, present-day rate,
  SSP-3-7.0 2025--2100 cumulative, and the loss-weighted mean alpha.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import rasterio
import xarray as xr

REPO = Path(__file__).resolve().parents[1]
PHYS_DIR = REPO / "model_output" / "physics"
STATE_DIR = PHYS_DIR / "hindcast" / "state_2014"
# Use raw alpha=9 baselines so this script's polygon multiplication is not
# double-applied on top of the already-cascaded regional rasters.
HINDCAST_RATE_TIF = PHYS_DIR / "hindcast" / "rate_2010_2014_mean_global_alpha9.tif"
HINDCAST_CUM_TIF = PHYS_DIR / "hindcast" / "cumulative_loss_1901_2014_mean_global_alpha9.tif"
OUT_JSON = PHYS_DIR / "regional_alpha_headline.json"

ALPHA_GLOBAL = 9.0
EARTH_R_M = 6_371_000.0
PER_CELL_CAP_RATE_CMYR = 30.0  # peak-observed-rate cap (cm yr^-1)
PER_CELL_CAP_CUM_M = 30.0  # peak-rate * 85-yr SSP horizon (m)
PER_CELL_CAP_HIST_M = 35.0  # peak-rate * 113-yr 1901-2014 horizon (m)

# Same anchor basins as build_regional_alpha_calibration.py: Nile Delta proper
# split out of the broader Nubian Sandstone polygon (Mohamed-2017 GRACE depletion
# is for the deep Saharan aquifer; Nile Delta surface rates are Stanley-2017 InSAR).
BASIN_ALPHA = [
    ("Central Valley",        -122.5, -119.0,   35.0, 41.0,   9.9),
    ("Iran Central Plateau",    50.0,   60.0,   28.0, 38.0,   1.5),
    ("North China Plain",      113.0,  121.0,   34.0, 41.0,  37.0),
    ("Indo-Gangetic Plain",     70.0,   90.0,   22.0, 32.0,  31.0),
    ("Nile Delta proper",       29.5,   32.5,   29.5, 32.0,   0.22),
    ("Nubian Sandstone Aquifer",22.0,   36.0,   16.0, 29.5,  29.0),
    ("Tigris-Euphrates",        35.0,   50.0,   28.0, 40.0,   0.20),
    ("Colorado River basin",  -114.0, -106.0,   32.0, 43.0,   0.27),
    ("Murray-Darling Basin",   138.0,  152.0,  -38.0,-25.0,   3.60),
]

GCMS = ["GFDL-ESM4", "IPSL-CM6A-LR", "MPI-ESM1-2-HR", "MRI-ESM2-0", "UKESM1-0-LL"]


def _cell_area_m2(lat_centers: np.ndarray, dlat: float, dlon: float) -> np.ndarray:
    phi = np.deg2rad(lat_centers)
    dphi = np.deg2rad(dlat)
    dlam = np.deg2rad(dlon)
    return (EARTH_R_M ** 2) * dlam * (np.sin(phi + dphi / 2) - np.sin(phi - dphi / 2))


def _build_alpha_field(lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
    field = np.full((lat.size, lon.size), ALPHA_GLOBAL, dtype=np.float32)
    for name, lo_lo, lo_hi, la_lo, la_hi, alpha in BASIN_ALPHA:
        rows = np.where((lat >= la_lo) & (lat <= la_hi))[0]
        cols = np.where((lon >= lo_lo) & (lon <= lo_hi))[0]
        if rows.size and cols.size:
            field[np.ix_(rows, cols)] = alpha
    return field


def _read_tif(path: Path) -> tuple[np.ndarray, tuple]:
    with rasterio.open(path) as src:
        arr = src.read(1).astype(np.float64)
        nd = src.nodata
        transform = src.transform
    if nd is not None:
        arr = np.where(arr == nd, np.nan, arr)
    return arr, transform


def _loss_weighted_alpha(loss_per_cell: np.ndarray, alpha_field: np.ndarray) -> float:
    """Compute the loss-weighted mean alpha.

    Uses absolute value of loss to ensure the weighting is sensible even
    if some cells are slightly negative due to numerical noise.
    """
    w = np.abs(loss_per_cell)
    valid = np.isfinite(w) & np.isfinite(alpha_field)
    w = np.where(valid, w, 0.0)
    if w.sum() <= 0:
        return float("nan")
    return float((w * alpha_field).sum() / w.sum())


def main() -> None:
    print("=== Regional-alpha rescaling of headline numbers ===")
    lat = np.linspace(89.75, -89.75, 360)
    lon = np.linspace(-179.75, 179.75, 720)
    alpha_field = _build_alpha_field(lat, lon)
    print(f"  alpha field mean (unweighted, all 0.5° cells) = "
          f"{alpha_field.mean():.3f}")

    # ---- Hindcast: cumulative 1901-2014 + present-day rate ----
    cum_arr, _ = _read_tif(HINDCAST_CUM_TIF)
    rate_arr, _ = _read_tif(HINDCAST_RATE_TIF)
    if cum_arr.shape != alpha_field.shape:
        # Reproject by simple resampling at 0.5°
        from rasterio.enums import Resampling
        with rasterio.open(HINDCAST_CUM_TIF) as src:
            cum_arr = src.read(1, out_shape=alpha_field.shape,
                               resampling=Resampling.average).astype(np.float64)
            nd = src.nodata
        if nd is not None:
            cum_arr = np.where(cum_arr == nd, np.nan, cum_arr)
        with rasterio.open(HINDCAST_RATE_TIF) as src:
            rate_arr = src.read(1, out_shape=alpha_field.shape,
                                resampling=Resampling.average).astype(np.float64)
            nd = src.nodata
        if nd is not None:
            rate_arr = np.where(rate_arr == nd, np.nan, rate_arr)
        print(f"  resampled rasters from native to {alpha_field.shape}")

    # The cumulative_loss_1901_2014_mean.tif and rate_2010_2014_mean.tif are
    # already alpha=9 calibrated.  To rescale to regional alpha, multiply
    # per-cell by (alpha_field / alpha_global).
    scale = alpha_field / ALPHA_GLOBAL

    def _capped(a, cap):
        return np.where(np.isfinite(a) & (a > cap), cap, a)

    cum_old_total = float(np.nansum(cum_arr))
    rate_old_total = float(np.nansum(rate_arr))
    cum_new_total = float(np.nansum(_capped(cum_arr * scale, PER_CELL_CAP_HIST_M)))
    rate_new_total = float(np.nansum(_capped(rate_arr * scale, PER_CELL_CAP_RATE_CMYR)))

    weighted_alpha_cum = _loss_weighted_alpha(cum_arr, alpha_field)
    weighted_alpha_rate = _loss_weighted_alpha(rate_arr, alpha_field)

    print(f"\n  Hindcast cumulative 1901-2014:")
    print(f"    α=9 calibrated:  {cum_old_total:.2f}")
    print(f"    regional α:      {cum_new_total:.2f}  "
          f"(×{cum_new_total/cum_old_total:.2f})")
    print(f"    loss-weighted ⟨α⟩: {weighted_alpha_cum:.2f}")
    print(f"\n  Hindcast 2010-2014 mean rate:")
    print(f"    α=9 calibrated:  {rate_old_total:.2f}")
    print(f"    regional α:      {rate_new_total:.2f}  "
          f"(×{rate_new_total/rate_old_total:.2f})")
    print(f"    loss-weighted ⟨α⟩: {weighted_alpha_rate:.2f}")

    # ---- SSP3-7.0 2100 cumulative (per-GCM ensemble mean) ----
    ssp_dir = PHYS_DIR / "ssp"
    ssp_results = {}
    for ssp in ("ssp126", "ssp370", "ssp585"):
        tif = ssp_dir / f"ensemble_cum_2100_{ssp}.tif"
        if not tif.exists():
            print(f"  skipping {ssp}: {tif} missing")
            continue
        ssp_arr, _ = _read_tif(tif)
        if ssp_arr.shape != alpha_field.shape:
            from rasterio.enums import Resampling
            with rasterio.open(tif) as src:
                ssp_arr = src.read(1, out_shape=alpha_field.shape,
                                    resampling=Resampling.average).astype(np.float64)
                nd = src.nodata
            if nd is not None:
                ssp_arr = np.where(ssp_arr == nd, np.nan, ssp_arr)
        old = float(np.nansum(ssp_arr))
        new = float(np.nansum(_capped(ssp_arr * scale, PER_CELL_CAP_CUM_M)))
        wA = _loss_weighted_alpha(ssp_arr, alpha_field)
        ssp_results[ssp] = dict(
            old_total=old, new_total=new,
            ratio=new / old if old else float("nan"),
            weighted_alpha=wA,
        )
        print(f"\n  {ssp.upper()} cumulative 2100:")
        print(f"    α=9 calibrated:  {old:.2f}")
        print(f"    regional α:      {new:.2f}  (×{new/old:.2f})")
        print(f"    loss-weighted ⟨α⟩: {wA:.2f}")

    # ---- Per-basin contribution to the cumulative shift ----
    print(f"\n  Per-basin contribution to old cumulative (α=9):")
    basin_contrib = []
    cum_arr_clean = np.where(np.isfinite(cum_arr), cum_arr, 0.0)
    for name, lo_lo, lo_hi, la_lo, la_hi, alpha in BASIN_ALPHA:
        rows = np.where((lat >= la_lo) & (lat <= la_hi))[0]
        cols = np.where((lon >= lo_lo) & (lon <= lo_hi))[0]
        if rows.size and cols.size:
            sub = cum_arr_clean[np.ix_(rows, cols)]
            old_basin = float(sub.sum())
            new_basin = float(sub.sum() * (alpha / ALPHA_GLOBAL))
            frac_old = old_basin / cum_old_total if cum_old_total else 0.0
            basin_contrib.append(dict(
                name=name, alpha=alpha,
                old_total=old_basin, new_total=new_basin,
                fraction_of_old_global=frac_old,
            ))
            print(f"    {name:24s} α={alpha:5.1f}  "
                  f"old={old_basin:6.2f} ({100*frac_old:4.1f}% of global)  "
                  f"new={new_basin:6.2f}  (×{alpha/ALPHA_GLOBAL:.2f})")

    summary = dict(
        alpha_global=ALPHA_GLOBAL,
        basin_alpha=[dict(name=b[0], alpha=b[5],
                          lon_box=[b[1], b[2]], lat_box=[b[3], b[4]])
                     for b in BASIN_ALPHA],
        hindcast_cumulative=dict(
            old_total=cum_old_total, new_total=cum_new_total,
            ratio=cum_new_total / cum_old_total,
            loss_weighted_alpha=weighted_alpha_cum,
        ),
        hindcast_present_day_rate=dict(
            old_total=rate_old_total, new_total=rate_new_total,
            ratio=rate_new_total / rate_old_total,
            loss_weighted_alpha=weighted_alpha_rate,
        ),
        ssp_2100_cumulative=ssp_results,
        per_basin_contribution=basin_contrib,
        notes=(
            "Loss-weighted mean alpha is the sensible multiplier on the "
            "global-integrated headline.  If <alpha>_loss-weighted is close "
            "to 9, the regional-alpha correction is small in aggregate even "
            "though individual basins (e.g. NCP at alpha=37) have large "
            "local corrections."
        ),
    )
    OUT_JSON.write_text(json.dumps(summary, indent=2))
    print(f"\n  wrote {OUT_JSON.relative_to(REPO)}")
    print(f"\nLoss-weighted ⟨α⟩ (cumulative) = {weighted_alpha_cum:.2f}; "
          f"global α used = {ALPHA_GLOBAL:.1f}.")
    print(f"Headline rate would shift from "
          f"{rate_old_total:.1f} to {rate_new_total:.1f} (units of the "
          f"input raster), i.e. ×{rate_new_total/rate_old_total:.2f}.")


if __name__ == "__main__":
    main()
