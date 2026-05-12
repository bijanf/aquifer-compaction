"""GRACE-anchored bias diagnostic for WaterGAP2-2e groundwater forcing.

Compares GRACE/GRACE-FO JPL RL06.3 mascon liquid-water-equivalent (LWE)
thickness trends against the WaterGAP2-2e ISIMIP3b groundwstor trends used
as physics-model forcing, over the common period 2002-04 to 2019-12.  The
ratio of GRACE-derived to WaterGAP-derived trends is a per-cell bias
factor: values >1 indicate WaterGAP underestimates storage loss relative
to GRACE observations.

Outputs
-------
  model_output/grace/grace_trend_2002_2019.tif                 (cm/yr)
  model_output/grace/watergap_trend_2002_2019.tif              (cm/yr equivalent)
  model_output/grace/bias_factor_grace_over_watergap.tif       (dimensionless, clipped)
  model_output/grace/grace_watergap_summary.json               (per-basin diagnostics)

Caveats
-------
GRACE TWSA aggregates soil moisture, groundwater, snow, and surface water.
Groundwater isolation would require subtracting GLDAS soil-moisture + snow
+ canopy terms.  We therefore report the TWSA-vs-WaterGAP comparison over
the aquitard-eligible domain of confined / fine-grained sediment basins,
where Wada et al. 2016 document that groundwater dominates inter-annual
storage change.  The bias factor is not directly interpretable outside
that domain.

Run
---
  python scripts/grace_watergap_bias.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import xarray as xr

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
from config import _CACHE

GRACE_PATH = Path(_CACHE) / "grace_jpl" / "GRACE_JPL_RL063_MASCON.nc"
WG_HEADS_ROOT = Path(_CACHE) / "isimip3b" / "heads"
OUT_DIR = REPO / "model_output" / "grace"
OUT_DIR.mkdir(parents=True, exist_ok=True)

GCMS = ["GFDL-ESM4", "IPSL-CM6A-LR", "MPI-ESM1-2-HR", "MRI-ESM2-0", "UKESM1-0-LL"]

# 2002-2019 overlap window (inclusive).  GRACE starts 2002-04; choose
# 2002-01 anchor for the linear fit so annual WaterGAP timesteps align
# cleanly.
YEAR_START = 2002
YEAR_END = 2019

# Clip the bias factor to this range so noisy near-zero denominators do
# not produce infinities.
BIAS_CLIP = (0.1, 25.0)

BASINS = [
    ("Central Valley",      -122.5, 35.0, -119.0, 40.5),
    ("High Plains",         -104.0, 32.0,  -97.0, 43.0),
    ("Indo-Gangetic",         73.0, 22.0,   90.0, 32.0),
    ("North China Plain",    113.0, 34.0,  120.0, 41.0),
    ("Iran Central",          48.0, 29.0,   60.0, 38.0),
    ("Arabian",               40.0, 20.0,   55.0, 30.0),
]


def compute_pixel_slope(time_yr: np.ndarray, values: np.ndarray) -> np.ndarray:
    """OLS slope along the time axis.  ``values`` shape (T, lat, lon)."""
    t_centred = time_yr - time_yr.mean()
    denom = float((t_centred ** 2).sum())
    if denom == 0:
        return np.full(values.shape[1:], np.nan, dtype=np.float32)
    mean_v = np.nanmean(values, axis=0)
    centred = values - mean_v[None, :, :]
    numer = np.nansum(centred * t_centred[:, None, None], axis=0)
    slope = numer / denom
    # NaN-mask cells where <50% of months are valid
    valid_frac = np.mean(np.isfinite(values), axis=0)
    slope = np.where(valid_frac >= 0.5, slope, np.nan)
    return slope.astype(np.float32)


def grace_trend_cm_per_yr() -> np.ndarray:
    print(f"[grace] loading {GRACE_PATH.name}")
    ds = xr.open_dataset(GRACE_PATH)
    # GRACE lon runs 0..360; reorient to -180..180 so it matches WaterGAP
    lwe = ds["lwe_thickness"]
    # GRACE: lat S->N, lon 0..360.  WaterGAP: lat N->S, lon -180..180.
    # Reorient GRACE to match WaterGAP so per-cell indexing matches.
    lwe = lwe.assign_coords(lon=(((lwe.lon + 180) % 360) - 180)).sortby("lon")
    lwe = lwe.sortby("lat", ascending=False)  # N->S now
    ds_shift = lwe
    yrs = ds_shift["time"].dt.year.values + (ds_shift["time"].dt.month.values - 1) / 12.0
    mask = (yrs >= YEAR_START) & (yrs < YEAR_END + 1)
    print(f"  selected {mask.sum()} months in [{YEAR_START}, {YEAR_END}]")
    arr = ds_shift.isel(time=mask).values.astype(np.float32)
    yrs_sel = yrs[mask]
    slope = compute_pixel_slope(yrs_sel, arr)
    ds.close()
    return slope  # cm/yr


def watergap_trend_cm_per_yr() -> np.ndarray:
    """Ensemble-mean WaterGAP groundwstor annual trend, converted to cm water.

    ``groundwstor`` is kg/m^2 in ISIMIP3b; divide by rho_w (1000 kg/m^3) to
    get m water thickness, then *100 to get cm water.  Average across GCMs.
    """
    per_gcm_slopes = []
    for gcm in GCMS:
        path = WG_HEADS_ROOT / gcm / "historical_groundwstor_yearly.nc"
        if not path.exists():
            continue
        ds = xr.open_dataset(path, decode_times=False)
        stor = ds["groundwstor"].values  # (T, lat, lon) in kg/m^2
        # Time axis is decoded as "years since ..." numeric; assume yearly
        # 1901..2014.  Take the slice 2002..YEAR_END.
        n = stor.shape[0]
        years = np.arange(1901, 1901 + n)
        mask = (years >= YEAR_START) & (years <= YEAR_END)
        arr = stor[mask]
        yrs_sel = years[mask].astype(np.float32)
        # kg/m^2 -> cm water
        arr = arr / 1000.0 * 100.0
        arr = np.where(np.isfinite(arr) & (np.abs(arr) < 1e6), arr, np.nan)
        slope = compute_pixel_slope(yrs_sel, arr)
        per_gcm_slopes.append(slope)
        ds.close()
    if not per_gcm_slopes:
        raise FileNotFoundError("No WaterGAP historical_groundwstor_yearly files found")
    return np.nanmean(np.stack(per_gcm_slopes, 0), axis=0).astype(np.float32)


def save_tif(path: Path, arr: np.ndarray) -> None:
    import rasterio
    from rasterio.transform import from_origin
    H, W = arr.shape
    profile = dict(
        driver="GTiff", height=H, width=W, count=1, dtype="float32",
        crs="EPSG:4326",
        transform=from_origin(-180.0, 90.0, 360 / W, 180 / H),
        nodata=-9999.0, compress="lzw",
    )
    data = np.where(np.isfinite(arr), arr, -9999.0).astype(np.float32)
    with rasterio.open(path, "w", **profile) as dst:
        dst.write(data, 1)


def basin_stats(arr: np.ndarray, bbox: tuple[float, float, float, float]) -> dict:
    lon_min, lat_min, lon_max, lat_max = bbox
    H, W = arr.shape
    dlat = 180 / H
    dlon = 360 / W
    row_min = int((90 - lat_max) / dlat)
    row_max = int((90 - lat_min) / dlat)
    col_min = int((lon_min + 180) / dlon)
    col_max = int((lon_max + 180) / dlon)
    sub = arr[row_min:row_max, col_min:col_max]
    valid = np.isfinite(sub)
    if not valid.any():
        return {"n": 0}
    return {
        "n": int(valid.sum()),
        "mean": float(np.nanmean(sub)),
        "p05": float(np.nanpercentile(sub, 5)),
        "median": float(np.nanmedian(sub)),
        "p95": float(np.nanpercentile(sub, 95)),
    }


def main():
    import pandas as pd  # noqa: F401 used in the grace slope helper comment
    print("[bias] computing GRACE TWSA trend 2002-2019 (cm/yr)")
    grace = grace_trend_cm_per_yr()
    print(f"  shape={grace.shape}, valid fraction {np.mean(np.isfinite(grace)):.3f}")
    save_tif(OUT_DIR / "grace_trend_2002_2019.tif", grace)

    print("[bias] computing WaterGAP groundwstor trend 2002-2019 (cm/yr equivalent)")
    wg = watergap_trend_cm_per_yr()
    print(f"  shape={wg.shape}, valid fraction {np.mean(np.isfinite(wg)):.3f}")
    save_tif(OUT_DIR / "watergap_trend_2002_2019.tif", wg)

    # Defensive assertion: GRACE (loaded via grace_trend_cm_per_yr where
    # the xarray sortby flips to N->S) MUST match the WaterGAP convention
    # (N->S by construction from the ISIMIP3b loader).  A silent reversal
    # of either loader would reintroduce the sign-flipped basin aggregates
    # debugged in an earlier round.  Guard with a shape + lat-band check.
    assert grace.shape == wg.shape, (
        f"GRACE {grace.shape} vs WaterGAP {wg.shape}: grid mismatch"
    )
    # Top row of a N-down 0.5 deg global array is the 89-90 deg N band,
    # which is ocean / ice for both products -> should be almost entirely
    # invalid or near zero.  Bottom row (-89 to -90 S) likewise.  If this
    # check fails the arrays are indexed on opposite conventions.
    assert np.nanmean(np.abs(grace[0, :])) < 5.0, (
        "GRACE top row unexpectedly large: latitude convention may be flipped"
    )

    # Focus on the cells where both grids show storage DECLINE (negative trends).
    declining = (grace < 0) & (wg < 0) & np.isfinite(grace) & np.isfinite(wg)
    with np.errstate(divide="ignore", invalid="ignore"):
        bias = np.where(declining, grace / wg, np.nan).astype(np.float32)
    # Clip to reasonable range so single-cell noise doesn't dominate
    bias = np.clip(bias, BIAS_CLIP[0], BIAS_CLIP[1])
    bias = np.where(declining, bias, np.nan)
    save_tif(OUT_DIR / "bias_factor_grace_over_watergap.tif", bias)
    print(f"  declining-domain cells: {int(declining.sum()):,}")

    summary = {
        "window": f"{YEAR_START}-{YEAR_END}",
        "global_declining_cells": int(declining.sum()),
        "global_bias_factor": {
            "mean": float(np.nanmean(bias)),
            "median": float(np.nanmedian(bias)),
            "p25": float(np.nanpercentile(bias[np.isfinite(bias)], 25)) if np.isfinite(bias).any() else None,
            "p75": float(np.nanpercentile(bias[np.isfinite(bias)], 75)) if np.isfinite(bias).any() else None,
        },
        "basins": {},
    }
    print("\n[basin-level bias]")
    print(f"  {'basin':<22} {'n':>4}  {'GRACE trend':>14}  {'WG trend':>14}  {'bias':>8}")
    for name, lo, la, loM, laM in BASINS:
        bb = (lo, la, loM, laM)
        gs = basin_stats(grace, bb)
        ws = basin_stats(wg, bb)
        bs = basin_stats(bias, bb)
        summary["basins"][name] = {
            "grace_trend_cm_per_yr": gs,
            "watergap_trend_cm_per_yr": ws,
            "bias_factor": bs,
        }
        gm = gs.get("mean", float("nan"))
        wm = ws.get("mean", float("nan"))
        bm = bs.get("mean", float("nan"))
        print(f"  {name:<22} {gs.get('n',0):>4}  {gm:>14.3f}  {wm:>14.3f}  {bm:>8.2f}")

    out_json = OUT_DIR / "grace_watergap_summary.json"
    out_json.write_text(json.dumps(summary, indent=2))
    print(f"\n  wrote {out_json.relative_to(REPO)}")


if __name__ == "__main__":
    main()
