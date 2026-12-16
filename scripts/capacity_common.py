"""Shared grid, raster and area helpers for the capacity-loss comparison scripts.

Locates data through the project's config.py (OUTPUT_DIR, _CACHE). All fields are
on the regular latitude-longitude grids used by the project: 0.5 degree
(360 x 720, north to south, longitudes -180..180) and 1 degree (180 x 360).
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import rasterio

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from config import _CACHE, OUTPUT_DIR  # noqa: E402

HERE = Path(__file__).resolve().parent
DEFAULT_OUT = HERE.parent / "data" / "analysis"
GRACE_DIR = OUTPUT_DIR / "grace"
HINDCAST_DIR = OUTPUT_DIR / "physics" / "hindcast"
GRACE_NC = _CACHE / "grace_jpl" / "GRACE_JPL_RL063_MASCON.nc"
HEADS_ROOT = _CACHE / "isimip3b"
GCMS = ["GFDL-ESM4", "IPSL-CM6A-LR", "MPI-ESM1-2-HR", "MRI-ESM2-0", "UKESM1-0-LL"]
EARTH_RADIUS_M = 6371008.8
CALIBRATED_RATE_KM3_YR = 17.0

BASINS = {
    "Bengal Delta": (88.0, 21.5, 92.5, 25.5),
    "Mexico Valley": (-100.5, 19.0, -98.0, 20.8),
    "North China Plain": (113.0, 34.0, 120.0, 41.0),
    "Central Valley": (-122.5, 35.0, -119.0, 40.5),
    "Indo-Gangetic": (73.0, 22.0, 90.0, 32.0),
    "Nubian Sandstone": (22.0, 19.0, 34.0, 30.0),
    "Nile Delta": (29.5, 30.0, 32.5, 32.5),
    "Java (Jakarta)": (106.3, -7.0, 107.5, -5.8),
}


def read_raster(path: Path) -> np.ndarray:
    """Read band 1 as float64 with nodata replaced by NaN."""
    with rasterio.open(path) as src:
        arr = src.read(1).astype(np.float64)
        nodata = src.nodata
    if nodata is not None:
        arr[arr == nodata] = np.nan
    return arr


def halfdeg_lat() -> np.ndarray:
    return 89.75 - 0.5 * np.arange(360)


def halfdeg_lon() -> np.ndarray:
    return -179.75 + 0.5 * np.arange(720)


def cell_area_m2(res_deg: float) -> np.ndarray:
    """Spherical cell area (m2), shape (n_lat, n_lon), north to south."""
    n_lat, n_lon = int(round(180 / res_deg)), int(round(360 / res_deg))
    edges = np.deg2rad(np.linspace(90.0, -90.0, n_lat + 1))
    strip = 2 * np.pi * EARTH_RADIUS_M**2 * (np.sin(edges[:-1]) - np.sin(edges[1:]))
    return np.repeat((strip / n_lon)[:, None], n_lon, axis=1)


def block_mean(arr: np.ndarray) -> np.ndarray:
    """0.5 to 1 degree by NaN-mean of 2 x 2 blocks."""
    h, w = arr.shape
    blk = arr.reshape(h // 2, 2, w // 2, 2)
    with np.errstate(all="ignore"):
        valid = np.isfinite(blk)
        total = np.where(valid, blk, 0.0).sum(axis=(1, 3))
        count = valid.sum(axis=(1, 3))
    return np.where(count > 0, total / np.maximum(count, 1), np.nan)


def block_sum(arr: np.ndarray) -> np.ndarray:
    """0.5 to 1 degree by sum of 2 x 2 blocks (NaN counted as zero)."""
    h, w = arr.shape
    return np.nan_to_num(arr).reshape(h // 2, 2, w // 2, 2).sum(axis=(1, 3))


def box_slices(box: tuple, res_deg: float = 1.0) -> tuple:
    """Row and column slices of a (lon_min, lat_min, lon_max, lat_max) box."""
    lon0, lat0, lon1, lat1 = box
    r0 = int(np.floor((90.0 - lat1) / res_deg))
    r1 = int(np.ceil((90.0 - lat0) / res_deg))
    c0 = int(np.floor((lon0 + 180.0) / res_deg))
    c1 = int(np.ceil((lon1 + 180.0) / res_deg))
    return slice(r0, r1), slice(c0, c1)


def eligible_area_halfdeg(out_dir: Path) -> np.ndarray:
    """Eligible aquitard area (m2) per 0.5 degree cell; cached after first use."""
    cache = out_dir / "eligible_area_halfdeg.npy"
    if cache.exists():
        return np.load(cache)
    from scripts.physics_hindcast import aggregate_aquitard_to_halfdeg

    area = aggregate_aquitard_to_halfdeg()["area_eligible_m2"].astype(np.float64)
    out_dir.mkdir(parents=True, exist_ok=True)
    np.save(cache, area)
    return area


def calibrated_alpha() -> float:
    import json

    summary = json.loads((HINDCAST_DIR / "hindcast_ensemble_summary.json").read_text())
    return float(summary["calibration_alpha"])


def consolidation_fields(out_dir: Path) -> dict:
    """Consolidation-model loss volumes (km3/yr) on the 0.5 degree grid.

    ``mean_1901_2014``: stored global-calibration field rate_2010_2014_mean_global_alpha9.tif
    (thickness rate in mm/yr, which is cumulative compaction divided by 113 years)
    times the eligible area.
    ``pattern_2010_2014``: the spatial pattern of cumulative compaction at 2014
    times the eligible area, rescaled so the global sum equals the calibrated
    2010-2014 rate; no per-cell 2010-2014 rate is stored.
    """
    elig = eligible_area_halfdeg(out_dir)
    rate = read_raster(HINDCAST_DIR / "rate_2010_2014_mean_global_alpha9.tif")
    cum = read_raster(HINDCAST_DIR / "cumulative_loss_1901_2014_mean_global_alpha9.tif")
    vol_mean = np.nan_to_num(rate) * 1e-3 * elig * 1e-9
    vol_cum = np.nan_to_num(cum) * elig * 1e-9
    pattern = vol_cum * CALIBRATED_RATE_KM3_YR / vol_cum.sum()
    return {
        "mean_1901_2014": vol_mean,
        "pattern_2010_2014": pattern,
        "cumulative_km3": vol_cum,
        "eligible_area_m2": elig,
    }


def cell_fields_2010_2014(out_dir: Path) -> dict:
    """Per-cell 2010-2014 consolidation-model loss volumes (km3/yr), NaN set to zero.

    Keys are ``{model}_{rule}``; rule R0 uses the preconsolidation reference of the
    project, R1 each trajectory's own 1901-1920 minimum.
    """
    data = np.load(out_dir / "consolidation_cell_fields.npz")
    return {
        f"{m}_{r}": np.nan_to_num(data[f"{m}_s1_{r}_rate_2010_2014_km3_per_yr"])
        for m in ("watergap", "cwatm")
        for r in ("R0", "R1")
    }
