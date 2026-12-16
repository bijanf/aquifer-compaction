"""Shared readers for the exposure sensitivity scripts.

Loads the 2 km compaction raster, the 30 arcsec population grid summed onto the
2 km grid (in latitude bands to bound memory), power plants and reservoirs, and
the counting rules used by the project's infrastructure exposure script.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from rasterio.transform import Affine
from rasterio.warp import Resampling, reproject

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from config import OUTPUT_DIR, _CACHE  # noqa: E402

PHYS_SSP = OUTPUT_DIR / "physics" / "ssp"
INFRA = _CACHE / "infrastructure"
GPPD_CSV = INFRA / "gppd" / "global_power_plant_database.csv"
LAKES_SHP = INFRA / "hydrolakes" / "HydroLAKES_points_v10_shp" / "HydroLAKES_points_v10.shp"
GHS_POP = INFRA / "ghs_pop" / "GHS_POP_E2020_GLOBE_R2023A_4326_30ss_V1_0.tif"
SCALE = 25  # 2 km sub-cells per 0.5 degree cell along each axis


def read_masked(path: Path, window=None) -> np.ndarray:
    """Read band 1 as float32 with nodata set to NaN."""
    with rasterio.open(path) as src:
        arr = src.read(1, window=window).astype(np.float32)
        nodata = src.nodata
    if nodata is not None:
        arr[arr == nodata] = np.nan
    return arr


def grid_of(path: Path):
    """Return (shape, transform, crs) of a raster."""
    with rasterio.open(path) as src:
        return src.shape, src.transform, src.crs


def population_on_grid(shape, transform, crs, band_rows: int = 500) -> np.ndarray:
    """Sum 30 arcsec population into the target grid, band by band (float32)."""
    out = np.zeros(shape, dtype=np.float32)
    with rasterio.open(GHS_POP) as src:
        inv = ~src.transform
        for r0 in range(0, shape[0], band_rows):
            r1 = min(r0 + band_rows, shape[0])
            top = transform * (0, r0)
            bot = transform * (0, r1)
            s0 = max(int((inv * (0, top[1]))[1]) - 4, 0)
            s1 = min(int((inv * (0, bot[1]))[1]) + 4, src.height)
            win = rasterio.windows.Window(0, s0, src.width, s1 - s0)
            sub = src.read(1, window=win).astype(np.float32)
            dst = np.zeros((r1 - r0, shape[1]), dtype=np.float32)
            reproject(
                source=sub, destination=dst,
                src_transform=src.window_transform(win), src_crs=src.crs,
                dst_transform=transform * Affine.translation(0, r0), dst_crs=crs,
                resampling=Resampling.sum,
            )
            out[r0:r1] = dst
    return out


def load_plants() -> pd.DataFrame:
    return pd.read_csv(GPPD_CSV, low_memory=False,
                       usecols=["country_long", "capacity_mw", "latitude", "longitude"])


def load_dams() -> pd.DataFrame:
    import geopandas as gpd
    lakes = gpd.read_file(LAKES_SHP, columns=["Lake_type", "Grand_id", "Country",
                                              "Pour_lat", "Pour_long", "Vol_res"])
    keep = (lakes["Lake_type"] == 2) | (lakes["Grand_id"].fillna(0) > 0)
    return pd.DataFrame(lakes.loc[keep, ["Country", "Pour_lat", "Pour_long"]])


def sample(arr: np.ndarray, transform, lons, lats) -> np.ndarray:
    """Value of arr at the cell holding each point; NaN outside the grid."""
    cols, rows = (~transform) * (np.asarray(lons, dtype=np.float32),
                                 np.asarray(lats, dtype=np.float32))
    cols, rows = np.floor(cols).astype(int), np.floor(rows).astype(int)
    ok = (rows >= 0) & (rows < arr.shape[0]) & (cols >= 0) & (cols < arr.shape[1])
    out = np.full(len(rows), np.nan, dtype=np.float32)
    out[ok] = arr[rows[ok], cols[ok]]
    return out
