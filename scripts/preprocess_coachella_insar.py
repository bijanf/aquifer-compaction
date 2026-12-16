"""
Convert USGS Coachella Valley stacked interferogram to 2-km subsidence rate.

Source: Sneed et al., USGS SIR 2020-5093 / ScienceBase 5d6ec77ae4b0c4f70cf63753
Input:  950627-170627.txt  — ESRI ASCII grid, UTM Zone 11N (NAD83),
        cumulative vertical displacement in mm, 1995-06-27 to 2017-06-27.
Output: Subsidence_coachella_continuous.tif — 2-km WGS-84 grid, cm/yr
        (positive = subsidence).
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import rasterio
from rasterio.crs import CRS
from rasterio.transform import from_origin
from rasterio.warp import Resampling, calculate_default_transform, reproject

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
from config import REFERENCE_RASTER

CACHE = Path(os.environ.get("MR_GWASSER_DATA", Path(os.environ.get("MR_GWASSER_DATA", "./data"))))
SITE_DIR = CACHE / "public_insar_US_sites" / "coachella"
INPUT_ASC = SITE_DIR / "950627-170627.txt"
OUTPUT_TIF = SITE_DIR / "Subsidence_coachella_continuous.tif"

START_DATE = "1995-06-27"
END_DATE = "2017-06-27"
TIME_SPAN_YR = 22.0

SRC_CRS = CRS.from_epsg(26911)  # UTM Zone 11N, NAD83
DST_CRS = CRS.from_epsg(4326)

COACHELLA_BBOX = (-116.8, 33.2, -115.8, 34.2)


def read_ascii_grid(path: Path):
    with open(path) as f:
        ncols = int(f.readline().split()[1])
        nrows = int(f.readline().split()[1])
        xll = float(f.readline().split()[1])
        yll = float(f.readline().split()[1])
        cellsize = float(f.readline().split()[1])
        nodata = float(f.readline().split()[1])

        data = np.loadtxt(f, dtype=np.float32)

    data[data == nodata] = np.nan
    transform = from_origin(xll, yll + nrows * cellsize, cellsize, cellsize)
    return data, transform, nrows, ncols


def main():
    print(f"[preprocess] reading {INPUT_ASC} ...")
    data, src_transform, nrows, ncols = read_ascii_grid(INPUT_ASC)
    valid = np.isfinite(data)
    print(
        f"[preprocess] grid {nrows}x{ncols}, valid pixels: {valid.sum():,}, "
        f"range: [{np.nanmin(data):.1f}, {np.nanmax(data):.1f}] mm cumulative"
    )

    rate_mm_yr = -data / TIME_SPAN_YR
    rate_cm_yr = rate_mm_yr / 10.0
    rate_cm_yr[rate_cm_yr < 0] = 0.0
    rate_cm_yr[~valid] = np.nan

    print(
        f"[preprocess] rate range: [{np.nanmin(rate_cm_yr):.3f}, "
        f"{np.nanmax(rate_cm_yr):.3f}] cm/yr (positive=subsidence)"
    )

    tmp_utm = SITE_DIR / "_tmp_rate_utm.tif"
    profile = dict(
        driver="GTiff",
        height=nrows,
        width=ncols,
        count=1,
        dtype="float32",
        crs=SRC_CRS,
        transform=src_transform,
        nodata=np.nan,
        compress="lzw",
    )
    with rasterio.open(tmp_utm, "w", **profile) as dst:
        dst.write(rate_cm_yr, 1)
    print(f"[preprocess] wrote UTM intermediate: {tmp_utm}")

    with rasterio.open(REFERENCE_RASTER) as ref:
        ref_crs = ref.crs
        ref_res = ref.res

    dst_transform, dst_width, dst_height = calculate_default_transform(
        SRC_CRS,
        ref_crs,
        ncols,
        nrows,
        *rasterio.open(tmp_utm).bounds,
        resolution=ref_res,
    )

    from rasterio.windows import from_bounds

    with rasterio.open(REFERENCE_RASTER) as ref:
        win = from_bounds(*COACHELLA_BBOX, ref.transform)
        win = win.round_offsets().round_lengths()
        dst_transform = ref.window_transform(win)
        dst_height = int(win.height)
        dst_width = int(win.width)

    dst_arr = np.full((dst_height, dst_width), np.nan, dtype=np.float32)
    with rasterio.open(tmp_utm) as src:
        reproject(
            source=rasterio.band(src, 1),
            destination=dst_arr,
            src_transform=src.transform,
            src_crs=src.crs,
            dst_transform=dst_transform,
            dst_crs=ref_crs,
            resampling=Resampling.average,
            dst_nodata=np.nan,
        )

    out_profile = dict(
        driver="GTiff",
        height=dst_height,
        width=dst_width,
        count=1,
        dtype="float32",
        crs=ref_crs,
        transform=dst_transform,
        nodata=np.nan,
        compress="lzw",
    )
    with rasterio.open(OUTPUT_TIF, "w", **out_profile) as dst:
        dst.write(dst_arr, 1)

    valid_out = np.isfinite(dst_arr) & (dst_arr > 0)
    print(f"[preprocess] output: {OUTPUT_TIF}")
    print(f"[preprocess] shape: {dst_height}x{dst_width}, valid pixels: {valid_out.sum():,}")
    print(f"[preprocess] rate range: [{np.nanmin(dst_arr):.4f}, {np.nanmax(dst_arr):.4f}] cm/yr")

    tmp_utm.unlink(missing_ok=True)
    print("[preprocess] done.")


if __name__ == "__main__":
    main()
