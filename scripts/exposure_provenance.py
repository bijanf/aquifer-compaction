"""Identify which stored 2 km raster produced the stored exposure grid, and
report the global volume each 2 km and 0.5 degree raster carries.

Compares band 4 of the stored exposure grid with each candidate raster in
latitude strips, then sums compaction times pixel area (whole-cell basis) and
times the 0.5 degree eligible area.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import rasterio

import exposure_lib as xl
from capacity_common import DEFAULT_OUT, cell_area_m2, eligible_area_halfdeg

EXPOSURE_GRID = xl.OUTPUT_DIR / "exposure" / "exposure_grid.tif"
CANDIDATES_2KM = [
    "ensemble_cum_2100_ssp370_2km_global_alpha9.tif",
    "ensemble_cum_2100_ssp370_2km.tif",
    "ensemble_cum_2100_ssp370_2km_regional.tif",
    "ensemble_cum_2100_ssp370_2km_alpha_field.tif",
]
HALFDEG = [
    "ensemble_cum_2100_ssp370.tif",
    "ensemble_cum_2100_ssp370_global_alpha9.tif",
    "ensemble_cum_2100_ssp370_regional.tif",
]


def pixel_area_m2(rows: np.ndarray, res: float = 0.02, top: float = 90.0) -> np.ndarray:
    """Spherical area (m2) of one pixel for each row index."""
    r = 6371008.8
    lat0 = np.deg2rad(top - rows * res)
    lat1 = np.deg2rad(top - (rows + 1) * res)
    return r * r * np.deg2rad(res) * (np.sin(lat0) - np.sin(lat1))


def compare_strips(a: rasterio.DatasetReader, b: rasterio.DatasetReader, band: int, step=750):
    diff_cells, maxdiff = 0, 0.0
    for r0 in range(0, a.height, step):
        w = rasterio.windows.Window(0, r0, a.width, min(step, a.height - r0))
        x = a.read(band, window=w)
        y = b.read(1, window=w)
        d = np.abs(x.astype(np.float64) - y)
        diff_cells += int((d > 0).sum())
        maxdiff = max(maxdiff, float(d.max()))
    return diff_cells, maxdiff


def volume_2km(path, step=750) -> dict:
    whole = 0.0
    with rasterio.open(path) as src:
        for r0 in range(0, src.height, step):
            w = rasterio.windows.Window(0, r0, src.width, min(step, src.height - r0))
            x = src.read(1, window=w).astype(np.float64)
            x[x == src.nodata] = 0.0
            area = pixel_area_m2(np.arange(r0, r0 + x.shape[0]))
            whole += float((x * area[:, None]).sum())
    return {"whole_cell_km3": whole / 1e9}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    args = ap.parse_args()
    elig = eligible_area_halfdeg(DEFAULT_OUT)
    res = {
        "stored_grid_mtime": EXPOSURE_GRID.stat().st_mtime,
        "match_to_stored_band4": {},
        "volume_2km": {},
        "volume_halfdeg": {},
    }
    with rasterio.open(EXPOSURE_GRID) as g:
        for name in CANDIDATES_2KM:
            p = xl.PHYS_SSP / name
            with rasterio.open(p) as c:
                n, m = compare_strips(g, c, 4)
            res["match_to_stored_band4"][name] = {
                "cells_differing": n,
                "max_abs_diff_m": m,
                "mtime": p.stat().st_mtime,
            }
            res["volume_2km"][name] = volume_2km(p)
    area = cell_area_m2(0.5)
    for name in HALFDEG:
        a = xl.read_masked(xl.PHYS_SSP / name).astype(np.float64)
        res["volume_halfdeg"][name] = {
            "eligible_area_km3": float(np.nansum(a * elig) / 1e9),
            "whole_cell_km3": float(np.nansum(a * area) / 1e9),
            "max_m": float(np.nanmax(a)),
        }
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "exposure_provenance.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
