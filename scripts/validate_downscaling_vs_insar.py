"""Compare spatial patterns of the physics output against public InSAR.

Two grids per region are compared to the InSAR 2013-2019 continuous
subsidence rate map:

    baseline : 0.5 deg physics loss disaggregated uniformly to 2 km
    nag-down : 0.5 deg physics loss disaggregated with
               pumping-intensity weights (scripts/downscale_physics_with_nag.py)

Metric: Pearson correlation + RMSE between the physics loss field (per
0.02 deg pixel) and the InSAR rate field, on the aquitard-eligible domain
of each regional bbox.  A meaningful improvement in correlation after
nag-weighted downscaling would argue that the spatial structure of the
physics output was previously limited by the 0.5 deg forcing resolution.

Regions:
    California : bbox (-123, 35, -119, 41)
    Iran       : bbox (47, 29, 62, 38)

Run
---
  python scripts/validate_downscaling_vs_insar.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import rasterio

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
from config import _CACHE

INSAR_DIR = Path(_CACHE) / "public_insar_CA"
INSAR_IR_DIR = Path(_CACHE) / "public_insar_IR"

PHYS_HALFDEG = REPO / "model_output" / "physics" / "hindcast" / "rate_2010_2014_mean.tif"
PHYS_2KM = REPO / "model_output" / "physics" / "hindcast" / "rate_2010_2014_mean_2km.tif"

REGIONS = [
    ("California", INSAR_DIR / "Subsidence_CA_continuous.tif",
     (-123.0, 35.0, -119.0, 41.0)),
    ("Iran",        INSAR_IR_DIR / "Subsidence_IR_continuous.tif",
     (47.0, 29.0, 62.0, 38.0)),
]


def bbox_slice(transform, shape, lon_min, lat_min, lon_max, lat_max):
    col_min = int(max(0, (lon_min - transform.c) / transform.a))
    col_max = int(min(shape[1], (lon_max - transform.c) / transform.a))
    row_min = int(max(0, (lat_max - transform.f) / transform.e))
    row_max = int(min(shape[0], (lat_min - transform.f) / transform.e))
    return slice(row_min, row_max), slice(col_min, col_max)


def uniform_disaggregate(halfdeg_arr, target_shape, scale=25):
    """Nearest-neighbour expansion of the 0.5 deg array to 2 km."""
    out = np.repeat(np.repeat(halfdeg_arr, scale, axis=0), scale, axis=1)
    if out.shape[0] < target_shape[0]:
        pad = np.zeros((target_shape[0] - out.shape[0], out.shape[1]))
        out = np.concatenate([out, pad], axis=0)
    return out[:target_shape[0], :target_shape[1]]


def pearson_rmse(x, y):
    m = np.isfinite(x) & np.isfinite(y)
    if m.sum() < 30:
        return None, None, int(m.sum())
    xm, ym = x[m], y[m]
    r = float(np.corrcoef(xm, ym)[0, 1])
    rmse = float(np.sqrt(np.mean((xm - ym) ** 2)))
    return r, rmse, int(m.sum())


def main():
    # Load the two physics grids once (global).
    with rasterio.open(PHYS_HALFDEG) as src:
        halfdeg = src.read(1).astype(np.float64)
        halfdeg = np.where(halfdeg == src.nodata, 0.0, halfdeg)
    with rasterio.open(PHYS_2KM) as src:
        twokm = src.read(1).astype(np.float64)
        twokm = np.where(twokm == src.nodata, 0.0, twokm)
        twokm_transform = src.transform
        twokm_shape = src.shape
    baseline_2km = uniform_disaggregate(halfdeg, twokm_shape)

    print(f"{'region':<12} {'target':<8} {'N':>8} {'r':>6} {'RMSE':>10}")
    for name, insar_path, (lomin, lamin, lomax, lamax) in REGIONS:
        if not insar_path.exists():
            print(f"{name}: InSAR raster missing ({insar_path}); skip")
            continue
        rs, cs = bbox_slice(twokm_transform, twokm_shape,
                            lomin, lamin, lomax, lamax)
        phys_base = baseline_2km[rs, cs]
        phys_nag = twokm[rs, cs]

        # Load the regional InSAR raster and resample to the same 2 km bbox.
        with rasterio.open(insar_path) as src:
            # The InSAR raster has its own grid; sample at 2 km bbox centres
            lons = (twokm_transform.c + (cs.start + np.arange(cs.stop - cs.start) + 0.5)
                    * twokm_transform.a)
            lats = (twokm_transform.f + (rs.start + np.arange(rs.stop - rs.start) + 0.5)
                    * twokm_transform.e)
            # Build column-row indices into the InSAR raster
            insar_t = src.transform
            insar_cols = ((lons - insar_t.c) / insar_t.a).astype(int)
            insar_rows = ((lats - insar_t.f) / insar_t.e).astype(int)
            insar_arr = src.read(1)
            nd = src.nodata
            rr, cc = np.meshgrid(insar_rows, insar_cols, indexing="ij")
            valid = ((rr >= 0) & (rr < insar_arr.shape[0]) &
                     (cc >= 0) & (cc < insar_arr.shape[1]))
            insar_sample = np.where(valid, insar_arr[np.clip(rr, 0, insar_arr.shape[0] - 1),
                                                     np.clip(cc, 0, insar_arr.shape[1] - 1)], np.nan)
            if nd is not None:
                insar_sample = np.where(insar_sample == nd, np.nan, insar_sample)
            insar_sample = np.where(np.abs(insar_sample) > 1e4, np.nan, insar_sample)

        # Only compare where InSAR is present AND physics is non-zero.
        mask_positive = (phys_base > 0) | (phys_nag > 0)
        insar_masked = np.where(mask_positive, insar_sample, np.nan)

        r_b, rmse_b, n_b = pearson_rmse(phys_base, insar_masked)
        r_n, rmse_n, n_n = pearson_rmse(phys_nag, insar_masked)
        if r_b is not None:
            print(f"{name:<12} {'uniform':<8} {n_b:>8,} {r_b:>6.3f} {rmse_b:>10.4f}")
        if r_n is not None:
            print(f"{name:<12} {'nag-wt':<8} {n_n:>8,} {r_n:>6.3f} {rmse_n:>10.4f}")
        if r_b is not None and r_n is not None:
            dr = r_n - r_b
            print(f"{name:<12}  delta-r = {dr:+.3f}   (positive = nag-weighting improves spatial match)")


if __name__ == "__main__":
    main()
