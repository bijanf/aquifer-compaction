"""Refresh TerraClimate-derived predictors to the 2013-2024 window.

Addresses proposal_2.md item 2: "if any data that can be updated to 2025, do it".
TerraClimate is now published through 2024. We extend:

    - The five mean predictors (TRCLM_precp, TRCLM_Tmax, TRCLM_ET, TRCLM_RET,
      TRCLM_soil) from 2013-2019 means to 2013-2024 means.
    - The four trend predictors (ppt_trend_2013_2019, tmax_trend_2013_2019,
      tmin_trend_2013_2019, pet_trend_2013_2019) from 2013-2019 slopes to
      2013-2024 slopes, and rename the output files to *_trend_2013_2024.tif.

The InSAR target stays at 2013-2019 for training-label stability; the
predictor window extends to 2024 so the classifier operates against a current
climate baseline when projecting scenarios.

Data source
-----------
TerraClimate monthly data at 1/24 degree from:
    https://www.climatologylab.org/terraclimate.html
Annual NetCDFs per variable (ppt, tmax, tmin, pet, soil, aet) for years
2013-2024 must be present under TERRACLIMATE_LOCAL (env or default path).

Run
---
  export TERRACLIMATE_LOCAL=/path/to/TerraClimate_annuals/
  python scripts/refresh_terraclimate_2024.py

  # dry-run to just audit missing files:
  python scripts/refresh_terraclimate_2024.py --dry-run
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np
import rasterio
import xarray as xr
from rasterio.enums import Resampling
from rasterio.transform import from_origin

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
from config import PREDICTORS_DIR

TC_LOCAL = Path(os.environ.get(
    "TERRACLIMATE_LOCAL",
    Path(os.environ.get("MR_GWASSER_DATA", "./data")) / "terraclimate",
))

YEARS = list(range(2013, 2025))  # 2013-2024 inclusive

# TerraClimate variable name -> (filename stem, output target file)
MEAN_VARS = {
    "ppt":  ("TRCLM_precp.tif",   "mm"),
    "tmax": ("TRCLM_Tmax.tif",    "degC"),
    "aet":  ("TRCLM_ET.tif",      "mm"),
    "pet":  ("TRCLM_RET.tif",     "mm"),
    "soil": ("TRCLM_soil.tif",    "mm"),
}

# Trend variables: TerraClimate var -> output filename
TREND_VARS = {
    "ppt":  "ppt_trend_2013_2024.tif",
    "tmax": "tmax_trend_2013_2024.tif",
    "tmin": "tmin_trend_2013_2024.tif",
    "pet":  "pet_trend_2013_2024.tif",
}


def audit_inputs() -> list[Path]:
    """Return missing files; print a report."""
    missing = []
    required_vars = set(MEAN_VARS.keys()) | set(TREND_VARS.keys())
    for var in required_vars:
        for yr in YEARS:
            fn = TC_LOCAL / f"TerraClimate_{var}_{yr}.nc"
            if not fn.exists():
                missing.append(fn)
    return missing


def load_annual_stack(var: str) -> xr.DataArray:
    """Concatenate annual files into (time, lat, lon) and aggregate to annual mean."""
    dss = []
    for yr in YEARS:
        fn = TC_LOCAL / f"TerraClimate_{var}_{yr}.nc"
        ds = xr.open_dataset(fn)
        da = ds[var]
        annual = da.mean(dim="time") if "time" in da.dims else da
        annual = annual.expand_dims(year=[yr])
        dss.append(annual)
        ds.close()
    return xr.concat(dss, dim="year")


def compute_mean(stack: xr.DataArray) -> np.ndarray:
    return stack.mean(dim="year").values.astype(np.float32)


def compute_slope(stack: xr.DataArray) -> np.ndarray:
    """Pixel-wise OLS slope over the year axis (units: per year)."""
    years = stack["year"].values.astype(float)
    y_mean = years.mean()
    y_var = ((years - y_mean) ** 2).sum()
    arr = stack.values  # (n_years, lat, lon)
    a_mean = arr.mean(axis=0)
    centred_years = (years - y_mean)[:, None, None]
    centred_vals = arr - a_mean[None, :, :]
    slope = (centred_years * centred_vals).sum(axis=0) / y_var
    return slope.astype(np.float32)


def reproject_to_target(src_arr: np.ndarray, src_ds: xr.DataArray, target_tif: Path,
                        method: Resampling = Resampling.bilinear) -> np.ndarray:
    """Warp from TerraClimate's native 1/24 grid to the predictor 0.02 grid."""
    src_transform = from_origin(
        float(src_ds.lon.min().item()) - 0.0208333 / 2,
        float(src_ds.lat.max().item()) + 0.0208333 / 2,
        0.0208333, 0.0208333,
    )
    with rasterio.open(target_tif) as dst_meta:
        dst_transform = dst_meta.transform
        dst_shape = dst_meta.shape
        dst_crs = dst_meta.crs

    out = np.full(dst_shape, np.nan, dtype=np.float32)
    rasterio.warp.reproject(
        source=src_arr,
        destination=out,
        src_transform=src_transform,
        src_crs="EPSG:4326",
        dst_transform=dst_transform,
        dst_crs=dst_crs,
        resampling=method,
    )
    return out


def write_tif(path: Path, arr: np.ndarray, reference_tif: Path) -> None:
    with rasterio.open(reference_tif) as src:
        profile = src.profile.copy()
    profile.update(dtype="float32", count=1, nodata=-9999.0, compress="lzw")
    out = np.where(np.isfinite(arr), arr, -9999.0).astype(np.float32)
    with rasterio.open(path, "w", **profile) as dst:
        dst.write(out, 1)
    print(f"  wrote {path.name}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true",
                        help="only audit required TerraClimate files")
    args = parser.parse_args()

    print(f"[terraclim-refresh] TerraClimate source: {TC_LOCAL}")
    print(f"[terraclim-refresh] output grid:        {PREDICTORS_DIR}")
    print(f"[terraclim-refresh] target window:      2013-2024")

    missing = audit_inputs()
    if missing:
        print(f"[terraclim-refresh] MISSING {len(missing)} monthly/annual source files, e.g.:")
        for p in missing[:6]:
            print(f"    {p}")
        print(
            f"\n  Download from climatologylab.org/terraclimate.html and place under\n"
            f"  {TC_LOCAL}. Expected per-variable-per-year annual NetCDF.\n"
            "  With full data in place, re-run without --dry-run."
        )
        return 1
    if args.dry_run:
        print("[terraclim-refresh] all required files present; --dry-run exit.")
        return 0

    # Import rasterio.warp lazily; only needed for the actual refresh.
    global rasterio
    import rasterio.warp  # noqa: F401

    pred_dir = Path(PREDICTORS_DIR)

    # Mean predictors
    for var, (tif_name, _unit) in MEAN_VARS.items():
        print(f"[mean] {var} -> {tif_name}")
        stack = load_annual_stack(var)
        mean_arr = compute_mean(stack)
        warped = reproject_to_target(mean_arr, stack, pred_dir / tif_name)
        write_tif(pred_dir / tif_name, warped, pred_dir / tif_name)

    # Trend predictors (new filenames)
    for var, out_name in TREND_VARS.items():
        print(f"[trend] {var} -> {out_name}")
        stack = load_annual_stack(var)
        slope_arr = compute_slope(stack)
        # Use an existing predictor tif as reference for the output profile.
        ref = pred_dir / "TRCLM_precp.tif"
        warped = reproject_to_target(slope_arr, stack, ref)
        write_tif(pred_dir / out_name, warped, ref)

    print("\n[terraclim-refresh] done. Remember to:")
    print("  - Remove or archive the old *_trend_2013_2019.tif files")
    print("  - Update predictor_lookup.md with the new filenames")
    print("  - Re-run scripts/regen_feature_importance.py to retrain the RF")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
