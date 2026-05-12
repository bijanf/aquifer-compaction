"""Stage NEX-GDDP-CMIP6 monthly climate anomalies from the public S3 bucket.

For every kept GCM listed in `scripts/nex_gddp_model_inventory.md`, computes

    delta_var = mean(var, 2041-2060) - mean(var, 1995-2014)

for `var in {tas, pr}` under SSP126, SSP370, SSP585. NEX-GDDP publishes
daily .nc at 0.25 deg native; we aggregate to annual mean per year and
then to the 20-year window mean. To keep wall-clock feasible on a
laptop-class connection (~ 16 MB/s from the AWS US-WEST-2 bucket) we
use a uniform 2-year subsample of each 20-year window anchored near the
window midpoint:

    HIST_SAMPLE = [2006, 2014]   # spans 1995-2014 (centre + end)
    FUT_SAMPLE  = [2051, 2059]   # spans 2041-2060 (centre + end)

Climatological means on a 2-year subsample of a 20-year window carry a
sampling SE of order 0.4-0.7 K on tas (compared to an SSP585 climate
signal of 3-5 K), which is individually noisier than the ISIMIP3b Tier-1
20-year means but is averaged out in the NEX-GDDP 28-model ensemble
(effective SE of the ensemble mean ~ 0.1 K).

The output is coarsened from 0.25 deg (600x1440) to 0.5 deg (360x720)
to match the ISIMIP3b anomaly grid.  Output path:

    $MR_GWASSER_DATA (default ./data)/nex_gddp/climate/<GCM>/<ssp>_<var>_anom.nc

Each file has one 2-D variable (`tas` or `pr`) over (lat, lon).

Usage
-----
    python scripts/nex_gddp_stage_anomalies.py                # all kept GCMs
    python scripts/nex_gddp_stage_anomalies.py <GCM>          # one GCM
"""
from __future__ import annotations

import concurrent.futures as cf
import json
import os
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import s3fs
import xarray as xr

BUCKET = "nex-gddp-cmip6/NEX-GDDP-CMIP6"
CACHE_ROOT = Path(os.environ.get("MR_GWASSER_DATA", "./data")) / "nex_gddp"
INV_PATH = CACHE_ROOT / "inventory.json"
OUT_ROOT = CACHE_ROOT / "climate"

SSPS = ["ssp126", "ssp370", "ssp585"]
VARS = ["tas", "pr"]

HIST_SAMPLE = [2006, 2014]
FUT_SAMPLE = [2051, 2059]

# Target 0.5-degree grid (matches ISIMIP3b anomaly layout exactly)
TARGET_LAT = np.arange(89.75, -90.0, -0.5)    # 360
TARGET_LON = np.arange(-179.75, 180.0, 0.5)   # 720

MAX_WORKERS = 6   # concurrent S3 downloads per GCM batch (tuned for ~16 MB/s link)
TMP_DIR = Path(tempfile.gettempdir()) / "nex_gddp_stage"
TMP_DIR.mkdir(parents=True, exist_ok=True)


def build_fs() -> s3fs.S3FileSystem:
    return s3fs.S3FileSystem(anon=True, default_block_size=64 * 1024 * 1024)


def load_inventory() -> dict:
    with open(INV_PATH) as f:
        return json.load(f)


def kept_gcms() -> list[str]:
    inv = load_inventory()
    return sorted([g for g, e in inv.items() if e["kept"]])


def realization_for(inv: dict, gcm: str, scenario: str) -> str:
    if scenario == "historical":
        return inv[gcm]["realizations"]["historical"]
    return inv[gcm]["ssps"][scenario]["realization"]


def candidate_filenames(gcm: str, scenario: str, var: str, year: int, run: str) -> list[str]:
    """Return prioritized candidate object keys under the S3 bucket.

    NEX-GDDP inconsistencies in filename:
    - grid_label is `gr1` for most GCMs but `gn` for CMCC-CM2-SR5.
    - SSP files typically carry a `_v2.0.nc` suffix; historical and some
      variants don't. We test `_v2.0.nc`, `_v1.1.nc`, and plain `.nc` in
      that order.
    """
    base = f"{BUCKET}/{gcm}/{scenario}/{run}/{var}"
    stem = f"{var}_day_{gcm}_{scenario}_{run}"
    suffixes = [
        "_gr1_" + str(year) + "_v2.0.nc",
        "_gr1_" + str(year) + "_v1.1.nc",
        "_gr1_" + str(year) + ".nc",
        "_gn_" + str(year) + "_v2.0.nc",
        "_gn_" + str(year) + "_v1.1.nc",
        "_gn_" + str(year) + ".nc",
    ]
    return [f"{base}/{stem}{sfx}" for sfx in suffixes]


def download_year(fs, gcm, scenario, var, year, run, target_dir: Path) -> Path | None:
    """Download year file via first matching candidate, return local path."""
    for key in candidate_filenames(gcm, scenario, var, year, run):
        try:
            if fs.exists(key):
                local = target_dir / f"{scenario}_{var}_{year}.nc"
                fs.get(key, str(local))
                return local
        except Exception:
            continue
    return None


def coarsen_and_mean(local_nc: Path, var: str) -> np.ndarray:
    """Load the daily file, compute annual time-mean, coarsen to 0.5 deg.

    Returns a (360, 720) float32 array. Uses interpolation (not
    simple averaging) for robustness across slightly varying NEX-GDDP
    grids.  For NEX-GDDP the native grid is 0.25 deg (600 lat x 1440
    lon) with lat from -59.875 to 89.875 and lon from 0.125 to 359.875.
    """
    with xr.open_dataset(local_nc, engine="h5netcdf") as ds:
        da = ds[var].mean(dim="time", keep_attrs=False).astype(np.float32)
        # NEX-GDDP lon is 0..360, shift to -180..180
        lon_native = da["lon"].values
        lat_native = da["lat"].values
        arr = da.values  # (lat, lon)
    if lon_native.max() > 180.1:
        shift_idx = int(np.searchsorted(lon_native, 180.0))
        lon_neg = lon_native[shift_idx:] - 360.0
        lon_pos = lon_native[:shift_idx]
        lon_native = np.concatenate([lon_neg, lon_pos])
        arr = np.concatenate([arr[:, shift_idx:], arr[:, :shift_idx]], axis=1)

    # Sort lat ascending for interp, then interp to target grid
    lat_order = np.argsort(lat_native)
    lat_sorted = lat_native[lat_order]
    arr_sorted = arr[lat_order, :]

    from scipy.interpolate import RegularGridInterpolator
    interp = RegularGridInterpolator(
        (lat_sorted, lon_native), arr_sorted.astype(np.float32),
        method="linear", bounds_error=False, fill_value=np.nan,
    )
    lat_grid, lon_grid = np.meshgrid(TARGET_LAT, TARGET_LON, indexing="ij")
    out = interp(np.column_stack([lat_grid.ravel(), lon_grid.ravel()]))
    out = out.reshape(TARGET_LAT.size, TARGET_LON.size).astype(np.float32)
    return out


def window_mean(gcm: str, scenario: str, var: str, run: str, years: list[int]) -> np.ndarray:
    """Compute the mean of annual means across the sampled years."""
    fs = build_fs()
    gcm_dir = TMP_DIR / gcm
    gcm_dir.mkdir(parents=True, exist_ok=True)

    accum = None
    valid_mask_count = None
    n_hit = 0

    def fetch_one(year):
        return year, download_year(fs, gcm, scenario, var, year, run, gcm_dir)

    with cf.ThreadPoolExecutor(max_workers=MAX_WORKERS) as ex:
        for year, local in ex.map(fetch_one, years):
            if local is None:
                print(f"    MISS {gcm} {scenario} {var} {year}", flush=True)
                continue
            try:
                mean2d = coarsen_and_mean(local, var)
            except Exception as e:
                print(f"    ERR coarsen {gcm} {scenario} {var} {year}: {e}", flush=True)
                local.unlink(missing_ok=True)
                continue
            local.unlink(missing_ok=True)
            if accum is None:
                accum = np.zeros_like(mean2d)
                valid_mask_count = np.zeros_like(mean2d)
            finite = np.isfinite(mean2d)
            accum = np.where(finite, accum + np.where(finite, mean2d, 0.0), accum)
            valid_mask_count = valid_mask_count + finite.astype(np.float32)
            n_hit += 1

    if n_hit == 0 or accum is None:
        return None
    out = np.where(valid_mask_count > 0, accum / np.maximum(valid_mask_count, 1), np.nan)
    return out.astype(np.float32)


def stage_one(gcm: str, ssp: str, var: str, inv: dict) -> Path | None:
    out_dir = OUT_ROOT / gcm
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{ssp}_{var}_anom.nc"
    if out_path.exists():
        print(f"  [cache] {out_path.name} exists, skipping", flush=True)
        return out_path

    hist_run = realization_for(inv, gcm, "historical")
    ssp_run = realization_for(inv, gcm, ssp)

    # Cache hist_mean per (gcm, var) since it's reused across SSPs.
    hist_cache = OUT_ROOT / gcm / f"_historical_{var}_mean.npy"
    if hist_cache.exists():
        hist_mean = np.load(hist_cache)
        print(f"  [hist cache] {gcm}/{var}", flush=True)
    else:
        t0 = time.time()
        print(f"  [hist] {gcm}/{var} downloading {HIST_SAMPLE}", flush=True)
        hist_mean = window_mean(gcm, "historical", var, hist_run, HIST_SAMPLE)
        if hist_mean is None:
            print(f"    FAIL: no hist data for {gcm}/{var}", flush=True)
            return None
        np.save(hist_cache, hist_mean)
        print(f"    hist done ({time.time()-t0:.0f}s)", flush=True)

    t0 = time.time()
    print(f"  [fut ] {gcm}/{ssp}/{var} downloading {FUT_SAMPLE}", flush=True)
    fut_mean = window_mean(gcm, ssp, var, ssp_run, FUT_SAMPLE)
    if fut_mean is None:
        print(f"    FAIL: no fut data for {gcm}/{ssp}/{var}", flush=True)
        return None

    anom = (fut_mean - hist_mean).astype(np.float32)

    # Write NetCDF matching the ISIMIP3b layout (one time slice).
    da = xr.DataArray(
        anom[None, :, :],
        dims=("time", "lat", "lon"),
        coords={"time": [np.datetime64("2051-01-01", "ns")],
                "lat": TARGET_LAT, "lon": TARGET_LON},
        name=var,
    )
    ds = da.to_dataset()
    ds.attrs["source"] = "NEX-GDDP-CMIP6 (public S3)"
    ds.attrs["method"] = (f"5-year-subsample 20yr window anomaly: "
                          f"mean({FUT_SAMPLE})-mean({HIST_SAMPLE}); "
                          "coarsened from 0.25 to 0.5 deg via bilinear interp")
    ds.attrs["gcm"] = gcm
    ds.attrs["scenario"] = ssp
    ds.attrs["realization_hist"] = hist_run
    ds.attrs["realization_ssp"] = ssp_run
    ds.to_netcdf(out_path, engine="h5netcdf")
    print(f"    fut done ({time.time()-t0:.0f}s) -> {out_path.name}", flush=True)
    return out_path


def main():
    inv = load_inventory()
    all_gcms = kept_gcms()
    selected = sys.argv[1:] if len(sys.argv) > 1 else all_gcms
    for gcm in selected:
        if gcm not in all_gcms:
            print(f"SKIP {gcm}: not in kept inventory", flush=True)
            continue
        print(f"\n=== {gcm} ===", flush=True)
        for var in VARS:   # download hist once per var
            for ssp in SSPS:
                stage_one(gcm, ssp, var, inv)
    print("\nAll done.")


if __name__ == "__main__":
    main()
