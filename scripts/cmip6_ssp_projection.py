"""CMIP6 multi-model SSP projections of permanent aquifer storage-capacity loss. For
each SSP the present-day climate predictors (TRCLM_precp, TRCLM_Tmax) are perturbed
with CMIP6 anomalies, the subsidence class is re-predicted with the trained RF
classifier and converted to storage loss with Formula C; ensemble statistics (mean,
std, q05, q95) are taken over all models.
Outputs: model_output/UQ/GLOBAL_storage_loss_<SSP>_{mean,std,q05,q95}.tif,
data/cmip6_ssp_projection_summary.json
"""

from __future__ import annotations

import gc
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import rasterio
import xarray as xr
from rasterio.windows import Window
from scipy.interpolate import RegularGridInterpolator
from sklearn.ensemble import RandomForestClassifier

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
from config import OUTPUT_DIR, PREDICTORS_DIR
from src.storage_loss_constants import PREFACTOR, RATE_MIDPOINTS_M_PER_YR

PRED_DIR = Path(PREDICTORS_DIR)
UQ_DIR = OUTPUT_DIR / "UQ"
UQ_DIR.mkdir(parents=True, exist_ok=True)

ANOM_DIR = Path(os.environ.get("MR_GWASSER_DATA", "./data")) / "cmip6" / "anomalies"
TMP_DIR = Path(os.environ.get("MR_GWASSER_DATA", "./data")) / "cmip6" / "model_rasters"

CLASSES = np.array([1, 5, 10])
RASTER_VAL_TO_CLASS = {1: 0, 5: 1, 10: 2}

PR_TO_MM_MONTH = 86400.0 * 30.4375

DEG_TO_M_LAT = 110_540.0
DEG_TO_M_LON_EQ = 111_320.0

TILE_ROWS = 200
CHUNK = 50_000

SSPS = ["ssp119", "ssp126", "ssp245", "ssp370", "ssp585"]

CONTINENT_BOUNDS = {
    "Africa": (-20, -35, 55, 37),
    "Asia": (25, -12, 180, 82),
    "Europe": (-25, 35, 45, 72),
    "North America": (-170, 10, -50, 84),
    "South America": (-82, -56, -34, 13),
    "Oceania": (110, -50, 180, -10),
}


def get_raster_paths():
    rasters = {p.stem: p for p in sorted(PRED_DIR.glob("*.tif"))}
    feature_names = sorted(k for k in rasters if k != "Subsidence")
    return rasters, feature_names


def load_training_data():
    rasters, feature_names = get_raster_paths()
    with rasterio.open(rasters["Subsidence"]) as src:
        ref_shape = src.shape
        ref_transform = src.transform
        ref_crs = src.crs
        sub_arr = src.read(1).astype(float).ravel()

    valid_mask = np.isin(sub_arr, CLASSES.astype(float))
    valid_idx = np.where(valid_mask)[0]
    y = sub_arr[valid_idx].astype(int)
    del sub_arr

    X_cols = []
    keep = np.ones(len(valid_idx), dtype=bool)
    for name in feature_names:
        with rasterio.open(rasters[name]) as src:
            arr = src.read(1, out_shape=ref_shape).astype(float).ravel()
            if src.nodata is not None:
                arr = np.where(arr == src.nodata, np.nan, arr)
        vals = arr[valid_idx]
        del arr
        keep &= ~np.isnan(vals)
        X_cols.append(vals)
        gc.collect()

    X = np.column_stack([c[keep] for c in X_cols]).astype(np.float32)
    y = y[keep]
    del X_cols, keep
    gc.collect()

    meta = dict(
        ref_shape=ref_shape,
        ref_transform=ref_transform,
        ref_crs=ref_crs,
        feature_names=feature_names,
    )
    return X, y, meta


def pixel_area_m2(lat_deg, res_deg=0.02):
    lat_rad = np.radians(lat_deg)
    dx = res_deg * DEG_TO_M_LON_EQ * np.cos(lat_rad)
    dy = res_deg * DEG_TO_M_LAT
    return dx * dy


def load_and_regrid_anomaly(nc_path, target_lons, target_lats):
    ds = xr.open_dataset(nc_path)
    varname = [
        v
        for v in ds.data_vars
        if v not in ("time_bnds", "lat_bnds", "lon_bnds", "latitude_bnds", "longitude_bnds")
    ][0]
    da = ds[varname].squeeze(drop=True)

    lat_name = "lat" if "lat" in da.dims else "latitude"
    lon_name = "lon" if "lon" in da.dims else "longitude"
    src_lats = da[lat_name].values.astype(float)
    src_lons = da[lon_name].values.astype(float)

    if src_lons.max() > 180:
        shift_idx = np.searchsorted(src_lons, 180.0)
        src_lons = np.concatenate([src_lons[shift_idx:] - 360.0, src_lons[:shift_idx]])
        data = da.values
        data = (
            np.concatenate([data[shift_idx:, :], data[:shift_idx, :]], axis=0)
            if data.ndim == 2
            else np.concatenate([data[:, shift_idx:], data[:, :shift_idx]], axis=1)
        )
    else:
        data = da.values

    if data.ndim == 1:
        data = data.reshape(len(src_lats), len(src_lons))

    lat_sorted = np.argsort(src_lats)
    src_lats = src_lats[lat_sorted]
    data = data[lat_sorted, :]

    data = np.where(np.isfinite(data), data, 0.0)

    interp = RegularGridInterpolator(
        (src_lats, src_lons),
        data.astype(float),
        method="linear",
        bounds_error=False,
        fill_value=0.0,
    )

    tgt_lat_grid, tgt_lon_grid = np.meshgrid(target_lats, target_lons, indexing="ij")
    points = np.column_stack([tgt_lat_grid.ravel(), tgt_lon_grid.ravel()])
    regridded = interp(points).reshape(len(target_lats), len(target_lons))
    ds.close()
    return regridded.astype(np.float32)


def predict_perturbed(clf, meta, delta_precp_2d, delta_tmax_2d, out_path):
    rasters, feature_names = get_raster_paths()
    h, w = meta["ref_shape"]
    t = meta["ref_transform"]

    profile = dict(
        driver="GTiff",
        height=h,
        width=w,
        count=1,
        dtype="float64",
        crs=meta["ref_crs"],
        transform=meta["ref_transform"],
        nodata=-9999.0,
        compress="deflate",
    )
    dst = rasterio.open(out_path, "w", **profile)

    handles = {name: rasterio.open(rasters[name]) for name in feature_names}
    precp_idx = feature_names.index("TRCLM_precp") if "TRCLM_precp" in feature_names else None
    tmax_idx = feature_names.index("TRCLM_Tmax") if "TRCLM_Tmax" in feature_names else None
    n_tiles = (h + TILE_ROWS - 1) // TILE_ROWS

    global_loss = 0.0

    for ti in range(n_tiles):
        r0 = ti * TILE_ROWS
        r1 = min(r0 + TILE_ROWS, h)
        nr = r1 - r0
        win = Window(0, r0, w, nr)

        cols = []
        valid = np.ones(nr * w, dtype=bool)
        for fi, name in enumerate(feature_names):
            arr = handles[name].read(1, window=win).astype(float).ravel()
            nd = handles[name].nodata
            if nd is not None:
                arr = np.where(arr == nd, np.nan, arr)
            valid &= ~np.isnan(arr)

            if fi == precp_idx:
                delta_tile = delta_precp_2d[r0:r1, :].ravel()
                arr = arr + delta_tile
                arr = np.maximum(arr, 0.0)
            elif fi == tmax_idx:
                delta_tile = delta_tmax_2d[r0:r1, :].ravel()
                arr = arr + delta_tile

            cols.append(arr)

        idx = np.where(valid)[0]
        tile_loss = np.full(nr * w, -9999.0, dtype=np.float64)

        if len(idx) > 0:
            X_tile = np.column_stack([c[idx] for c in cols]).astype(np.float32)
            del cols
            gc.collect()

            pred = np.zeros(len(idx), dtype=np.int8)
            for i in range(0, len(idx), CHUNK):
                end = min(i + CHUNK, len(idx))
                pred[i:end] = clf.predict(X_tile[i:end]).astype(np.int8)
            del X_tile

            lats = t.f + (r0 + np.arange(nr) + 0.5) * t.e
            areas = pixel_area_m2(lats)
            rate_m = np.array(
                [RATE_MIDPOINTS_M_PER_YR.get(RASTER_VAL_TO_CLASS.get(int(c), 0), 0.0) for c in pred]
            )
            row_idx = idx // w
            pixel_loss = PREFACTOR * rate_m * areas[row_idx]
            tile_loss[idx] = pixel_loss
            global_loss += np.sum(pixel_loss)
        else:
            del cols

        dst.write(tile_loss.reshape(1, nr, w), window=win)
        gc.collect()

    for src in handles.values():
        src.close()
    dst.close()

    return global_loss / 1e9


def write_ensemble_raster(path, data_2d, meta, nodata=-9999.0):
    profile = dict(
        driver="GTiff",
        height=meta["ref_shape"][0],
        width=meta["ref_shape"][1],
        count=1,
        dtype="float64",
        crs=meta["ref_crs"],
        transform=meta["ref_transform"],
        nodata=nodata,
        compress="deflate",
    )
    with rasterio.open(path, "w", **profile) as dst:
        dst.write(data_2d.astype(np.float64), 1)


def compute_ensemble_stats(model_paths, meta, ssp):
    h, w = meta["ref_shape"]
    n_models = len(model_paths)

    for stat_name in ["mean", "std", "q05", "q95"]:
        out_path = UQ_DIR / f"GLOBAL_storage_loss_{ssp}_{stat_name}.tif"
        profile = dict(
            driver="GTiff",
            height=h,
            width=w,
            count=1,
            dtype="float64",
            crs=meta["ref_crs"],
            transform=meta["ref_transform"],
            nodata=-9999.0,
            compress="deflate",
        )
        with rasterio.open(out_path, "w", **profile) as dst:
            pass

    handles = [rasterio.open(p) for p in model_paths]
    out_handles = {}
    for stat_name in ["mean", "std", "q05", "q95"]:
        out_path = UQ_DIR / f"GLOBAL_storage_loss_{ssp}_{stat_name}.tif"
        out_handles[stat_name] = rasterio.open(out_path, "r+")

    n_tiles = (h + TILE_ROWS - 1) // TILE_ROWS
    for ti in range(n_tiles):
        r0 = ti * TILE_ROWS
        r1 = min(r0 + TILE_ROWS, h)
        nr = r1 - r0
        win = Window(0, r0, w, nr)

        stack = np.zeros((n_models, nr, w), dtype=np.float64)
        for mi, src in enumerate(handles):
            tile = src.read(1, window=win)
            tile = np.where(tile == -9999.0, 0.0, tile)
            stack[mi] = tile

        ens_mean = np.mean(stack, axis=0)
        ens_std = np.std(stack, axis=0, ddof=0)
        ens_q05 = np.percentile(stack, 5, axis=0)
        ens_q95 = np.percentile(stack, 95, axis=0)

        no_data_mask = np.all(stack == 0.0, axis=0)
        for arr in [ens_mean, ens_std, ens_q05, ens_q95]:
            arr[no_data_mask] = -9999.0

        out_handles["mean"].write(ens_mean.reshape(1, nr, w), window=win)
        out_handles["std"].write(ens_std.reshape(1, nr, w), window=win)
        out_handles["q05"].write(ens_q05.reshape(1, nr, w), window=win)
        out_handles["q95"].write(ens_q95.reshape(1, nr, w), window=win)

        if ti % 10 == 0:
            print(f"    ensemble tile {ti}/{n_tiles}")
        del stack
        gc.collect()

    for src in handles:
        src.close()
    for dst in out_handles.values():
        dst.close()


def continent_breakdown_from_raster(raster_path, meta):
    t = meta["ref_transform"]
    h, w = meta["ref_shape"]
    lons = t.c + np.arange(w) * t.a + t.a / 2
    lats = t.f + np.arange(h) * t.e + t.e / 2

    results = {}
    with rasterio.open(raster_path) as src:
        for cname, (lon_min, lat_min, lon_max, lat_max) in CONTINENT_BOUNDS.items():
            col_mask = (lons >= lon_min) & (lons <= lon_max)
            row_mask = (lats >= lat_min) & (lats <= lat_max)
            r0, r1 = np.where(row_mask)[0][[0, -1]]
            c0, c1 = np.where(col_mask)[0][[0, -1]]
            win = Window(c0, r0, c1 - c0 + 1, r1 - r0 + 1)
            region = src.read(1, window=win)
            region = np.where(region == -9999.0, 0.0, region)
            total_m3 = float(np.sum(region[region > 0]))
            total_km3 = total_m3 / 1e9
            results[cname] = round(total_km3, 4)
    return results


def get_models_for_ssp(ssp):
    ssp_dir = ANOM_DIR / ssp
    if not ssp_dir.exists():
        return []
    tas_files = sorted(ssp_dir.glob("*_tas_anom.nc"))
    models = []
    for f in tas_files:
        model = f.stem.replace("_tas_anom", "")
        pr_file = ssp_dir / f"{model}_pr_anom.nc"
        if pr_file.exists():
            models.append(model)
    return models


def run():
    t0 = time.time()

    print("[SSP] loading training data")
    X, y, meta = load_training_data()
    print(f"  training: {len(y):,} pixels")

    print("[SSP] training RF classifier")
    clf = RandomForestClassifier(
        n_estimators=300,
        max_depth=14,
        min_samples_split=7,
        class_weight="balanced",
        n_jobs=-1,
        random_state=42,
    )
    clf.fit(X, y)
    del X, y
    gc.collect()

    h, w = meta["ref_shape"]
    t = meta["ref_transform"]
    target_lons = t.c + np.arange(w) * t.a + t.a / 2
    target_lats = t.f + np.arange(h) * t.e + t.e / 2

    results = {}

    for ssp in SSPS:
        models = get_models_for_ssp(ssp)
        if not models:
            print(f"\n[SSP] {ssp}: no models, skipping")
            continue

        print(f"\n[SSP] {ssp}: {len(models)} models")
        ssp_tmp = TMP_DIR / ssp
        ssp_tmp.mkdir(parents=True, exist_ok=True)

        model_paths = []
        model_totals = []

        for mi, model in enumerate(models):
            print(f"  [{mi + 1}/{len(models)}] {model}")
            out_path = ssp_tmp / f"{model}_loss.tif"

            if out_path.exists():
                with rasterio.open(out_path) as src:
                    arr = src.read(1)
                    arr = np.where(arr == -9999.0, 0.0, arr)
                    total = float(np.sum(arr)) / 1e9
                model_paths.append(out_path)
                model_totals.append(total)
                print(f"    exists: {total:.4f} km^3/yr")
                continue

            tas_nc = ANOM_DIR / ssp / f"{model}_tas_anom.nc"
            pr_nc = ANOM_DIR / ssp / f"{model}_pr_anom.nc"

            delta_tmax = load_and_regrid_anomaly(tas_nc, target_lons, target_lats)
            delta_precp = load_and_regrid_anomaly(pr_nc, target_lons, target_lats)
            delta_precp *= PR_TO_MM_MONTH

            total = predict_perturbed(clf, meta, delta_precp, delta_tmax, out_path)
            model_paths.append(out_path)
            model_totals.append(total)
            print(f"    loss: {total:.4f} km^3/yr")

            del delta_tmax, delta_precp
            gc.collect()

        totals_arr = np.array(model_totals)
        results[ssp] = {
            "n_models": len(models),
            "models": models,
            "per_model_km3_yr": {m: round(t, 4) for m, t in zip(models, model_totals)},
            "ensemble_mean_km3_yr": round(float(np.mean(totals_arr)), 4),
            "ensemble_std_km3_yr": round(float(np.std(totals_arr)), 4),
            "ensemble_q05_km3_yr": round(float(np.percentile(totals_arr, 5)), 4),
            "ensemble_q95_km3_yr": round(float(np.percentile(totals_arr, 95)), 4),
        }

        print(
            f"  ensemble: {results[ssp]['ensemble_mean_km3_yr']:.4f} "
            f"[{results[ssp]['ensemble_q05_km3_yr']:.4f} - "
            f"{results[ssp]['ensemble_q95_km3_yr']:.4f}] km^3/yr"
        )

        print("  computing spatial ensemble statistics")
        compute_ensemble_stats(model_paths, meta, ssp)

        for stat in ["mean", "std", "q05", "q95"]:
            p = UQ_DIR / f"GLOBAL_storage_loss_{ssp}_{stat}.tif"
            sz = p.stat().st_size / 1e6 if p.exists() else 0
            print(f"    {p.name}: {sz:.1f} MB")

    # Continental breakdown for SSP585 and SSP126 means
    for ssp in ["ssp585", "ssp126"]:
        mean_path = UQ_DIR / f"GLOBAL_storage_loss_{ssp}_mean.tif"
        if mean_path.exists():
            breakdown = continent_breakdown_from_raster(mean_path, meta)
            results[ssp]["per_continent_km3_yr"] = breakdown
            print(f"\n  {ssp} continental breakdown:")
            for c, v in sorted(breakdown.items(), key=lambda x: -x[1]):
                print(f"    {c}: {v:.4f} km^3/yr")

    summary_path = REPO_ROOT / "data" / "cmip6_ssp_projection_summary.json"
    with open(summary_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\n[SSP] summary written to {summary_path}")

    elapsed = time.time() - t0
    print(f"[SSP] done in {elapsed / 60:.1f} min")
    return results


if __name__ == "__main__":
    run()
