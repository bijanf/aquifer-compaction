"""
Global classifier-derived permanent aquifer storage-capacity loss raster.

Trains the 3-class RF on global labelled pixels (Subsidence.tif values
{1, 5, 10} cm/yr) and predicts on every pixel with valid features.
Converts predictions to storage-capacity loss [km^3/yr] via Formula C:

    V_capacity_lost = f_inel * n * Δb * A

with f_inel = 0.5 (inelastic fraction; Galloway 2011) and n = 0.4
(aquitard porosity; Freeze & Cherry 1979).  Prefactor = 0.20.

This is a midpoint-only estimate; UQ bounds live in the per-region
quantile retrains.

Outputs:
    model_output/UQ/GLOBAL_storage_loss_q50.tif       — native 0.02° grid
    model_output/UQ/GLOBAL_storage_loss_q50_1deg.tif   — 1° aggregated for GRACE
"""
from __future__ import annotations

import gc
import json
import sys
import time
from pathlib import Path

import numpy as np
import rasterio
from rasterio.transform import from_bounds
from rasterio.windows import Window
from sklearn.ensemble import RandomForestClassifier

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
from config import PREDICTORS_DIR, OUTPUT_DIR
from src.storage_loss_constants import (
    PREFACTOR,
    RATE_MIDPOINTS_M_PER_YR,
    compute_spatial_prefactor,
    CLAY_RASTER_NAME,
    CONFINING_RASTER_NAME,
)

PRED_DIR = Path(PREDICTORS_DIR)
UQ_DIR = OUTPUT_DIR / "UQ"
UQ_DIR.mkdir(parents=True, exist_ok=True)

CLASSES = np.array([1, 5, 10])
# Map subsidence raster values to Formula-C class indices
RASTER_VAL_TO_CLASS = {1: 0, 5: 1, 10: 2}

DEG_TO_M_LAT = 110_540.0
DEG_TO_M_LON_EQ = 111_320.0

TILE_ROWS = 500
CHUNK = 50_000

CONTINENT_BOUNDS = {
    "Africa":        (-20, -35, 55, 37),
    "Asia":          (25, -12, 180, 82),
    "Europe":        (-25, 35, 45, 72),
    "North America": (-170, 10, -50, 84),
    "South America": (-82, -56, -34, 13),
    "Oceania":       (110, -50, 180, -10),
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
    print(f"  labelled pixels: {len(valid_idx):,}")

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

    meta = dict(ref_shape=ref_shape, ref_transform=ref_transform,
                ref_crs=ref_crs, feature_names=feature_names)
    return X, y, meta


def pixel_area_m2(lat_deg, res_deg=0.02):
    lat_rad = np.radians(lat_deg)
    dx = res_deg * DEG_TO_M_LON_EQ * np.cos(lat_rad)
    dy = res_deg * DEG_TO_M_LAT
    return dx * dy


def predict_and_convert(clf, meta, prefactor_2d=None):
    rasters, feature_names = get_raster_paths()
    h, w = meta["ref_shape"]
    t = meta["ref_transform"]

    loss_2d = np.zeros((h, w), dtype=np.float64)
    class_2d = np.zeros((h, w), dtype=np.int8)

    handles = {name: rasterio.open(rasters[name]) for name in feature_names}
    n_tiles = (h + TILE_ROWS - 1) // TILE_ROWS

    for ti in range(n_tiles):
        r0 = ti * TILE_ROWS
        r1 = min(r0 + TILE_ROWS, h)
        nr = r1 - r0
        win = Window(0, r0, w, nr)

        cols = []
        valid = np.ones(nr * w, dtype=bool)
        for name in feature_names:
            arr = handles[name].read(1, window=win).astype(float).ravel()
            nd = handles[name].nodata
            if nd is not None:
                arr = np.where(arr == nd, np.nan, arr)
            valid &= ~np.isnan(arr)
            cols.append(arr)

        idx = np.where(valid)[0]
        if len(idx) == 0:
            if ti % 5 == 0:
                print(f"  tile {ti}/{n_tiles}: skip")
            continue

        X_tile = np.column_stack([c[idx] for c in cols]).astype(np.float32)
        del cols
        gc.collect()

        pred = np.zeros(len(idx), dtype=np.int8)
        for i in range(0, len(idx), CHUNK):
            end = min(i + CHUNK, len(idx))
            pred[i:end] = clf.predict(X_tile[i:end]).astype(np.int8)
        del X_tile

        tile_class = np.zeros(nr * w, dtype=np.int8)
        tile_class[idx] = pred
        class_2d[r0:r1, :] = tile_class.reshape(nr, w)

        lats = t.f + (r0 + np.arange(nr) + 0.5) * t.e
        areas = pixel_area_m2(lats)
        rate_m = np.array([RATE_MIDPOINTS_M_PER_YR.get(
            RASTER_VAL_TO_CLASS.get(int(c), 0), 0.0) for c in pred])
        row_idx = idx // w
        if prefactor_2d is not None:
            tile_pre = prefactor_2d[r0:r1, :].ravel()[idx]
            # fall back to global scalar where the spatial prefactor is NaN
            tile_pre = np.where(np.isfinite(tile_pre), tile_pre, PREFACTOR)
            pixel_loss = tile_pre * rate_m * areas[row_idx]
        else:
            pixel_loss = PREFACTOR * rate_m * areas[row_idx]

        tile_loss = np.zeros(nr * w, dtype=np.float64)
        tile_loss[idx] = pixel_loss
        loss_2d[r0:r1, :] = tile_loss.reshape(nr, w)

        if ti % 5 == 0:
            print(f"  tile {ti}/{n_tiles}: {len(idx):,} pixels")
        gc.collect()

    for src in handles.values():
        src.close()

    return class_2d, loss_2d


def write_raster(path, data, meta, dtype="float64", nodata=-9999.0):
    profile = dict(
        driver="GTiff", height=meta["ref_shape"][0],
        width=meta["ref_shape"][1], count=1, dtype=dtype,
        crs=meta["ref_crs"], transform=meta["ref_transform"],
        nodata=nodata, compress="deflate",
    )
    out = data.copy()
    mask = (out == 0)
    if dtype.startswith("float"):
        out[mask] = nodata
    with rasterio.open(path, "w", **profile) as dst:
        dst.write(out.astype(dtype), 1)
    print(f"  wrote {path} ({Path(path).stat().st_size / 1e6:.1f} MB)")


def aggregate_1deg(loss_2d, meta):
    t = meta["ref_transform"]
    h, w = meta["ref_shape"]
    res = abs(t.a)
    block = int(round(1.0 / res))

    nh = h // block
    nw = w // block
    cropped = loss_2d[:nh * block, :nw * block]
    agg = cropped.reshape(nh, block, nw, block).sum(axis=(1, 3))

    km3 = agg / 1e9
    lon_min = t.c
    lat_max = t.f
    agg_transform = rasterio.transform.from_origin(lon_min, lat_max, 1.0, 1.0)
    agg_meta = dict(ref_shape=(nh, nw), ref_transform=agg_transform,
                    ref_crs=meta["ref_crs"])
    return km3, agg_meta


def continent_breakdown(loss_2d, meta):
    t = meta["ref_transform"]
    h, w = meta["ref_shape"]
    lons = t.c + np.arange(w) * t.a + t.a / 2
    lats = t.f + np.arange(h) * t.e + t.e / 2

    results = {}
    for cname, (lon_min, lat_min, lon_max, lat_max) in CONTINENT_BOUNDS.items():
        col_mask = (lons >= lon_min) & (lons <= lon_max)
        row_mask = (lats >= lat_min) & (lats <= lat_max)
        region = loss_2d[np.ix_(row_mask, col_mask)]
        total_m3 = float(np.sum(region[region > 0]))
        total_km3 = total_m3 / 1e9
        n_pixels = int(np.sum(region > 0))
        results[cname] = {"km3_yr": round(total_km3, 4), "n_pixels": n_pixels}
    return results


def run():
    t0 = time.time()

    print("[GLOBAL] loading training data")
    X, y, meta = load_training_data()
    print(f"  training set: {len(y):,} pixels, "
          f"classes: {dict(zip(*np.unique(y, return_counts=True)))}")

    print("[GLOBAL] training 3-class RandomForestClassifier")
    clf = RandomForestClassifier(
        n_estimators=300, max_depth=14, min_samples_split=7,
        class_weight="balanced", n_jobs=-1, random_state=42,
    )
    clf.fit(X, y)
    del X, y
    gc.collect()

    print("[GLOBAL] computing spatial prefactor (clay + confining-layer)")
    prefactor_2d = compute_spatial_prefactor(
        PRED_DIR / CLAY_RASTER_NAME,
        PRED_DIR / CONFINING_RASTER_NAME,
        ref_shape=meta["ref_shape"],
    )
    valid = prefactor_2d[np.isfinite(prefactor_2d)]
    print(f"  prefactor: n={valid.size:,} min={valid.min():.4f} "
          f"median={np.median(valid):.4f} max={valid.max():.4f}")

    print("[GLOBAL] predicting classes + storage loss globally (tiled)")
    class_2d, loss_2d = predict_and_convert(clf, meta, prefactor_2d=prefactor_2d)
    del clf
    gc.collect()

    global_km3 = float(np.sum(loss_2d)) / 1e9
    n_predicted = int(np.sum(class_2d > 0))
    print(f"  predicted pixels: {n_predicted:,}")
    print(f"  global permanent aquifer storage-capacity loss: {global_km3:.4f} km^3/yr")

    print("[GLOBAL] writing native-resolution raster")
    out_native = UQ_DIR / "GLOBAL_storage_loss_q50.tif"
    write_raster(out_native, loss_2d, meta)

    print("[GLOBAL] aggregating to 1-degree and writing")
    km3_1deg, agg_meta = aggregate_1deg(loss_2d, meta)
    out_1deg = UQ_DIR / "GLOBAL_storage_loss_q50_1deg.tif"
    write_raster(out_1deg, km3_1deg, agg_meta)

    print("[GLOBAL] per-continent breakdown")
    breakdown = continent_breakdown(loss_2d, meta)
    for cname, stats in sorted(breakdown.items(), key=lambda x: -x[1]["km3_yr"]):
        print(f"  {cname}: {stats['km3_yr']:.4f} km^3/yr  ({stats['n_pixels']:,} pixels)")

    summary = {
        "formula": "V = f_inel * n * Δb * A (Formula C; Galloway 2011, Freeze & Cherry 1979)",
        "prefactor_mode": "spatial",
        "prefactor_fallback_scalar": PREFACTOR,
        "prefactor_stats": {
            "min": float(valid.min()),
            "median": float(np.median(valid)),
            "max": float(valid.max()),
        },
        "global_storage_loss_km3_yr": round(global_km3, 4),
        "n_predicted_pixels": n_predicted,
        "per_continent": breakdown,
        "runtime_sec": round(time.time() - t0, 1),
    }
    out_json = UQ_DIR / "GLOBAL_storage_loss_summary.json"
    out_json.write_text(json.dumps(summary, indent=2))
    print(f"\n[GLOBAL] done in {summary['runtime_sec']:.1f}s")
    print(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    run()
