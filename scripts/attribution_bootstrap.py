"""
Climate-vs-anthropogenic attribution bootstrap for permanent aquifer
storage-capacity loss.

N4 showed that the 5-SSP ladder is near-flat (SSP5-8.5 ~ 2.12, SSP1-2.6 ~ 2.19
km^3/yr), suggesting climate change is a second-order driver of the predicted
storage-capacity loss relative to persistent anthropogenic pumping. This
script tests that explicitly by retraining three RandomForestClassifier
models -- on all predictors, climate-only, and human-only -- under B bootstrap
resamples of the labelled training pixels, and computing the variance of the
predicted global storage-loss (Formula C) for each subset.

Geological predictors are held in the "all" model but dropped from the
climate-only and human-only models (following the task spec -- the two
subsets to be contrasted are climate and anthropogenic).

Output:  figures/attribution_variance.json
"""
from __future__ import annotations

import gc
import json
import sys
import time
from pathlib import Path

import numpy as np
import rasterio
from sklearn.ensemble import RandomForestClassifier

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
from config import PREDICTORS_DIR
from src.storage_loss_constants import PREFACTOR, RATE_MIDPOINTS_M_PER_YR

FIG_DIR = REPO_ROOT / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

CLASSES = np.array([1, 5, 10])
RASTER_VAL_TO_CLASS = {1: 0, 5: 1, 10: 2}
CLASS_TO_RATE = np.array([
    RATE_MIDPOINTS_M_PER_YR[RASTER_VAL_TO_CLASS[v]] for v in CLASSES
])

DEG_TO_M_LAT = 110_540.0
DEG_TO_M_LON_EQ = 111_320.0

MAX_TRAIN_SAMPLE = 120_000
PREDICT_STRIDE = 6
N_BOOTSTRAPS = 50
RF_N_ESTIMATORS = 200
RF_MAX_DEPTH = 14
SEED0 = 20260416

PREDICTOR_GROUPS = {
    "climate": {
        "Aridity_Index",
        "EVI",
        "NDWI",
        "pet_trend_2013_2019",
        "ppt_trend_2013_2019",
        "tmax_trend_2013_2019",
        "tmin_trend_2013_2019",
        "TRCLM_ET",
        "TRCLM_precp",
        "TRCLM_RET",
        "TRCLM_soil",
        "TRCLM_Tmax",
    },
    "human": {
        "Irrigated_Area_Density_meier",
        "nag_mean_annual_2000_2009_2km",
        "Population_Density",
    },
    "geologic": {
        "Clay_200cm",
        "Clay_Thickness",
        "Confining_layers",
        "Global_Sediment_Thickness",
        "Normalized_clay_indicator",
        "River_distance",
    },
}


def get_raster_paths():
    rasters = {p.stem: p for p in sorted(Path(PREDICTORS_DIR).glob("*.tif"))}
    if "Subsidence" not in rasters:
        raise RuntimeError("Subsidence.tif missing")
    feature_names = sorted(k for k in rasters if k != "Subsidence")
    return rasters, feature_names


def group_indices(feature_names):
    out = {}
    assigned = set()
    for group, names in PREDICTOR_GROUPS.items():
        idx = [i for i, fn in enumerate(feature_names) if fn in names]
        assigned.update(feature_names[i] for i in idx)
        out[group] = np.array(idx, dtype=int)
    unassigned = set(feature_names) - assigned
    if unassigned:
        print(f"  WARNING: unassigned predictors: {sorted(unassigned)}")
    return out


def load_training_matrix():
    rasters, feature_names = get_raster_paths()

    with rasterio.open(rasters["Subsidence"]) as sub:
        ref_shape = sub.shape
        ref_transform = sub.transform
        sub_arr = sub.read(1).astype(float).ravel()

    valid_y_mask = np.isin(sub_arr, list(CLASSES))
    valid_idx = np.where(valid_y_mask)[0]
    y_valid = sub_arr[valid_idx].astype(int)
    del sub_arr
    print(f"  labelled pixels: {len(valid_idx):,}")

    cols = []
    keep = np.ones(len(valid_idx), dtype=bool)
    for name in feature_names:
        with rasterio.open(rasters[name]) as src:
            arr = src.read(1, out_shape=ref_shape).astype(np.float32).ravel()
            if src.nodata is not None:
                arr[arr == np.float32(src.nodata)] = np.nan
        vals = arr[valid_idx]
        del arr
        keep &= ~np.isnan(vals)
        cols.append(vals)
        gc.collect()

    X = np.column_stack([c[keep] for c in cols]).astype(np.float32)
    y = y_valid[keep]
    del cols, y_valid, keep
    gc.collect()
    print(f"  training matrix: {X.shape}, class counts: "
          f"{dict(zip(*np.unique(y, return_counts=True)))}")
    meta = dict(ref_shape=ref_shape, ref_transform=ref_transform,
                feature_names=feature_names)
    return X, y, meta


def load_predict_matrix(meta, stride=PREDICT_STRIDE):
    rasters, feature_names = get_raster_paths()
    h, w = meta["ref_shape"]
    t = meta["ref_transform"]

    row_idx = np.arange(0, h, stride)
    col_idx = np.arange(0, w, stride)
    nrs = len(row_idx)
    ncs = len(col_idx)
    print(f"  predict grid: {nrs} rows x {ncs} cols = {nrs*ncs:,} pixels "
          f"(stride={stride})")

    valid = np.ones(nrs * ncs, dtype=bool)
    cols = []
    for name in feature_names:
        with rasterio.open(rasters[name]) as src:
            arr = src.read(1).astype(np.float32)
            if src.nodata is not None:
                arr[arr == np.float32(src.nodata)] = np.nan
        sub = arr[np.ix_(row_idx, col_idx)].ravel()
        del arr
        valid &= ~np.isnan(sub)
        cols.append(sub)
        gc.collect()

    idx = np.where(valid)[0]
    X_pred = np.column_stack([c[idx] for c in cols]).astype(np.float32)
    del cols
    gc.collect()

    row_of_pix = idx // ncs
    lat_centers = t.f + (row_idx[row_of_pix] + 0.5) * t.e
    res_deg = abs(t.a)
    lat_rad = np.radians(lat_centers)
    dx = res_deg * DEG_TO_M_LON_EQ * np.cos(lat_rad)
    dy = res_deg * DEG_TO_M_LAT
    pixel_area_m2 = (dx * dy).astype(np.float32)
    area_weight = pixel_area_m2 * (stride ** 2)

    print(f"  valid predict pixels: {X_pred.shape[0]:,}  "
          f"total weighted area: {area_weight.sum() / 1e12:.2f} x 10^12 m^2")
    return X_pred, area_weight


def predict_storage_loss(clf, X, area_weight):
    pred = clf.predict(X)
    class_map = {int(v): CLASS_TO_RATE[i] for i, v in enumerate(CLASSES)}
    rate_m = np.array([class_map[int(p)] for p in pred], dtype=np.float32)
    loss_m3 = PREFACTOR * rate_m * area_weight
    return float(loss_m3.sum()) / 1e9


def run_bootstraps(X_train, y_train, X_pred, area_weight, feature_names):
    groups = group_indices(feature_names)
    all_cols = np.arange(X_train.shape[1])
    climate_cols = groups["climate"]
    human_cols = groups["human"]

    subsets = {
        "full": all_cols,
        "climate_only": climate_cols,
        "human_only": human_cols,
    }

    rng0 = np.random.default_rng(SEED0)
    n = len(y_train)
    if n > MAX_TRAIN_SAMPLE:
        pool_idx = rng0.choice(n, MAX_TRAIN_SAMPLE, replace=False)
    else:
        pool_idx = np.arange(n)
    X_pool = X_train[pool_idx]
    y_pool = y_train[pool_idx]
    n_pool = len(y_pool)
    print(f"  bootstrap pool: {n_pool:,} pixels")

    results = {k: [] for k in subsets}
    t_start = time.time()

    for b in range(N_BOOTSTRAPS):
        rng = np.random.default_rng(SEED0 + b + 1)
        boot_idx = rng.integers(0, n_pool, n_pool)
        X_b = X_pool[boot_idx]
        y_b = y_pool[boot_idx]

        for sname, cols in subsets.items():
            clf = RandomForestClassifier(
                n_estimators=RF_N_ESTIMATORS,
                max_depth=RF_MAX_DEPTH,
                min_samples_split=7,
                class_weight="balanced",
                n_jobs=-1,
                random_state=SEED0 + b + 1,
            )
            clf.fit(X_b[:, cols], y_b)
            km3 = predict_storage_loss(clf, X_pred[:, cols], area_weight)
            results[sname].append(km3)
            del clf
            gc.collect()

        elapsed = time.time() - t_start
        remaining = (elapsed / (b + 1)) * (N_BOOTSTRAPS - b - 1)
        print(f"  boot {b+1}/{N_BOOTSTRAPS}: "
              f"full={results['full'][-1]:.3f}  "
              f"clim={results['climate_only'][-1]:.3f}  "
              f"hum={results['human_only'][-1]:.3f}  "
              f"km3/yr   (elapsed {elapsed/60:.1f}m, eta {remaining/60:.1f}m)")

    return results


def variance_decomposition(results):
    arr = {k: np.asarray(v, dtype=np.float64) for k, v in results.items()}
    var = {k: float(v.var(ddof=1)) for k, v in arr.items()}
    mean = {k: float(v.mean()) for k, v in arr.items()}

    # Decomposition via variance: climate-only and human-only variance are the
    # signal each subset can express under training-sample bootstrap.
    # interaction + unexplained = var_full - var_climate - var_human (capped at
    # 0 if negative; if negative we report as "interaction_negative").
    var_full = var["full"]
    var_clim = var["climate_only"]
    var_hum = var["human_only"]
    interaction = var_full - var_clim - var_hum

    if var_full > 0:
        share_clim = var_clim / var_full
        share_hum = var_hum / var_full
        share_inter = interaction / var_full
    else:
        share_clim = share_hum = share_inter = 0.0

    # Mean-based "explanatory ratio": how close each subset's mean predicted
    # storage loss is to the full-model mean. Complements the variance view.
    ratio_clim_mean = mean["climate_only"] / mean["full"] if mean["full"] else 0.0
    ratio_hum_mean = mean["human_only"] / mean["full"] if mean["full"] else 0.0

    return dict(
        mean=mean,
        variance=var,
        variance_share={
            "climate_only": share_clim,
            "human_only": share_hum,
            "interaction_or_unexplained": share_inter,
        },
        mean_ratio={
            "climate_only_over_full": ratio_clim_mean,
            "human_only_over_full": ratio_hum_mean,
        },
        absolute_deviation_km3_yr={
            k: float(np.std(v, ddof=1)) for k, v in arr.items()
        },
    )


def run():
    t0 = time.time()
    print("[ATTRIB] loading global training matrix")
    X_train, y_train, meta = load_training_matrix()

    print("[ATTRIB] loading sub-sampled global predict matrix")
    X_pred, area_weight = load_predict_matrix(meta)

    print(f"[ATTRIB] running {N_BOOTSTRAPS} bootstraps x 3 subsets")
    results = run_bootstraps(X_train, y_train, X_pred, area_weight,
                             meta["feature_names"])

    decomp = variance_decomposition(results)

    # Sanity-check total pool the climate vs human counts so the reader knows
    # we are not comparing a 3-variable model with a 12-variable one on
    # equal footing (we're not -- that's the point).
    n_climate = len(PREDICTOR_GROUPS["climate"] & set(meta["feature_names"]))
    n_human = len(PREDICTOR_GROUPS["human"] & set(meta["feature_names"]))
    n_geo = len(PREDICTOR_GROUPS["geologic"] & set(meta["feature_names"]))

    summary = dict(
        n_bootstraps=N_BOOTSTRAPS,
        predict_stride=PREDICT_STRIDE,
        max_train_sample=MAX_TRAIN_SAMPLE,
        rf_config=dict(n_estimators=RF_N_ESTIMATORS, max_depth=RF_MAX_DEPTH),
        n_predictors=dict(climate=n_climate, human=n_human, geologic=n_geo,
                          total_used_in_full=X_train.shape[1]),
        raw_estimates_km3_yr=results,
        **decomp,
        runtime_sec=round(time.time() - t0, 1),
    )
    out_json = FIG_DIR / "attribution_variance.json"
    out_json.write_text(json.dumps(summary, indent=2))
    print(f"\n[ATTRIB] done in {summary['runtime_sec']:.1f}s  -> {out_json}")
    print(json.dumps({k: summary[k] for k in
                      ("mean", "variance", "variance_share",
                       "mean_ratio", "absolute_deviation_km3_yr",
                       "n_predictors")}, indent=2))
    return summary


if __name__ == "__main__":
    run()
