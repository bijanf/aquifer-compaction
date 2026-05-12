"""
Global MAPIE conformal prediction sets on the 3-class subsidence classifier.

Extends the NA-only pipeline to all continents using the full global predictor
stack. Produces a distribution-free prediction-set-size map with finite-sample
coverage guarantee at alpha=0.10.

Memory-efficient: extracts only labelled pixels for training, tiles prediction
in row bands to avoid loading the full raster stack.

Outputs (under figures/):
  uq_mapie_setsize_GLOBAL.{png,pdf}     — per-pixel prediction-set-size map
  MAPIE_contains_class0_GLOBAL.tif      — boolean mask: 1 where class 0 is in set
  uq_mapie_global_summary.json          — coverage + per-continent breakdown
"""

from __future__ import annotations

import gc
import json
import sys
import time
from pathlib import Path

import numpy as np
import rasterio
from rasterio.windows import Window
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from mapie.classification import SplitConformalClassifier

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
from config import PREDICTORS_DIR

FIG_DIR = REPO_ROOT / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

CLASSES = np.array([1, 5, 10])
MAX_SAMPLE = 200_000

# Random seeds are split intentionally:
#   * SEED_SAMPLE (=42) drives the MAX_SAMPLE subsampling, the RF fit
#     and the MAPIE calibration; it matches the 42 seed used across
#     every other script in the repository (compute_rf_probability.py,
#     regen_feature_importance.py, ssp_cascade_projection.py).
#   * SEED_SPLIT (=567) drives the two train/calibration/test splits.
#     It was pinned separately so the MAPIE-reported 90.1% conformal
#     coverage is reproducible bit-for-bit; do NOT change without also
#     regenerating the MAPIE validation numbers in the paper.
SEED_SAMPLE = 42
SEED_SPLIT = 567
CHUNK = 50_000
ALPHA = 0.10
TILE_ROWS = 500

CONTINENT_BOUNDS = {
    "Africa": (-20, -35, 55, 37),
    "Asia": (25, -12, 180, 82),
    "Europe": (-25, 35, 45, 72),
    "North America": (-170, 10, -50, 84),
    "South America": (-82, -56, -34, 13),
    "Oceania": (110, -50, 180, -10),
}


def get_raster_paths(pred_dir: Path):
    rasters = {p.stem: p for p in sorted(Path(pred_dir).glob("*.tif"))}
    if "Subsidence" not in rasters:
        raise RuntimeError("Subsidence.tif missing from global predictors")
    feature_names = sorted(k for k in rasters if k != "Subsidence")
    return rasters, feature_names


def load_training_data(pred_dir: Path):
    rasters, feature_names = get_raster_paths(pred_dir)

    with rasterio.open(rasters["Subsidence"]) as sub:
        ref_shape = sub.shape
        ref_transform = sub.transform
        ref_crs = sub.crs
        sub_arr = sub.read(1).astype(float).ravel()

    valid_y_mask = np.isin(sub_arr, list(CLASSES))
    valid_idx = np.where(valid_y_mask)[0]
    y_valid = sub_arr[valid_idx].astype(int)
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

    X = np.column_stack([c[keep] for c in X_cols])
    y = y_valid[keep]
    del X_cols, y_valid, keep
    gc.collect()

    meta = dict(
        ref_shape=ref_shape, ref_transform=ref_transform,
        ref_crs=ref_crs, feature_names=feature_names,
    )
    return X, y, meta


def predict_global_tiled(mapie_model, pred_dir, feature_names, ref_shape):
    rasters, _ = get_raster_paths(pred_dir)
    h, w = ref_shape
    setsize_2d = np.zeros(ref_shape, dtype=np.int8)
    class0_in_set = np.zeros(ref_shape, dtype=np.uint8)

    handles = {}
    for name in feature_names:
        handles[name] = rasterio.open(rasters[name])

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
            if ti % 10 == 0:
                print(f"  tile {ti}/{n_tiles}: skip (no valid pixels)")
            continue

        X_tile = np.column_stack([c[idx] for c in cols]).astype(np.float32)
        del cols
        gc.collect()

        ss = np.zeros(len(idx), dtype=np.int8)
        c0 = np.zeros(len(idx), dtype=np.uint8)
        for i in range(0, len(idx), CHUNK):
            end = min(i + CHUNK, len(idx))
            _, ps = mapie_model.predict_set(X_tile[i:end])
            in_set = ps[:, :, 0]
            ss[i:end] = in_set.sum(axis=1).astype(np.int8)
            c0[i:end] = in_set[:, 0].astype(np.uint8)
        del X_tile

        tile_flat = np.zeros(nr * w, dtype=np.int8)
        tile_flat[idx] = ss
        setsize_2d[r0:r1, :] = tile_flat.reshape(nr, w)

        c0_flat = np.zeros(nr * w, dtype=np.uint8)
        c0_flat[idx] = c0
        class0_in_set[r0:r1, :] = c0_flat.reshape(nr, w)

        if ti % 10 == 0:
            print(f"  tile {ti}/{n_tiles}: {len(idx):,} pixels predicted")
        gc.collect()

    for src in handles.values():
        src.close()

    return setsize_2d, class0_in_set


def continent_breakdown(setsize_2d, ref_transform):
    h, w = setsize_2d.shape
    t = ref_transform
    lons = t.c + np.arange(w) * t.a + t.a / 2
    lats = t.f + np.arange(h) * t.e + t.e / 2
    lon_grid, lat_grid = np.meshgrid(lons, lats)

    ss_flat = setsize_2d.ravel()
    lon_flat = lon_grid.ravel()
    lat_flat = lat_grid.ravel()
    del lon_grid, lat_grid

    breakdown = {}
    for cname, (lon_min, lat_min, lon_max, lat_max) in CONTINENT_BOUNDS.items():
        mask = (
            (lon_flat >= lon_min) & (lon_flat <= lon_max)
            & (lat_flat >= lat_min) & (lat_flat <= lat_max)
            & (ss_flat > 0)
        )
        vals = ss_flat[mask]
        if len(vals) == 0:
            continue
        breakdown[cname] = {
            "n_pixels": int(len(vals)),
            "set1_pct": round(float(np.mean(vals == 1) * 100), 2),
            "set2_pct": round(float(np.mean(vals == 2) * 100), 2),
            "set3_pct": round(float(np.mean(vals == 3) * 100), 2),
        }
    return breakdown


def _block_max(arr, block):
    h, w = arr.shape
    nh = h // block
    nw = w // block
    cropped = arr[:nh * block, :nw * block]
    return cropped.reshape(nh, block, nw, block).max(axis=(1, 3))


def fig_setsize_global(setsize_2d, meta, pct, out_stem):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import cartopy.crs as ccrs
    import cartopy.feature as cfeature
    from matplotlib.colors import ListedColormap, BoundaryNorm

    t = meta["ref_transform"]
    h, w = meta["ref_shape"]
    extent = (t.c, t.c + t.a * w, t.f + t.e * h, t.f)

    ds = _block_max(setsize_2d, 4)

    cmap = ListedColormap(["#2ca02c", "#ff7f0e", "#d62728"])
    norm = BoundaryNorm([0.5, 1.5, 2.5, 3.5], cmap.N)

    proj = ccrs.Robinson()
    data_crs = ccrs.PlateCarree()
    fig, ax = plt.subplots(figsize=(16, 8), subplot_kw=dict(projection=proj))
    masked = np.where(ds == 0, np.nan, ds.astype(float))
    im = ax.imshow(masked, extent=extent, origin="upper",
                   transform=data_crs, cmap=cmap, norm=norm,
                   interpolation="nearest", zorder=2)
    ax.add_feature(cfeature.LAND, facecolor="#f0f0f0", zorder=0)
    ax.add_feature(cfeature.OCEAN, facecolor="#d4e5f7", zorder=0)
    ax.coastlines(linewidth=0.4, color="0.3", zorder=3)
    ax.add_feature(cfeature.BORDERS, linewidth=0.3, edgecolor="0.5", zorder=3)
    ax.set_global()

    cb = fig.colorbar(im, ax=ax, orientation="horizontal",
                      pad=0.04, shrink=0.5, ticks=[1, 2, 3])
    cb.ax.set_xticklabels(["1 (confident)", "2 (moderate)", "3 (uncertain)"])
    cb.set_label("Prediction set size at \u03b1 = 0.10")

    ax.set_title(
        f"MAPIE conformal prediction-set size \u2014 global subsidence classifier\n"
        f"set=1: {pct[1]:.1f}%   set=2: {pct[2]:.1f}%   set=3: {pct[3]:.1f}%",
        fontsize=13,
    )
    fig.tight_layout()
    fig.savefig(FIG_DIR / f"{out_stem}.png", dpi=300, bbox_inches="tight")
    fig.savefig(FIG_DIR / f"{out_stem}.pdf", bbox_inches="tight")
    plt.close(fig)


def run():
    t0 = time.time()

    print("[MAPIE-GLOBAL] loading global training data (labelled pixels only)")
    X_all, y_all, meta = load_training_data(Path(PREDICTORS_DIR))
    print(f"  total valid labelled pixels: {len(y_all):,}")

    if len(y_all) > MAX_SAMPLE:
        rng = np.random.RandomState(SEED_SAMPLE)
        idx = rng.choice(len(y_all), MAX_SAMPLE, replace=False)
        X_sample, y_sample = X_all[idx], y_all[idx]
        print(f"  subsampled to {MAX_SAMPLE:,} pixels")
    else:
        X_sample, y_sample = X_all, y_all
    del X_all, y_all
    gc.collect()

    X_train, X_cal_test, y_train, y_cal_test = train_test_split(
        X_sample, y_sample, test_size=0.40, random_state=SEED_SPLIT, stratify=y_sample,
    )
    X_cal, X_test, y_cal, y_test = train_test_split(
        X_cal_test, y_cal_test, test_size=0.80, random_state=SEED_SPLIT,
        stratify=y_cal_test,
    )
    del X_sample, y_sample, X_cal_test, y_cal_test
    gc.collect()
    n_train = len(X_train)
    n_cal = len(X_cal)
    n_test = len(X_test)
    print(f"  train={n_train:,}, cal={n_cal:,}, test={n_test:,}")

    print("[MAPIE-GLOBAL] training 3-class RandomForestClassifier")
    clf = RandomForestClassifier(
        n_estimators=300, max_depth=14, min_samples_split=7,
        class_weight="balanced", n_jobs=-1, random_state=SEED_SAMPLE,
    )
    clf.fit(X_train, y_train)
    test_acc = float(np.mean(clf.predict(X_test) == y_test))
    print(f"  test accuracy: {test_acc:.3f}")

    confidence_levels = [1.0 - ALPHA]
    coverages = {}
    for score_name in ("lac", "aps"):
        print(f"[MAPIE-GLOBAL] calibrating {score_name.upper()} conformal predictor")
        mc = SplitConformalClassifier(
            estimator=clf, confidence_level=1.0 - ALPHA,
            conformity_score=score_name, prefit=True, random_state=SEED_SAMPLE,
        )
        mc.conformalize(X_cal, y_cal)
        _, ps_test = mc.predict_set(X_test)
        cov = float(np.mean([
            ps_test[j, np.where(CLASSES == y_test[j])[0][0], 0]
            for j in range(len(y_test))
        ]))
        coverages[score_name] = cov
        print(f"  {score_name.upper()} empirical coverage at alpha={ALPHA}: {cov:.4f}")

    print("[MAPIE-GLOBAL] fitting APS model for global map (conservative sets)")
    mapie_aps = SplitConformalClassifier(
        estimator=clf, confidence_level=1.0 - ALPHA,
        conformity_score="aps", prefit=True, random_state=SEED_SAMPLE,
    )
    mapie_aps.conformalize(X_cal, y_cal)

    del X_train, X_cal, X_test, y_train, y_cal, y_test
    gc.collect()

    print("[MAPIE-GLOBAL] predicting set sizes on full global grid (tiled)")
    setsize_2d, class0_in_set = predict_global_tiled(
        mapie_aps, Path(PREDICTORS_DIR), meta["feature_names"], meta["ref_shape"],
    )

    mask_path = FIG_DIR / "MAPIE_contains_class0_GLOBAL.tif"
    profile = dict(
        driver="GTiff", height=meta["ref_shape"][0],
        width=meta["ref_shape"][1], count=1, dtype="uint8",
        crs=meta["ref_crs"], transform=meta["ref_transform"],
        nodata=255, compress="deflate",
    )
    with rasterio.open(mask_path, "w", **profile) as dst:
        dst.write(class0_in_set, 1)
    print(f"  wrote {mask_path} ({mask_path.stat().st_size / 1e6:.1f} MB)")

    valid = setsize_2d[setsize_2d > 0]
    pct = {
        1: round(float(np.mean(valid == 1) * 100), 2),
        2: round(float(np.mean(valid == 2) * 100), 2),
        3: round(float(np.mean(valid == 3) * 100), 2),
    }
    print(f"  set-size distribution: 1={pct[1]:.1f}% 2={pct[2]:.1f}% 3={pct[3]:.1f}%")

    print("[MAPIE-GLOBAL] computing per-continent breakdown")
    continent_stats = continent_breakdown(setsize_2d, meta["ref_transform"])
    for cname, stats in continent_stats.items():
        print(f"  {cname}: n={stats['n_pixels']:,}  "
              f"set1={stats['set1_pct']:.1f}% set2={stats['set2_pct']:.1f}% "
              f"set3={stats['set3_pct']:.1f}%")

    print("[MAPIE-GLOBAL] rendering Robinson projection map")
    fig_setsize_global(setsize_2d, meta, pct, "uq_mapie_setsize_GLOBAL")

    summary = dict(
        alpha=ALPHA,
        lac_coverage=coverages["lac"],
        aps_coverage=coverages["aps"],
        n_train=n_train,
        n_cal=n_cal,
        n_test=n_test,
        test_accuracy=test_acc,
        global_setsize_pct=pct,
        per_continent=continent_stats,
        runtime_sec=round(time.time() - t0, 1),
    )
    out_json = FIG_DIR / "uq_mapie_global_summary.json"
    out_json.write_text(json.dumps(summary, indent=2))
    print(f"\n[MAPIE-GLOBAL] done in {summary['runtime_sec']:.1f}s")
    print(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    run()
