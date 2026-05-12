"""Materialise the RF voting-fraction probability raster for Fig 1 panel (c).

Produces a global 2 km raster of

    P(subsidence >= 1 cm/yr)(x, y)
        = fraction of the 300 decision trees in the trained random-forest
          ensemble that vote for the "1-5 cm/yr" or ">5 cm/yr" class.

This is a **direct model output** of the 300-tree random-forest classifier
described in the Methods (Global_water_loss.tex line ~207), not an input
and not a post-processed quantity.  It expresses the classifier's internal
voting agreement and is conceptually distinct from the UQ-ensemble quantile
certainty shown in Fig 1 panel (b).

Method
------
1. Train a `RandomForestClassifier` with the exact hyperparameters the
   manuscript reports (300 trees, max_depth=14, min_samples_split=7,
   class_weight="balanced", random_state=42) on the 44,114-pixel global
   target-valid training sample.
2. Walk the full 7500 x 18000 predictor grid in row-strip windows so
   `clf.predict_proba` never sees more than ~9M pixels at a time.
3. For every 2 km pixel where all 21 predictors are valid, take the sum
   of the `predict_proba` columns for classes `5` (1-5 cm/yr) and `10`
   (>5 cm/yr).  Pixels with any missing predictor are left as -9999.

Output
------
  model_output/UQ/RF_probability_greater_1cm.tif
  (float32, 7500 x 18000, nodata=-9999.0, LZW compressed, non-tiled)

Run
---
  python scripts/compute_rf_probability.py
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from sklearn.ensemble import RandomForestClassifier

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
from config import PREDICTORS_DIR

OUT_DIR = REPO / "model_output" / "UQ"
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT_TIF = OUT_DIR / "RF_probability_greater_1cm.tif"

CLASSES = np.array([1, 5, 10])
SUBSIDING_CLASSES = (5, 10)  # "1-5 cm/yr" and ">5 cm/yr"

RF_KWARGS = dict(
    n_estimators=300, max_depth=14, min_samples_split=7,
    class_weight="balanced", n_jobs=-1, random_state=42,
)

ROW_STRIP = 500  # rows per inference chunk -> ~9M pixels at a time


def load_training_table(pred_dir: Path):
    """Load the global training stack: target + 21 predictors on the 2 km grid."""
    sub_path = pred_dir / "Subsidence.tif"
    with rasterio.open(sub_path) as src:
        sub_arr = src.read(1)
    valid_mask = np.isin(sub_arr, list(CLASSES))
    rows, cols = np.where(valid_mask)
    y = sub_arr[rows, cols].astype(np.int32)
    print(f"  target-valid pixels: {len(y):,}")

    feature_values = {}
    for p in sorted(pred_dir.glob("*.tif")):
        if p.stem == "Subsidence":
            continue
        with rasterio.open(p) as src:
            arr = src.read(1)
            nd = src.nodata
        vals = arr[rows, cols].astype(np.float32)
        if nd is not None:
            vals = np.where(vals == nd, np.nan, vals)
        feature_values[p.stem] = vals
        del arr

    X = pd.DataFrame(feature_values)
    keep = ~X.isna().any(axis=1).values
    X = X.loc[keep].reset_index(drop=True)
    y = y[keep]
    print(f"  fully-observed training pixels: {len(y):,} across {X.shape[1]} predictors")
    return X, y


def train_rf(X: pd.DataFrame, y: np.ndarray) -> RandomForestClassifier:
    clf = RandomForestClassifier(**RF_KWARGS)
    t0 = time.time()
    clf.fit(X, y)
    print(f"  RF trained in {time.time()-t0:.0f}s  (in-sample acc = "
          f"{clf.score(X, y):.3f})")
    return clf


def infer_probability_raster(clf: RandomForestClassifier, feature_names: list[str],
                              pred_dir: Path, out_tif: Path) -> None:
    """Walk row-strips and emit the P(>=1 cm/yr) raster."""
    # Open all predictors once and stream row strips in parallel
    handles = {}
    for name in feature_names:
        p = pred_dir / f"{name}.tif"
        handles[name] = rasterio.open(p)
    ref = handles[feature_names[0]]
    H, W = ref.height, ref.width
    transform = ref.transform
    crs = ref.crs

    # Determine which predict_proba columns correspond to classes 5 and 10
    target_cols = [int(np.where(clf.classes_ == c)[0][0]) for c in SUBSIDING_CLASSES]

    profile = dict(
        driver="GTiff", height=H, width=W, count=1, dtype="float32",
        nodata=-9999.0, transform=transform, crs=crs,
        compress="lzw", tiled=False,
    )

    with rasterio.open(out_tif, "w", **profile) as dst:
        t0 = time.time()
        for row0 in range(0, H, ROW_STRIP):
            row1 = min(row0 + ROW_STRIP, H)
            window = rasterio.windows.Window(0, row0, W, row1 - row0)

            cols = []
            valid = np.ones((row1 - row0) * W, dtype=bool)
            for name in feature_names:
                src = handles[name]
                arr = src.read(1, window=window).astype(np.float32).ravel()
                nd = src.nodata
                if nd is not None:
                    arr_nan = np.where(arr == nd, np.nan, arr)
                else:
                    arr_nan = arr
                valid &= ~np.isnan(arr_nan)
                cols.append(arr_nan)

            idx = np.where(valid)[0]
            tile_prob = np.full((row1 - row0) * W, -9999.0, dtype=np.float32)

            if len(idx) > 0:
                X_tile = np.column_stack([c[idx] for c in cols]).astype(np.float32)
                proba = clf.predict_proba(X_tile)
                p_sub = proba[:, target_cols].sum(axis=1)
                tile_prob[idx] = p_sub.astype(np.float32)

            dst.write(
                tile_prob.reshape(row1 - row0, W), 1,
                window=window,
            )
            elapsed = time.time() - t0
            done = row1 / H
            eta = elapsed / max(done, 1e-6) - elapsed
            print(f"  rows 0..{row1:5d}/{H}  ({done*100:5.1f}%)  "
                  f"valid {len(idx):>9,}  elapsed {elapsed:6.0f}s  eta {eta:5.0f}s")

    for h in handles.values():
        h.close()


def report_sanity(out_tif: Path) -> None:
    with rasterio.open(out_tif) as src:
        arr = src.read(1)
        nd = src.nodata
    valid = arr[arr != nd]
    print()
    print(f"[sanity] valid pixels:          {valid.size:,}")
    print(f"[sanity] mean P(>=1 cm/yr):     {valid.mean():.4f}")
    print(f"[sanity] p50  P(>=1 cm/yr):     {np.percentile(valid, 50):.4f}")
    print(f"[sanity] p95  P(>=1 cm/yr):     {np.percentile(valid, 95):.4f}")
    print(f"[sanity] p99  P(>=1 cm/yr):     {np.percentile(valid, 99):.4f}")
    print(f"[sanity] max  P(>=1 cm/yr):     {valid.max():.4f}")
    print(f"[sanity] pixels with P > 0.25:  {int((valid > 0.25).sum()):,}")
    print(f"[sanity] pixels with P > 0.50:  {int((valid > 0.50).sum()):,}")
    print(f"[sanity] pixels with P > 0.75:  {int((valid > 0.75).sum()):,}")


def main():
    pred_dir = Path(PREDICTORS_DIR)
    print(f"[rfp] loading training stack from {pred_dir}")
    X, y = load_training_table(pred_dir)
    print("[rfp] training 300-tree RF")
    clf = train_rf(X, y)
    feat_names = list(X.columns)
    print(f"[rfp] inference on full {7500}x{18000} grid (row-strip={ROW_STRIP})")
    infer_probability_raster(clf, feat_names, pred_dir, OUT_TIF)
    print(f"[rfp] wrote {OUT_TIF.relative_to(REPO)}")
    report_sanity(OUT_TIF)


if __name__ == "__main__":
    main()
