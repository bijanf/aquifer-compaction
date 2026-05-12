"""Train an XGBoost emulator of the consolidation model on the dataset
built by `build_emulator_dataset.py`.

Two heads are trained:

  1. Regression on log1p(delta_inel_2100) — predicts cumulative inelastic
     compaction at 2100 (m).
  2. Binary classification on `breach_by_2100` (delta_inel_2100 > 1e-3 m)
     — fast scenario sweeps for breach status.

Validation:

  * 5-fold spatial CV: cells grouped by 10 deg latitude band so that
    nearby cells do not leak between train/test.
  * One-GCM-out CV: train on 4 of the 5 GCMs and test on the held-out
    GCM, repeated for every GCM.

Outputs (model_output/emulator/):
  - xgb_v1_regression.json
  - xgb_v1_classification.json
  - feature_columns.json
  - cv_metrics.json
  - emulator_predictions.parquet  (prediction at every (cell, GCM, SSP)
                                   for the validation figure)
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import (mean_squared_error, mean_absolute_error,
                             r2_score, roc_auc_score)

REPO = Path(__file__).resolve().parents[1]
EMU_DIR = REPO / "model_output" / "emulator"
DATASET = EMU_DIR / "training_dataset.parquet"

NUM_FEATS = ["lat", "lon", "sin_lat", "cos_lon", "sin_lon",
             "b", "Sskv", "Sske", "tau_b", "alpha",
             "h_eff_2014", "h_pc_2014", "d_inel_2014", "d_elas_2014"]
CAT_FEATS = ["gcm", "ssp"]
TARGET_REG = "log_delta_inel_2100"
TARGET_CLF = "breach_by_2100"


def _prepare(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series, pd.Series, list[str]]:
    df = df.copy()
    df[TARGET_REG] = np.log1p(df["delta_inel_2100"].clip(lower=0))
    df[TARGET_CLF] = (df["delta_inel_2100"] > 1e-3).astype(int)
    df_oh = pd.get_dummies(df[CAT_FEATS], drop_first=False)
    cols = NUM_FEATS + list(df_oh.columns)
    X = pd.concat([df[NUM_FEATS], df_oh], axis=1)[cols]
    return X, df[TARGET_REG], df[TARGET_CLF], cols


def _xgb_reg() -> xgb.XGBRegressor:
    return xgb.XGBRegressor(
        n_estimators=400, max_depth=7, learning_rate=0.05,
        subsample=0.85, colsample_bytree=0.85,
        objective="reg:squarederror", tree_method="hist",
        n_jobs=-1, verbosity=0,
    )


def _xgb_clf() -> xgb.XGBClassifier:
    return xgb.XGBClassifier(
        n_estimators=400, max_depth=7, learning_rate=0.05,
        subsample=0.85, colsample_bytree=0.85,
        objective="binary:logistic", tree_method="hist",
        eval_metric="auc", n_jobs=-1, verbosity=0,
    )


def _spatial_folds(df: pd.DataFrame, k: int = 5) -> list[np.ndarray]:
    band = (df["lat"] // 10).astype(int)
    uniq = sorted(band.unique())
    folds: list[list] = [[] for _ in range(k)]
    for i, b in enumerate(uniq):
        folds[i % k].extend(df.index[band == b].tolist())
    return [np.asarray(f) for f in folds]


def main() -> None:
    df = pd.read_parquet(DATASET).reset_index(drop=True)
    X, y_reg, y_clf, cols = _prepare(df)
    print(f"loaded {len(df):,} rows; {len(cols)} features")

    metrics: dict = {"spatial_cv": {}, "gcm_holdout": {}}

    # 5-fold spatial CV (regression).
    folds = _spatial_folds(df)
    fold_metrics = []
    print("spatial 5-fold CV (regression):")
    for i, test_idx in enumerate(folds):
        train_idx = np.setdiff1d(df.index.values, test_idx)
        m = _xgb_reg()
        m.fit(X.iloc[train_idx], y_reg.iloc[train_idx], verbose=False)
        pred = m.predict(X.iloc[test_idx])
        r2 = r2_score(y_reg.iloc[test_idx], pred)
        mae = mean_absolute_error(np.expm1(y_reg.iloc[test_idx]),
                                  np.expm1(pred))
        rmse = float(np.sqrt(mean_squared_error(
            np.expm1(y_reg.iloc[test_idx]), np.expm1(pred))))
        print(f"  fold {i}: R2={r2:.3f}  MAE={mae:.3f} m  RMSE={rmse:.3f} m  "
              f"n={len(test_idx):,}")
        fold_metrics.append({"fold": i, "R2": r2, "MAE_m": mae,
                             "RMSE_m": rmse, "n": int(len(test_idx))})
    metrics["spatial_cv"]["regression"] = fold_metrics
    metrics["spatial_cv"]["mean_R2"] = float(
        np.mean([m["R2"] for m in fold_metrics]))

    # One-GCM-out CV (regression).
    gcm_metrics = []
    print("one-GCM-out CV (regression):")
    for gcm in df["gcm"].unique():
        test_idx = df.index[df["gcm"] == gcm].values
        train_idx = np.setdiff1d(df.index.values, test_idx)
        m = _xgb_reg()
        m.fit(X.iloc[train_idx], y_reg.iloc[train_idx], verbose=False)
        pred = m.predict(X.iloc[test_idx])
        r2 = r2_score(y_reg.iloc[test_idx], pred)
        gcm_metrics.append({"held_out_gcm": gcm, "R2": float(r2),
                            "n": int(len(test_idx))})
        print(f"  hold out {gcm}: R2={r2:.3f}  n={len(test_idx):,}")
    metrics["gcm_holdout"]["regression"] = gcm_metrics
    metrics["gcm_holdout"]["mean_R2"] = float(
        np.mean([m["R2"] for m in gcm_metrics]))

    # Final regression model on all data.
    print("training final regression model on all data...")
    t0 = time.time()
    m_reg = _xgb_reg()
    m_reg.fit(X, y_reg, verbose=False)
    print(f"  fit in {time.time()-t0:.1f} s")
    m_reg.save_model(str(EMU_DIR / "xgb_v1_regression.json"))

    # Final classification model.
    print("training classification model...")
    t0 = time.time()
    m_clf = _xgb_clf()
    m_clf.fit(X, y_clf, verbose=False)
    print(f"  fit in {time.time()-t0:.1f} s")
    m_clf.save_model(str(EMU_DIR / "xgb_v1_classification.json"))

    # Sanity: AUC under spatial-fold CV.
    folds = _spatial_folds(df)
    aucs = []
    print("spatial 5-fold CV (classification):")
    for i, test_idx in enumerate(folds):
        train_idx = np.setdiff1d(df.index.values, test_idx)
        c = _xgb_clf()
        c.fit(X.iloc[train_idx], y_clf.iloc[train_idx], verbose=False)
        prob = c.predict_proba(X.iloc[test_idx])[:, 1]
        if len(np.unique(y_clf.iloc[test_idx])) < 2:
            print(f"  fold {i}: skipped (single-class)")
            continue
        auc = roc_auc_score(y_clf.iloc[test_idx], prob)
        aucs.append({"fold": i, "AUC": float(auc),
                     "n": int(len(test_idx))})
        print(f"  fold {i}: AUC={auc:.3f}  n={len(test_idx):,}")
    metrics["spatial_cv"]["classification"] = aucs
    metrics["spatial_cv"]["mean_AUC"] = (
        float(np.mean([a["AUC"] for a in aucs])) if aucs else None)

    # In-sample predictions for validation figure.
    print("generating in-sample predictions for validation figure...")
    pred_log = m_reg.predict(X)
    df_out = df[["gcm", "ssp", "lat", "lon", "delta_inel_2100"]].copy()
    df_out["delta_inel_2100_pred"] = np.expm1(pred_log)
    df_out.to_parquet(EMU_DIR / "emulator_predictions.parquet", index=False)

    # Inference timing.
    t0 = time.time()
    _ = m_reg.predict(X)
    elapsed = time.time() - t0
    rate = len(df) / elapsed
    print(f"vectorised inference: {len(df):,} rows in {elapsed:.2f} s "
          f"({rate:.0f} rows/s)")
    metrics["inference_rate_rows_per_s"] = float(rate)

    with open(EMU_DIR / "feature_columns.json", "w") as f:
        json.dump(cols, f, indent=2)
    with open(EMU_DIR / "cv_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"\nspatial-CV mean R2 = {metrics['spatial_cv']['mean_R2']:.3f}")
    print(f"GCM-holdout mean R2 = {metrics['gcm_holdout']['mean_R2']:.3f}")


if __name__ == "__main__":
    main()
