"""Regenerate figures/feature_importance.pdf with all 22 predictors, single
colour (no new-vs-original distinction), per proposal_2.md item 1 + item 6.

Trains a fresh 300-tree / depth-14 random forest on the global 22-predictor
stack (matching manuscript Methods hyperparameters), extracts per-feature
mean-decrease-in-Gini, and writes figures/feature_importance.pdf.

Run
---
  python scripts/regen_feature_importance.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rasterio
from sklearn.ensemble import RandomForestClassifier

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
from config import PREDICTORS_DIR

FIG_DIR = REPO / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

CLASSES = np.array([1, 5, 10])

DISPLAY = {
    "Aridity_Index": "Aridity index",
    "Clay_200cm": "Clay content (200 cm)",
    "Clay_Thickness": "Clay thickness",
    "Confining_layers": "Confining layers",
    "EVI": "Enhanced Vegetation Index",
    "Global_Sediment_Thickness": "Sediment thickness",
    "Irrigated_Area_Density_meier": "Irrigated area density",
    "nag_mean_annual_2000_2009_2km": "Net groundwater abstraction",
    "NDWI": "Normalized Difference Water Index",
    "Normalized_clay_indicator": "Clay indicator",
    "pet_trend_2013_2019": "Reference evapotranspiration trend",
    "Population_Density": "Population density",
    "ppt_trend_2013_2019": "Precipitation trend",
    "River_distance": "Distance to rivers",
    "tmax_trend_2013_2019": "T-max trend",
    "tmin_trend_2013_2019": "T-min trend",
    "TRCLM_ET": "Evapotranspiration",
    "TRCLM_precp": "Precipitation",
    "TRCLM_RET": "Reference evapotranspiration",
    "TRCLM_soil": "Soil moisture",
    "TRCLM_Tmax": "Max temperature",
}


def load_training_table(predictors_dir: Path) -> tuple[pd.DataFrame, np.ndarray]:
    sub_path = predictors_dir / "Subsidence.tif"
    with rasterio.open(sub_path) as src:
        sub_arr = src.read(1)
    valid_mask = np.isin(sub_arr, list(CLASSES))
    rows, cols = np.where(valid_mask)
    y = sub_arr[rows, cols].astype(np.int32)
    print(f"  target-valid pixels: {len(y):,}")

    feature_values = {}
    for p in sorted(predictors_dir.glob("*.tif")):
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
    print(f"  fully-observed: {len(y):,} x {X.shape[1]} predictors")
    return X, y


def main():
    print("[feat-imp] loading training stack")
    X, y = load_training_table(Path(PREDICTORS_DIR))
    print("[feat-imp] training 300-tree RF")
    rf = RandomForestClassifier(
        n_estimators=300, max_depth=14, min_samples_split=7,
        class_weight="balanced", n_jobs=-1, random_state=42,
    )
    rf.fit(X, y)

    feature_names = list(X.columns)
    importances = rf.feature_importances_
    std = np.std([tree.feature_importances_ for tree in rf.estimators_], axis=0)
    idx = np.argsort(importances)

    fig, ax = plt.subplots(figsize=(8, 0.35 * len(importances) + 1.5))
    y_pos = np.arange(len(importances))
    display = [DISPLAY.get(feature_names[i], feature_names[i]) for i in idx]
    ax.barh(y_pos, importances[idx], xerr=std[idx], color="#1f77b4",
            edgecolor="white", linewidth=0.5, capsize=2)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(display, fontsize=8)
    ax.set_xlabel("Mean decrease in Gini impurity", fontsize=10)

    plt.tight_layout()
    out = FIG_DIR / "feature_importance.pdf"
    plt.savefig(out, dpi=300, bbox_inches="tight")
    plt.savefig(FIG_DIR / "feature_importance.png", dpi=300, bbox_inches="tight")
    plt.close()
    print(f"  wrote {out.relative_to(REPO)}")

    print("\n  importance ranking:")
    for rank, i in enumerate(idx[::-1], 1):
        name = DISPLAY.get(feature_names[i], feature_names[i])
        print(f"    {rank:2d}. {name:<32s} {importances[i]:.4f}")


if __name__ == "__main__":
    main()
