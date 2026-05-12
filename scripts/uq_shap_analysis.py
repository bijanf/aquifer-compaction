"""
SHAP feature-importance analysis on the 3-class subsidence classifier (NA).

Produces:
  figures/uq_shap_global_NA.{png,pdf}     — global mean |SHAP value| bar chart
  figures/uq_shap_by_aquifer_NA.{png,pdf}  — per-aquifer top-5 predictor breakdown
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
import shap
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
from config import PREDICTORS_NA_DIR

FIG_DIR = REPO_ROOT / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

CLASSES = np.array([1, 5, 10])
CLASS_LABELS = {1: "<1 cm/yr", 5: "1\u20135 cm/yr", 10: ">5 cm/yr"}

AQUIFERS_NA = {
    "Central Valley":         (-122.5, 35.0, -119.0, 40.5),
    "High Plains (Ogallala)": (-104.0, 32.0,  -97.0, 43.0),
    "Mississippi Embayment":  ( -93.0, 32.0,  -88.0, 37.0),
    "Houston-Galveston":      ( -96.0, 29.0,  -94.5, 30.5),
    "Mexico City Basin":      ( -99.5, 19.0,  -98.5, 20.0),
    "Phoenix / Arizona":      (-113.0, 32.0, -110.5, 34.5),
}

PREDICTOR_DISPLAY = {
    "Aridity_Index": "Aridity index",
    "Clay_200cm": "Clay content (200 cm)",
    "Clay_Thickness": "Clay thickness",
    "Confining_layers": "Confining layers",
    "EVI": "Enhanced Vegetation Index",
    "Global_Sediment_Thickness": "Sediment thickness",
    "Irrigated_Area_Density_meier": "Irrigated area density",
    "nag_mean_annual_2000_2009_2km": "Net abstraction",
    "NDWI": "Normalized Difference Water Index",
    "Normalized_clay_indicator": "Clay indicator",
    "pet_trend_2013_2019": "Reference evapotranspiration trend",
    "Population_Density": "Population density",
    "ppt_trend_2013_2019": "Precip. trend",
    "River_distance": "River distance",
    "tmax_trend_2013_2019": "T-max trend",
    "tmin_trend_2013_2019": "T-min trend",
    "TRCLM_ET": "Evapotranspiration",
    "TRCLM_precp": "Precipitation",
    "TRCLM_RET": "Ref. evapotranspiration",
    "TRCLM_soil": "Soil moisture",
    "TRCLM_Tmax": "Max temperature",
}

N_SHAP_GLOBAL = 5000
N_SHAP_AQUIFER = 2000
N_TRAIN_MAX = 50000


def load_training_stack(na_dir: Path):
    rasters = {p.stem: p for p in sorted(Path(na_dir).glob("*.tif"))}
    if "Subsidence" not in rasters:
        raise RuntimeError("Subsidence.tif missing from NA predictors")

    with rasterio.open(rasters["Subsidence"]) as sub:
        ref_shape = sub.shape
        ref_transform = sub.transform
        ref_crs = sub.crs
        sub_arr = sub.read(1).astype(float)

    cols = {}
    for name, path in rasters.items():
        if name == "Subsidence":
            continue
        with rasterio.open(path) as src:
            arr = src.read(1, out_shape=ref_shape).astype(float)
            if src.nodata is not None:
                arr = np.where(arr == src.nodata, np.nan, arr)
        cols[name] = arr.ravel()

    y = sub_arr.ravel()
    valid_y = np.isin(y, list(CLASSES))

    df = pd.DataFrame(cols)
    mask = valid_y & ~df.isna().any(axis=1).values
    X = df.loc[mask].reset_index(drop=True)
    y_out = y[mask].astype(int)

    meta = dict(
        ref_shape=ref_shape,
        ref_transform=ref_transform,
        ref_crs=ref_crs,
        feature_names=list(X.columns),
        full_df=df,
        full_y=y,
        full_mask=mask,
    )
    return X, y_out, meta


def train_classifier(X, y):
    if len(X) > N_TRAIN_MAX:
        idx = np.random.RandomState(42).choice(len(X), N_TRAIN_MAX, replace=False)
        X_tr = X.iloc[idx]
        y_tr = y[idx]
    else:
        X_tr, y_tr = X, y

    clf = RandomForestClassifier(
        n_estimators=300, max_depth=14, min_samples_split=7,
        class_weight="balanced", n_jobs=-1, random_state=42,
    )
    clf.fit(X_tr, y_tr)
    return clf


def extract_aquifer_pixels(meta, bbox):
    ref_transform = meta["ref_transform"]
    ref_shape = meta["ref_shape"]
    full_df = meta["full_df"]
    full_y = meta["full_y"]

    lon_min, lat_min, lon_max, lat_max = bbox
    nrows, ncols = ref_shape
    rows = np.arange(nrows)
    cols_arr = np.arange(ncols)

    lons = ref_transform.c + cols_arr * ref_transform.a
    lats = ref_transform.f + rows * ref_transform.e

    col_mask = (lons >= lon_min) & (lons <= lon_max)
    row_mask = (lats >= lat_min) & (lats <= lat_max)

    row_idx = np.where(row_mask)[0]
    col_idx = np.where(col_mask)[0]

    if len(row_idx) == 0 or len(col_idx) == 0:
        return None, None

    flat_indices = []
    for r in row_idx:
        for c in col_idx:
            flat_indices.append(r * ncols + c)
    flat_indices = np.array(flat_indices)

    y_sub = full_y[flat_indices]
    valid_y = np.isin(y_sub, list(CLASSES))

    df_sub = full_df.iloc[flat_indices]
    valid_feat = ~df_sub.isna().any(axis=1).values
    keep = valid_y & valid_feat

    if keep.sum() < 20:
        return None, None

    X_aq = df_sub.loc[keep].reset_index(drop=True)
    y_aq = y_sub[keep].astype(int)
    return X_aq, y_aq


def display_name(feat):
    return PREDICTOR_DISPLAY.get(feat, feat.replace("_", " "))


def fig_global_shap(shap_vals, feature_names, out_stem):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    abs_mean = np.mean(np.abs(shap_vals), axis=0)
    sign_mean = np.mean(shap_vals, axis=0)

    order = np.argsort(abs_mean)
    abs_sorted = abs_mean[order]
    sign_sorted = sign_mean[order]
    names_sorted = [display_name(feature_names[i]) for i in order]

    colors = ["#d62728" if s > 0 else "#1f77b4" for s in sign_sorted]

    fig, ax = plt.subplots(figsize=(7, 6))
    ax.barh(range(len(abs_sorted)), abs_sorted, color=colors, edgecolor="none")
    ax.set_yticks(range(len(names_sorted)))
    ax.set_yticklabels(names_sorted, fontsize=9)
    ax.set_xlabel("Mean |SHAP value| (subsidence class)", fontsize=10)
    ax.set_title("Global predictor importance — NA 3-class classifier", fontsize=11)

    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor="#d62728", label="Drives toward higher subsidence class"),
        Patch(facecolor="#1f77b4", label="Drives toward lower subsidence class"),
    ]
    ax.legend(handles=legend_elements, loc="lower right", fontsize=8)

    fig.tight_layout()
    fig.savefig(FIG_DIR / f"{out_stem}.png", dpi=200)
    fig.savefig(FIG_DIR / f"{out_stem}.pdf")
    plt.close(fig)
    print(f"  saved {out_stem}.png/.pdf")


def fig_aquifer_shap(aquifer_results, feature_names, out_stem):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    n_aq = len(aquifer_results)
    if n_aq == 0:
        print("  no aquifer results to plot")
        return

    ncols = min(3, n_aq)
    nrows = (n_aq + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(5 * ncols, 4 * nrows))
    if n_aq == 1:
        axes = np.array([axes])
    axes = np.atleast_2d(axes)

    top_k = 5
    for idx, (name, sv) in enumerate(aquifer_results.items()):
        r, c = divmod(idx, ncols)
        ax = axes[r, c]

        abs_mean = np.mean(np.abs(sv), axis=0)
        sign_mean = np.mean(sv, axis=0)
        k = min(top_k, len(abs_mean))
        top_idx = np.argsort(abs_mean)[-k:]

        vals = abs_mean[top_idx]
        signs = sign_mean[top_idx]
        names = [display_name(feature_names[i]) for i in top_idx]
        colors = ["#d62728" if s > 0 else "#1f77b4" for s in signs]

        ax.barh(range(k), vals, color=colors, edgecolor="none")
        ax.set_yticks(range(k))
        ax.set_yticklabels(names, fontsize=8)
        ax.set_xlabel("|SHAP value|", fontsize=8)
        ax.set_title(name, fontsize=10, fontweight="bold")

    for idx in range(n_aq, nrows * ncols):
        r, c = divmod(idx, ncols)
        axes[r, c].set_visible(False)

    fig.suptitle("Per-aquifer predictor importance (top 5)", fontsize=12, y=1.01)
    fig.tight_layout()
    fig.savefig(FIG_DIR / f"{out_stem}.png", dpi=200, bbox_inches="tight")
    fig.savefig(FIG_DIR / f"{out_stem}.pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"  saved {out_stem}.png/.pdf")


def run():
    print("[SHAP] loading NA training stack")
    X, y, meta = load_training_stack(Path(PREDICTORS_NA_DIR))
    feature_names = meta["feature_names"]
    print(f"  {len(X)} training pixels, {len(feature_names)} predictors")

    print("[SHAP] training 3-class RF classifier")
    clf = train_classifier(X, y)

    # --- Global SHAP ---
    print(f"[SHAP] computing TreeExplainer on {N_SHAP_GLOBAL} samples")
    rng = np.random.RandomState(123)
    idx = rng.choice(len(X), min(N_SHAP_GLOBAL, len(X)), replace=False)
    X_sample = X.iloc[idx]

    explainer = shap.TreeExplainer(clf)
    shap_values = explainer.shap_values(X_sample)

    # Normalize format: shap 0.48+ may return (n, f, c) array or list of (n, f)
    if isinstance(shap_values, np.ndarray) and shap_values.ndim == 3:
        sv_for_plot = shap_values[:, :, 2]
    elif isinstance(shap_values, list):
        sv_for_plot = shap_values[2] if len(shap_values) == 3 else shap_values[-1]
    else:
        sv_for_plot = shap_values

    fig_global_shap(sv_for_plot, feature_names, "uq_shap_global_NA")

    top3_idx = np.argsort(np.mean(np.abs(sv_for_plot), axis=0))[-3:][::-1]
    top3 = [feature_names[i] for i in top3_idx]
    print(f"  top-3 global: {top3}")

    # --- Per-aquifer SHAP ---
    print("[SHAP] per-aquifer breakdown")
    aquifer_results = {}
    aquifer_summaries = {}

    for aq_name, bbox in AQUIFERS_NA.items():
        X_aq, y_aq = extract_aquifer_pixels(meta, bbox)
        if X_aq is None:
            print(f"  {aq_name}: insufficient pixels, skipping")
            continue

        n_sample = min(N_SHAP_AQUIFER, len(X_aq))
        idx_aq = rng.choice(len(X_aq), n_sample, replace=False)
        X_aq_sample = X_aq.iloc[idx_aq]

        sv_aq = explainer.shap_values(X_aq_sample)
        if isinstance(sv_aq, np.ndarray) and sv_aq.ndim == 3:
            sv_aq_high = sv_aq[:, :, 2]
        elif isinstance(sv_aq, list):
            sv_aq_high = sv_aq[2] if len(sv_aq) == 3 else sv_aq[-1]
        else:
            sv_aq_high = sv_aq
        aquifer_results[aq_name] = sv_aq_high

        abs_mean = np.mean(np.abs(sv_aq_high), axis=0)
        top5_idx = np.argsort(abs_mean)[-5:][::-1]
        top5 = [(feature_names[i], float(abs_mean[i])) for i in top5_idx]
        aquifer_summaries[aq_name] = top5
        print(f"  {aq_name} ({n_sample} px): top-5 = {[t[0] for t in top5]}")

    fig_aquifer_shap(aquifer_results, feature_names, "uq_shap_by_aquifer_NA")

    return top3, aquifer_summaries


if __name__ == "__main__":
    top3, aq_summaries = run()
    print("\n=== RESULTS ===")
    print(f"Top-3 global predictors: {top3}")
    for name, feats in aq_summaries.items():
        print(f"  {name}: {[f[0] for f in feats]}")
