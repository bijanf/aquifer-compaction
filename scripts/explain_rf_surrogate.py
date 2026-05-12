"""Explain the random-forest classifier with a depth-3 surrogate tree.

Addresses reviewer request to "explain the chosen decision trees" of the RF.
A depth-14 RF is illegible; we instead fit a depth-3 CART surrogate to the
ensemble's predictions and report its fidelity, then trace decision paths
for three archetypal subsiding pixels (Central Valley, Tehran, Indo-Gangetic).

Outputs
-------
  figures/SI/FigS_rf_surrogate.{pdf,png}   — surrogate tree diagram
  tables/decision_paths.tex                — decision-path walk-through
  figures/SI/surrogate_fidelity.json       — fidelity, class weights, metadata

Run
---
  python scripts/explain_rf_surrogate.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rasterio
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
from config import PREDICTORS_DIR

FIG_DIR = REPO / "figures" / "SI"
TAB_DIR = REPO / "tables"
FIG_DIR.mkdir(parents=True, exist_ok=True)
TAB_DIR.mkdir(parents=True, exist_ok=True)

CLASSES = np.array([1, 5, 10])
CLASS_LABELS = {1: "<1 cm/yr", 5: "1-5 cm/yr", 10: ">5 cm/yr"}

# Short display names for tree-node feature labels (kept under 14 chars).
DISPLAY = {
    "Aridity_Index": "AridityIdx",
    "Clay_200cm": "Clay200cm",
    "Clay_Thickness": "ClayThick",
    "Confining_layers": "Confining",
    "EVI": "EnhancedVegIdx",
    "Global_Sediment_Thickness": "SedThick",
    "Irrigated_Area_Density_meier": "IrrigDens",
    "nag_mean_annual_2000_2009_2km": "NetAbstract",
    "NDWI": "NormDiffWaterIdx",
    "Normalized_clay_indicator": "ClayIdx",
    "pet_trend_2013_2019": "RefETtrend",
    "Population_Density": "PopDens",
    "ppt_trend_2013_2019": "PPTtrend",
    "River_distance": "RiverDist",
    "tmax_trend_2013_2019": "TmaxTrend",
    "tmin_trend_2013_2019": "TminTrend",
    "TRCLM_ET": "ET",
    "TRCLM_precp": "Precip",
    "TRCLM_RET": "RET",
    "TRCLM_soil": "SoilMoist",
    "TRCLM_Tmax": "Tmax",
}

# Archetypal pixels for decision-path walk-through.
PROBE_PIXELS = [
    ("Central Valley", -120.0, 36.5),
    ("Tehran",           51.4, 35.7),
    ("Indo-Gangetic",    77.0, 28.0),
]

N_TRAIN_MAX = 50_000
RANDOM_STATE = 42


def load_training_table(predictors_dir: Path) -> tuple[pd.DataFrame, np.ndarray, dict]:
    """Load all valid (target-labelled, fully-observed) pixels once."""
    sub_path = predictors_dir / "Subsidence.tif"
    with rasterio.open(sub_path) as src:
        sub_arr = src.read(1)
        ref_shape = src.shape
        ref_transform = src.transform

    valid_mask = np.isin(sub_arr, list(CLASSES))
    rows, cols = np.where(valid_mask)
    y = sub_arr[rows, cols].astype(np.int32)
    print(f"  target-valid pixels: {len(y):,}")

    predictor_paths = sorted(
        p for p in predictors_dir.glob("*.tif")
        if p.stem != "Subsidence"
    )

    feature_values = {}
    for p in predictor_paths:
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
    rows = rows[keep]
    cols = cols[keep]
    print(f"  fully-observed pixels: {len(y):,} across {X.shape[1]} predictors")

    meta = {
        "ref_shape": ref_shape,
        "ref_transform": ref_transform,
        "rows": rows,
        "cols": cols,
    }
    return X, y, meta


def train_rf(X: pd.DataFrame, y: np.ndarray) -> RandomForestClassifier:
    if len(X) > N_TRAIN_MAX:
        idx = np.random.RandomState(RANDOM_STATE).choice(len(X), N_TRAIN_MAX, replace=False)
        X, y = X.iloc[idx].reset_index(drop=True), y[idx]
    clf = RandomForestClassifier(
        n_estimators=300,
        max_depth=14,
        min_samples_split=7,
        class_weight="balanced",
        n_jobs=-1,
        random_state=RANDOM_STATE,
    )
    clf.fit(X, y)
    return clf


def fit_surrogate(rf: RandomForestClassifier, X: pd.DataFrame) -> tuple[DecisionTreeClassifier, float]:
    """Fit depth-3 CART surrogate to RF's argmax predictions."""
    y_rf = rf.predict(X)
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y_rf, test_size=0.3, random_state=RANDOM_STATE, stratify=y_rf,
    )
    surrogate = DecisionTreeClassifier(
        max_depth=4, random_state=RANDOM_STATE,
    )
    surrogate.fit(X_tr, y_tr)
    fidelity = accuracy_score(y_te, surrogate.predict(X_te))
    return surrogate, float(fidelity)


def render_surrogate(surrogate: DecisionTreeClassifier, feature_names: list[str]) -> Path:
    short_names = [DISPLAY.get(f, f) for f in feature_names]
    class_names = [CLASS_LABELS[c] for c in surrogate.classes_]
    fig, ax = plt.subplots(figsize=(15, 7.5))
    plot_tree(
        surrogate,
        feature_names=short_names,
        class_names=class_names,
        filled=True,
        rounded=True,
        impurity=False,
        proportion=True,
        fontsize=8,
        ax=ax,
    )
    ax.set_title(
        "Depth-4 CART surrogate of the 300-tree / depth-14 random forest",
        fontsize=11, fontweight="bold",
    )
    out_pdf = FIG_DIR / "FigS_rf_surrogate.pdf"
    fig.savefig(out_pdf, dpi=220, bbox_inches="tight")
    fig.savefig(FIG_DIR / "FigS_rf_surrogate.png", dpi=220, bbox_inches="tight")
    plt.close(fig)
    return out_pdf


def lonlat_to_rowcol(lon: float, lat: float, transform) -> tuple[int, int]:
    col = int((lon - transform.c) / transform.a)
    row = int((lat - transform.f) / transform.e)
    return row, col


def nearest_valid_pixel(target_row: int, target_col: int, meta: dict) -> int | None:
    """Index in X of the valid pixel nearest to (target_row, target_col)."""
    rows = meta["rows"]
    cols = meta["cols"]
    d2 = (rows - target_row) ** 2 + (cols - target_col) ** 2
    idx = int(np.argmin(d2))
    if d2[idx] > 200 ** 2:  # >4 degrees away -> no nearby valid pixel
        return None
    return idx


def trace_decision_path(
    surrogate: DecisionTreeClassifier,
    rf: RandomForestClassifier,
    X: pd.DataFrame,
    meta: dict,
) -> list[dict]:
    """Walk each probe pixel through the surrogate tree, record RF prediction."""
    rows = []
    tree = surrogate.tree_
    feature_names = list(X.columns)

    for name, lon, lat in PROBE_PIXELS:
        target_row, target_col = lonlat_to_rowcol(lon, lat, meta["ref_transform"])
        idx = nearest_valid_pixel(target_row, target_col, meta)
        if idx is None:
            rows.append(dict(
                name=name, lon=lon, lat=lat, rf_class=None, surrogate_class=None,
                path=[], note="no valid pixel within 4 deg",
            ))
            continue

        x = X.iloc[idx].values.reshape(1, -1)
        rf_cls = int(rf.predict(x)[0])
        sur_cls = int(surrogate.predict(x)[0])

        node_id = 0
        path_steps = []
        while tree.children_left[node_id] != tree.children_right[node_id]:
            feat = feature_names[tree.feature[node_id]]
            thr = float(tree.threshold[node_id])
            val = float(x[0, tree.feature[node_id]])
            if val <= thr:
                step = f"{DISPLAY.get(feat, feat)} = {val:.3g} <= {thr:.3g}"
                node_id = tree.children_left[node_id]
            else:
                step = f"{DISPLAY.get(feat, feat)} = {val:.3g} > {thr:.3g}"
                node_id = tree.children_right[node_id]
            path_steps.append(step)

        rows.append(dict(
            name=name, lon=lon, lat=lat,
            rf_class=CLASS_LABELS[rf_cls],
            surrogate_class=CLASS_LABELS[sur_cls],
            path=path_steps,
            note="",
        ))
    return rows


def write_paths_latex(paths: list[dict], fidelity: float) -> Path:
    out = TAB_DIR / "decision_paths.tex"
    lines = [
        "% Auto-generated by scripts/explain_rf_surrogate.py",
        "\\begin{table}[!htbp]",
        "\\centering",
        "\\caption{Depth-4 surrogate decision paths for three archetypal subsiding pixels. "
        f"Surrogate fidelity on a held-out 30\\% sample of random-forest predictions: {fidelity*100:.1f}\\%. "
        "Each row traces the surrogate's splits from root to leaf; the random-forest prediction for "
        "the same pixel is shown for reference.}",
        "\\label{tab:decision_paths}",
        "\\begin{tabular}{l l l p{7.5cm}}",
        "\\hline",
        "Pixel & RF class & Surrogate class & Decision-path steps \\\\",
        "\\hline",
    ]
    for row in paths:
        path_str = " \\ensuremath{\\rightarrow} ".join(
            s.replace("_", "\\_") for s in row["path"]
        ) if row["path"] else row["note"]
        rf_cls = row["rf_class"] or "--"
        sur_cls = row["surrogate_class"] or "--"
        lines.append(
            f"{row['name']} & {rf_cls} & {sur_cls} & {path_str} \\\\"
        )
    lines += [
        "\\hline",
        "\\end{tabular}",
        "\\end{table}",
    ]
    out.write_text("\n".join(lines) + "\n")
    return out


def main():
    print("[surrogate] loading training table from", PREDICTORS_DIR)
    X, y, meta = load_training_table(Path(PREDICTORS_DIR))
    print("[surrogate] training 300-tree RF (max_depth=14)")
    rf = train_rf(X, y)
    print("  RF in-sample accuracy:", accuracy_score(y, rf.predict(X)))

    print("[surrogate] fitting depth-4 CART surrogate")
    surrogate, fidelity = fit_surrogate(rf, X)
    print(f"  surrogate fidelity on held-out 30%: {fidelity*100:.1f}%")

    print("[surrogate] rendering tree diagram")
    render_surrogate(surrogate, list(X.columns))

    print("[surrogate] tracing decision paths")
    paths = trace_decision_path(surrogate, rf, X, meta)
    write_paths_latex(paths, fidelity)

    meta_out = {
        "fidelity_heldout_30pct": fidelity,
        "n_training_pixels": int(len(X)),
        "n_features": int(X.shape[1]),
        "feature_names": list(X.columns),
        "probes": [
            dict(name=r["name"], rf=r["rf_class"], surrogate=r["surrogate_class"],
                 path=r["path"])
            for r in paths
        ],
    }
    (FIG_DIR / "surrogate_fidelity.json").write_text(json.dumps(meta_out, indent=2))
    print("  wrote figures/SI/FigS_rf_surrogate.{pdf,png}")
    print("  wrote tables/decision_paths.tex")
    print("  wrote figures/SI/surrogate_fidelity.json")


if __name__ == "__main__":
    main()
