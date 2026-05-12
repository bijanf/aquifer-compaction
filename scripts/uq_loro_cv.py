"""
Leave-one-region-out cross-validation on the NA 3-class subsidence classifier.

Partitions NA pixels into geographic regions and evaluates whether the
model generalises across regions by training on complement, testing on
held-out region.

Produces:
  figures/uq_loro_accuracy_NA.{png,pdf}  — bar chart of held-out accuracy + F1
  model_output/UQ/uq_loro_results_NA.csv — per-region metrics
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
from config import PREDICTORS_NA_DIR, OUTPUT_DIR

FIG_DIR = REPO_ROOT / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)
UQ_DIR = OUTPUT_DIR / "UQ"
UQ_DIR.mkdir(parents=True, exist_ok=True)

CLASSES = np.array([1, 5, 10])

REGIONS = {
    "W United States":  {"lon": (-130.0, -110.0), "lat": (31.0, 49.0)},
    "Central US":       {"lon": (-110.0,  -95.0), "lat": (25.0, 49.0)},
    "E United States":  {"lon": ( -95.0,  -65.0), "lat": (25.0, 49.0)},
    "Mexico":           {"lon": (-120.0,  -85.0), "lat": (14.0, 25.0)},
    "Canada":           {"lon": (-145.0,  -50.0), "lat": (49.0, 75.0)},
}


def load_training_stack(na_dir: Path):
    rasters = {p.stem: p for p in sorted(Path(na_dir).glob("*.tif"))}
    if "Subsidence" not in rasters:
        raise RuntimeError("Subsidence.tif missing from NA predictors")

    with rasterio.open(rasters["Subsidence"]) as sub:
        ref_shape = sub.shape
        ref_transform = sub.transform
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

    nrows, ncols_raster = ref_shape
    col_indices = np.arange(ncols_raster)
    row_indices = np.arange(nrows)
    lons = ref_transform.c + col_indices * ref_transform.a
    lats = ref_transform.f + row_indices * ref_transform.e
    lon_grid, lat_grid = np.meshgrid(lons, lats)
    lon_flat = lon_grid.ravel()[mask]
    lat_flat = lat_grid.ravel()[mask]

    return X, y_out, lon_flat, lat_flat


def assign_regions(lon, lat):
    labels = np.full(len(lon), "", dtype=object)
    for region_name, bounds in REGIONS.items():
        lo_lon, hi_lon = bounds["lon"]
        lo_lat, hi_lat = bounds["lat"]
        in_region = (
            (lon >= lo_lon) & (lon <= hi_lon) &
            (lat >= lo_lat) & (lat <= hi_lat)
        )
        labels[in_region & (labels == "")] = region_name
    return labels


def run():
    print("[LORO-CV] loading NA training stack")
    X, y, lon, lat = load_training_stack(Path(PREDICTORS_NA_DIR))
    print(f"  {len(X)} valid pixels, {len(X.columns)} predictors")

    region_labels = assign_regions(lon, lat)

    # Baseline: full-data accuracy with 70/30 split
    from sklearn.model_selection import train_test_split
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.3, random_state=42, stratify=y
    )
    clf_base = RandomForestClassifier(
        n_estimators=300, max_depth=14, min_samples_split=7,
        class_weight="balanced", n_jobs=-1, random_state=42,
    )
    clf_base.fit(X_tr, y_tr)
    baseline_acc = accuracy_score(y_te, clf_base.predict(X_te))
    baseline_f1 = f1_score(y_te, clf_base.predict(X_te), average="macro")
    print(f"  baseline (70/30 split): accuracy={baseline_acc:.3f}, F1={baseline_f1:.3f}")

    results = []
    unique_regions = [r for r in REGIONS if (region_labels == r).sum() > 0]
    print(f"  regions with data: {unique_regions}")

    for region in unique_regions:
        mask_test = region_labels == region
        mask_train = (region_labels != region) & (region_labels != "")
        n_test = mask_test.sum()
        n_train = mask_train.sum()

        if n_test < 30:
            print(f"  {region}: only {n_test} pixels, skipping")
            continue

        X_train = X.loc[mask_train].reset_index(drop=True)
        y_train = y[mask_train]
        X_test = X.loc[mask_test].reset_index(drop=True)
        y_test = y[mask_test]

        clf = RandomForestClassifier(
            n_estimators=300, max_depth=14, min_samples_split=7,
            class_weight="balanced", n_jobs=-1, random_state=42,
        )
        clf.fit(X_train, y_train)
        y_pred = clf.predict(X_test)

        acc = accuracy_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred, average="macro")

        results.append({
            "region": region, "n_test": n_test, "n_train": n_train,
            "accuracy": round(acc, 4), "f1_macro": round(f1, 4),
        })
        print(f"  {region}: n_test={n_test}, accuracy={acc:.3f}, F1={f1:.3f}")

    df_results = pd.DataFrame(results)
    csv_path = UQ_DIR / "uq_loro_results_NA.csv"
    df_results.to_csv(csv_path, index=False)
    print(f"  saved {csv_path}")

    plot_results(df_results, baseline_acc, baseline_f1)

    mean_acc = df_results["accuracy"].mean()
    worst_row = df_results.loc[df_results["accuracy"].idxmin()]
    return mean_acc, worst_row["region"], worst_row["accuracy"]


def plot_results(df, baseline_acc, baseline_f1):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    regions = df["region"].values
    acc = df["accuracy"].values
    f1 = df["f1_macro"].values
    x = np.arange(len(regions))
    width = 0.35

    fig, ax = plt.subplots(figsize=(9, 5))
    bars_acc = ax.bar(x - width / 2, acc, width, label="Classification accuracy",
                      color="#2196F3", edgecolor="none")
    bars_f1 = ax.bar(x + width / 2, f1, width, label="F1 macro",
                     color="#FF9800", edgecolor="none")

    ax.axhline(baseline_acc, ls="--", lw=1.2, color="#2196F3", alpha=0.6,
               label=f"Baseline accuracy ({baseline_acc:.3f})")
    ax.axhline(baseline_f1, ls="--", lw=1.2, color="#FF9800", alpha=0.6,
               label=f"Baseline F1 ({baseline_f1:.3f})")

    ax.set_xticks(x)
    ax.set_xticklabels(regions, fontsize=9, rotation=20, ha="right")
    ax.set_ylabel("Score", fontsize=10)
    ax.set_title("Leave-one-region-out CV — NA 3-class classifier", fontsize=11)
    ax.set_ylim(0, 1.05)
    ax.legend(fontsize=8, loc="lower right")

    for bar_group in [bars_acc, bars_f1]:
        for bar in bar_group:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.01,
                    f"{h:.2f}", ha="center", va="bottom", fontsize=7)

    fig.tight_layout()
    stem = "uq_loro_accuracy_NA"
    fig.savefig(FIG_DIR / f"{stem}.png", dpi=200)
    fig.savefig(FIG_DIR / f"{stem}.pdf")
    plt.close(fig)
    print(f"  saved {stem}.png/.pdf")


if __name__ == "__main__":
    mean_acc, worst_region, worst_acc = run()
    print(f"\n=== SUMMARY ===")
    print(f"Mean held-out accuracy: {mean_acc:.3f}")
    print(f"Worst region: {worst_region} at accuracy={worst_acc:.3f}")
