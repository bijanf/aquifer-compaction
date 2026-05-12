"""
MAPIE conformal prediction sets on the 3-class subsidence classifier (NA).

Wraps the same RandomForestClassifier used in the baseline pipeline with
MapieClassifier to produce distribution-free prediction sets at any
user-chosen miscoverage level alpha. A prediction set of size 1 means
the classifier is confident; size 3 means all classes are plausible.

Outputs (under figures/):
  uq_mapie_calibration_NA.{png,pdf}   — empirical coverage vs nominal
  uq_mapie_setsize_NA.{png,pdf}       — per-pixel prediction-set-size map
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from rasterio.windows import from_bounds
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from mapie.classification import SplitConformalClassifier

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
from config import PREDICTORS_NA_DIR, NA_BBOX

FIG_DIR = REPO_ROOT / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

CLASSES = np.array([1, 5, 10])
CLASS_LABELS = {1: "<1 cm/yr", 5: "1–5 cm/yr", 10: ">5 cm/yr"}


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
    y = y[mask].astype(int)

    meta = dict(
        ref_shape=ref_shape,
        ref_transform=ref_transform,
        ref_crs=ref_crs,
        feature_names=list(X.columns),
        full_df=df,
        grid_valid_mask=~df.isna().any(axis=1).values,
    )
    return X, y, meta


def _empirical_coverage(y_true, y_pred_sets, alphas):
    empirical = []
    for i in range(len(alphas)):
        ps = y_pred_sets[:, :, i]
        covered = np.array([ps[j, np.where(CLASSES == y_true[j])[0][0]]
                            for j in range(len(y_true))])
        empirical.append(float(np.mean(covered)))
    return empirical


def fig_calibration(y_test, results_by_score, alphas, n_train, n_cal,
                    out_stem):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    nominal = 1.0 - alphas
    colors = {"LAC": "#1f77b4", "APS": "#d62728"}

    fig, ax = plt.subplots(figsize=(5.5, 5.0))
    for name, empirical in results_by_score.items():
        ax.plot(nominal, empirical, "o-", color=colors.get(name, "gray"),
                lw=1.8, ms=4, label=f"{name}")
    ax.plot([0, 1], [0, 1], "k--", lw=0.8, label="Perfect calibration")
    ax.set_xlabel("Nominal coverage (1 − α)")
    ax.set_ylabel("Empirical coverage")
    ax.set_title(
        "Conformal prediction-set calibration (NA subsidence classifier)"
    )
    ax.legend(loc="lower right", fontsize=9)
    ax.set_xlim(0.65, 1.0)
    ax.set_ylim(0.65, 1.02)
    ax.text(0.03, 0.97,
            f"n train = {n_train:,}\nn calibration = {n_cal:,}\n"
            f"3-class RF classifier",
            transform=ax.transAxes, va="top", ha="left",
            fontsize=9, bbox=dict(facecolor="white", edgecolor="0.7", alpha=0.9))
    fig.tight_layout()
    fig.savefig(FIG_DIR / f"{out_stem}.png", dpi=200)
    fig.savefig(FIG_DIR / f"{out_stem}.pdf")
    plt.close(fig)


def fig_setsize_map(setsize_2d, meta, pct, out_stem):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import cartopy.crs as ccrs
    import cartopy.feature as cfeature
    from matplotlib.colors import ListedColormap, BoundaryNorm

    t = meta["ref_transform"]
    h, w = meta["ref_shape"]
    extent = (t.c, t.c + t.a * w, t.f + t.e * h, t.f)

    cmap = ListedColormap(["#2ca02c", "#ff7f0e", "#d62728"])
    norm = BoundaryNorm([0.5, 1.5, 2.5, 3.5], cmap.N)

    proj = ccrs.PlateCarree()
    fig, ax = plt.subplots(figsize=(10, 6), subplot_kw=dict(projection=proj))
    masked = np.where(setsize_2d == 0, np.nan, setsize_2d)
    im = ax.imshow(masked, extent=extent, origin="upper",
                   transform=proj, cmap=cmap, norm=norm, interpolation="nearest")
    ax.add_feature(cfeature.LAND, facecolor="#f5f5f5", zorder=0)
    ax.add_feature(cfeature.OCEAN, facecolor="#e5eef5", zorder=0)
    ax.coastlines(linewidth=0.5, color="0.3")
    ax.add_feature(cfeature.BORDERS, linewidth=0.4, edgecolor="0.4")
    ax.add_feature(cfeature.STATES, linewidth=0.25, edgecolor="0.55")
    ax.set_extent([-130, -60, 15, 55], crs=proj)
    cb = fig.colorbar(im, ax=ax, orientation="horizontal",
                      pad=0.05, shrink=0.6, ticks=[1, 2, 3])
    cb.ax.set_xticklabels(["1 (confident)", "2 (moderate)", "3 (uncertain)"])
    cb.set_label("Prediction set size at α = 0.10")
    ax.set_title(
        f"MAPIE conformal prediction-set size — NA subsidence classifier\n"
        f"set=1: {pct[1]:.1f}%   set=2: {pct[2]:.1f}%   set=3: {pct[3]:.1f}%"
    )
    fig.tight_layout()
    fig.savefig(FIG_DIR / f"{out_stem}.png", dpi=200, bbox_inches="tight")
    fig.savefig(FIG_DIR / f"{out_stem}.pdf", bbox_inches="tight")
    plt.close(fig)


def run():
    t0 = time.time()

    print("[MAPIE] loading NA training stack")
    X, y, meta = load_training_stack(Path(PREDICTORS_NA_DIR))
    print(f"  X shape={X.shape}, classes={np.unique(y)}")

    X_train, X_rest, y_train, y_rest = train_test_split(
        X, y, test_size=0.4, random_state=567, stratify=y
    )
    X_cal, X_test, y_cal, y_test = train_test_split(
        X_rest, y_rest, test_size=0.5, random_state=567, stratify=y_rest
    )
    print(f"  train={len(X_train)}, cal={len(X_cal)}, test={len(X_test)}")

    print("[MAPIE] training 3-class RandomForestClassifier")
    clf = RandomForestClassifier(
        n_estimators=300, max_depth=14, min_samples_split=7,
        class_weight="balanced", n_jobs=-1, random_state=42,
    )
    clf.fit(X_train.values, y_train)

    alphas = np.arange(0.05, 0.31, 0.01)
    confidence_levels = list(1.0 - alphas)

    results_by_score = {}
    for score_name in ("LAC", "APS"):
        print(f"[MAPIE] calibrating with {score_name} conformity score")
        mc = SplitConformalClassifier(
            estimator=clf, confidence_level=confidence_levels,
            conformity_score=score_name.lower(), prefit=True, random_state=42,
        )
        mc.conformalize(X_cal.values, y_cal)
        _, ps = mc.predict_set(X_test.values)
        emp = _empirical_coverage(y_test, ps, alphas)
        results_by_score[score_name] = emp
        idx_90 = int(np.argmin(np.abs((1.0 - alphas) - 0.90)))
        print(f"  {score_name} coverage at nominal 90%: {emp[idx_90]:.3f}")

    fig_calibration(y_test, results_by_score, alphas,
                    len(X_train), len(X_cal), "uq_mapie_calibration_NA")

    idx_90 = int(np.argmin(np.abs((1.0 - alphas) - 0.90)))
    cov_lac_90 = results_by_score["LAC"][idx_90]
    cov_aps_90 = results_by_score["APS"][idx_90]
    print(f"  LAC coverage at alpha=0.10: {cov_lac_90:.3f}")
    print(f"  APS coverage at alpha=0.10: {cov_aps_90:.3f}")

    # --- Step 2: prediction-set-size map ---
    print("[MAPIE] predicting set sizes on full NA grid (alpha=0.10)")
    mapie_010 = SplitConformalClassifier(
        estimator=clf, confidence_level=0.90,
        conformity_score="aps", prefit=True, random_state=42,
    )
    mapie_010.conformalize(X_cal.values, y_cal)

    grid_mask = meta["grid_valid_mask"]
    X_grid = meta["full_df"].loc[grid_mask, meta["feature_names"]].values

    chunk = 50_000
    n_grid = X_grid.shape[0]
    setsize_flat = np.zeros(n_grid, dtype=np.int8)
    for i in range(0, n_grid, chunk):
        end = min(i + chunk, n_grid)
        _, ps = mapie_010.predict_set(X_grid[i:end])
        setsize_flat[i:end] = ps[:, :, 0].sum(axis=1).astype(np.int8)
        if i % (chunk * 10) == 0:
            print(f"  chunk {i//chunk}/{n_grid//chunk}")

    setsize_full = np.zeros(len(grid_mask), dtype=np.int8)
    setsize_full[grid_mask] = setsize_flat
    setsize_2d = setsize_full.reshape(meta["ref_shape"])

    valid = setsize_flat[setsize_flat > 0]
    pct = {
        1: float(np.mean(valid == 1)) * 100,
        2: float(np.mean(valid == 2)) * 100,
        3: float(np.mean(valid == 3)) * 100,
    }
    print(f"  set-size distribution: 1={pct[1]:.1f}% 2={pct[2]:.1f}% 3={pct[3]:.1f}%")

    fig_setsize_map(setsize_2d, meta, pct, "uq_mapie_setsize_NA")

    metrics = dict(
        n_train=len(X_train),
        n_cal=len(X_cal),
        n_test=len(X_test),
        lac_coverage_at_alpha_010=cov_lac_90,
        aps_coverage_at_alpha_010=cov_aps_90,
        setsize_pct=pct,
        runtime_sec=time.time() - t0,
    )
    (FIG_DIR / "uq_mapie_conformal_NA.json").write_text(
        json.dumps(metrics, indent=2)
    )
    print(f"[MAPIE] done in {metrics['runtime_sec']:.1f}s")
    print(json.dumps(metrics, indent=2))
    return metrics


if __name__ == "__main__":
    run()
