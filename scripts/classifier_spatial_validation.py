"""Random-split and spatially blocked validation of the subsidence classifier.

Rebuilds the 44,114-sample training table (21 predictors, classes 1/5/10 cm/yr),
defines spatial regions from 8-connected occupied 1-degree cells, and scores
the random forest under random 70/30, random 10-fold, region-grouped 10-fold
and leave-one-region-out validation, with and without isotonic recalibration.

Input : predictor rasters located through config.PREDICTORS_DIR.
Output: classifier_spatial_validation.json and
        classifier_spatial_validation_predictions.csv in --out.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from scipy import ndimage
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    log_loss,
    precision_recall_fscore_support,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold, train_test_split

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from config import PREDICTORS_DIR  # noqa: E402

CLASSES = np.array([1, 5, 10])
N_EXPECTED = 44_114
SEED_SPLIT = 567
SEED_FOLDS = 2024
SEED_MODEL = 567
N_JOBS = 4
MIN_LOCO = 500
N_NAMED = 15
CELL_DEG = 1.0

# Primary specification: the training code used for the published model
# (max_features=7, fractional minimum leaf size 1e-5, seed 567).
RF_PRIMARY = dict(
    n_estimators=300,
    max_depth=14,
    min_samples_split=7,
    min_samples_leaf=1e-5,
    max_features=7,
    class_weight="balanced",
    oob_score=False,
)
# Secondary specification: the settings of the probability-map script
# (library default max_features, default leaf size, seed 42).
RF_SECONDARY = dict(n_estimators=300, max_depth=14, min_samples_split=7, class_weight="balanced")

# Region names by bounding box of the region centre (lon_min, lon_max,
# lat_min, lat_max); applied to the largest regions only.
REGION_NAMES = [
    ("Western United States (California-dominated)", -126, -110, 30, 50),
    ("Pannonian Basin (Hungary and Serbia)", 18, 23, 45, 48),
    ("Southern Europe (France to western Turkey)", 0, 31, 34, 47),
    ("Eastern China (Anhui and Jiangsu)", 115, 119, 30, 34),
    ("North China Plain", 113, 122, 35, 41),
    ("Nile Delta, Egypt", 29, 33, 29, 32),
    ("Balochistan (Quetta region)", 65, 69, 28, 32),
    ("Northwestern Europe (Benelux and southern England)", 0, 7, 49, 53),
    ("Northern Iran (Qazvin to Tehran)", 46, 52, 34, 37),
    ("Central Iraq (Mesopotamia)", 43, 46, 33, 35),
    ("Japan and Korea", 125, 143, 30, 43),
    ("West Java, Indonesia", 106, 108, -8, -6),
    ("Taiwan", 120, 122, 23, 26),
    ("Shanghai delta, China", 120.5, 122, 30.3, 31.6),
    ("Eastern United States (Atlantic coast)", -82, -68, 30, 45),
    ("Luzon, Philippines", 119, 122, 13, 17),
]


def load_table(pred_dir: Path):
    """Return features, labels, row/col and lon/lat of complete samples."""
    with rasterio.open(pred_dir / "Subsidence.tif") as src:
        arr = src.read(1)
        transform = src.transform
    rows, cols = np.where(np.isin(arr, CLASSES))
    y = arr[rows, cols].astype(int)
    feats = {}
    for p in sorted(pred_dir.glob("*.tif")):
        if p.stem == "Subsidence":
            continue
        with rasterio.open(p) as src:
            v = src.read(1)[rows, cols].astype(np.float32)
            nd = src.nodata
        feats[p.stem] = np.where(v == nd, np.nan, v) if nd is not None else v
    X = pd.DataFrame(feats)
    keep = ~X.isna().any(axis=1).values
    X, y, rows, cols = X[keep].reset_index(drop=True), y[keep], rows[keep], cols[keep]
    lon = transform.c + (cols + 0.5) * transform.a
    lat = transform.f + (rows + 0.5) * transform.e
    return X, y, rows, cols, lon, lat


def define_regions(lon, lat):
    """Label 8-connected components of occupied 1-degree cells.

    Region ids are numbered from 1 in order of decreasing sample count.
    """
    ci = np.floor(lon / CELL_DEG).astype(int)
    cj = np.floor(lat / CELL_DEG).astype(int)
    i0, j0 = ci.min(), cj.min()
    grid = np.zeros((ci.max() - i0 + 1, cj.max() - j0 + 1), dtype=int)
    grid[ci - i0, cj - j0] = 1
    lab, _ = ndimage.label(grid, structure=np.ones((3, 3)))
    raw = lab[ci - i0, cj - j0]
    order = pd.Series(raw).value_counts().index.values
    remap = {old: new for new, old in enumerate(order, start=1)}
    return np.array([remap[r] for r in raw])


def region_table(region, y, lon, lat):
    rows = []
    for rid in np.unique(region):
        m = region == rid
        rows.append(
            dict(
                region=int(rid),
                n=int(m.sum()),
                lon_min=float(lon[m].min()),
                lon_max=float(lon[m].max()),
                lat_min=float(lat[m].min()),
                lat_max=float(lat[m].max()),
                n_class_1=int((y[m] == 1).sum()),
                n_class_5=int((y[m] == 5).sum()),
                n_class_10=int((y[m] == 10).sum()),
                name=None,
            )
        )
    for row in rows[:N_NAMED]:
        clon = 0.5 * (row["lon_min"] + row["lon_max"])
        clat = 0.5 * (row["lat_min"] + row["lat_max"])
        for name, x0, x1, y0, y1 in REGION_NAMES:
            if x0 <= clon <= x1 and y0 <= clat <= y1:
                row["name"] = name
                break
    return rows


def onehot(y):
    return (y[:, None] == CLASSES[None, :]).astype(float)


def train_frequencies(y_train):
    return np.array([(y_train == c).mean() for c in CLASSES])


def ece_and_table(p, o, n_bins=10):
    edges = np.linspace(0, 1, n_bins + 1)
    idx = np.clip(np.digitize(p, edges[1:-1]), 0, n_bins - 1)
    table, ece = [], 0.0
    for b in range(n_bins):
        m = idx == b
        if m.sum() == 0:
            table.append(
                dict(
                    bin_low=edges[b],
                    bin_high=edges[b + 1],
                    mean_forecast=None,
                    observed_frequency=None,
                    count=0,
                )
            )
            continue
        mf, of = float(p[m].mean()), float(o[m].mean())
        ece += m.mean() * abs(mf - of)
        table.append(
            dict(
                bin_low=float(edges[b]),
                bin_high=float(edges[b + 1]),
                mean_forecast=mf,
                observed_frequency=of,
                count=int(m.sum()),
            )
        )
    return float(ece), table


def safe(fn, *args, **kwargs):
    try:
        return float(fn(*args, **kwargs))
    except ValueError:
        return None


def score(y, proba, ref):
    """All metrics for samples ``y`` with class probabilities ``proba`` (n, 3).

    ``ref`` holds the per-sample reference class frequencies (n, 3) taken
    from the corresponding training data.
    """
    pred = CLASSES[np.argmax(proba, axis=1)]
    obs = onehot(y)
    prec, rec, f1, sup = precision_recall_fscore_support(y, pred, labels=CLASSES, zero_division=0)
    present = sup > 0
    out = dict(
        n=int(len(y)),
        accuracy=float((pred == y).mean()),
        balanced_accuracy=float(rec[present].mean()),
        f1_weighted=float((f1 * sup).sum() / sup.sum()),
        f1_macro=float(f1[present].mean()),
        per_class={
            str(int(c)): dict(
                precision=float(prec[i]), recall=float(rec[i]), f1=float(f1[i]), support=int(sup[i])
            )
            for i, c in enumerate(CLASSES)
        },
        confusion_matrix=confusion_matrix(y, pred, labels=CLASSES).tolist(),
    )
    brier = float(np.mean(np.sum((proba - obs) ** 2, axis=1)))
    brier_ref = float(np.mean(np.sum((ref - obs) ** 2, axis=1)))
    out["brier_multiclass"] = brier
    out["brier_multiclass_reference"] = brier_ref
    out["brier_skill_multiclass"] = 1 - brier / brier_ref if brier_ref > 0 else None
    out["log_loss"] = safe(log_loss, y, np.clip(proba, 1e-15, 1), labels=CLASSES)
    out["roc_auc_ovr"], out["average_precision"] = {}, {}
    for i, c in enumerate(CLASSES):
        o = obs[:, i]
        ok = 0 < o.sum() < len(o)
        out["roc_auc_ovr"][str(int(c))] = safe(roc_auc_score, o, proba[:, i]) if ok else None
        out["average_precision"][str(int(c))] = (
            safe(average_precision_score, o, proba[:, i]) if ok else None
        )
    out["binary_event_ge_1cm"] = score_binary(y, proba, ref)
    return out


def score_binary(y, proba, ref):
    """Metrics for the event 'subsidence of at least 1 cm/yr' (classes 5, 10)."""
    p = proba[:, 1] + proba[:, 2]
    o = (y >= 5).astype(float)
    q = ref[:, 1] + ref[:, 2]
    brier = float(np.mean((p - o) ** 2))
    brier_ref = float(np.mean((q - o) ** 2))
    ok = 0 < o.sum() < len(o)
    ece, table = ece_and_table(p, o)
    return dict(
        prevalence=float(o.mean()),
        roc_auc=safe(roc_auc_score, o, p) if ok else None,
        average_precision=safe(average_precision_score, o, p) if ok else None,
        brier=brier,
        brier_reference=brier_ref,
        brier_skill=1 - brier / brier_ref if brier_ref > 0 else None,
        ece_10bins=ece,
        reliability=table,
    )


def fit_predict(rf_kwargs, seed, X_tr, y_tr, X_te):
    clf = RandomForestClassifier(random_state=seed, n_jobs=N_JOBS, **rf_kwargs)
    clf.fit(X_tr, y_tr)
    assert list(clf.classes_) == list(CLASSES)
    return clf.predict_proba(X_te)


def fit_predict_calibrated(rf_kwargs, seed, X_tr, y_tr, g_tr, X_te):
    """Isotonic recalibration fitted inside the training fold.

    The inner calibration folds are grouped by region, so calibration data
    never share a region with the data the inner forest was trained on.
    """
    inner = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED_FOLDS)
    splits = list(inner.split(X_tr, y_tr, g_tr))
    base = RandomForestClassifier(random_state=seed, n_jobs=N_JOBS, **rf_kwargs)
    cal = CalibratedClassifierCV(base, method="isotonic", cv=splits)
    cal.fit(X_tr, y_tr)
    return cal.predict_proba(X_te)


def run_folds(splits, X, y, rf_kwargs, seed, groups=None, calibrate=False):
    proba = np.full((len(y), 3), np.nan)
    ref = np.full((len(y), 3), np.nan)
    fold = np.full(len(y), -1)
    for k, (tr, te) in enumerate(splits):
        if calibrate:
            proba[te] = fit_predict_calibrated(
                rf_kwargs, seed, X.iloc[tr], y[tr], groups[tr], X.iloc[te]
            )
        else:
            proba[te] = fit_predict(rf_kwargs, seed, X.iloc[tr], y[tr], X.iloc[te])
        ref[te] = train_frequencies(y[tr])
        fold[te] = k
    assert not np.isnan(proba).any()
    return proba, ref, fold


def main():
    sys.stdout.reconfigure(line_buffering=True)
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "analysis")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    warnings.filterwarnings("ignore", category=UserWarning)
    t0 = time.time()

    X, y, rows, cols, lon, lat = load_table(Path(PREDICTORS_DIR))
    assert len(y) == N_EXPECTED, len(y)
    counts = {int(c): int((y == c).sum()) for c in CLASSES}
    print(f"samples {len(y):,}; class counts {counts}")
    region = define_regions(lon, lat)
    regions = region_table(region, y, lon, lat)
    print(
        f"regions {len(regions)}; largest {[(r['region'], r['n'], r['name']) for r in regions[:5]]}"
    )

    results = dict(
        settings=dict(
            rf_primary=RF_PRIMARY,
            rf_secondary=RF_SECONDARY,
            seed_split=SEED_SPLIT,
            seed_folds=SEED_FOLDS,
            seed_model=SEED_MODEL,
            seed_model_secondary=42,
            n_samples=len(y),
            class_counts=counts,
            predictors=list(X.columns),
            region_cell_degrees=CELL_DEG,
            min_samples_leave_one_region_out=MIN_LOCO,
        ),
        regions=regions,
    )
    preds = pd.DataFrame(dict(lon=lon, lat=lat, region=region, true_class=y))

    def add_preds(tag, proba):
        for i, c in enumerate(CLASSES):
            preds[f"p{int(c)}_{tag}"] = proba[:, i]
        preds[f"pred_{tag}"] = CLASSES[np.argmax(proba, axis=1)]

    idx = np.arange(len(y))
    tr, te = train_test_split(idx, test_size=0.3, random_state=SEED_SPLIT, shuffle=True, stratify=y)
    schemes = {}

    t = time.time()
    p = fit_predict(RF_PRIMARY, SEED_MODEL, X.iloc[tr], y[tr], X.iloc[te])
    ref = np.tile(train_frequencies(y[tr]), (len(te), 1))
    schemes["a_random_split_70_30"] = score(y[te], p, ref)
    print(f"a done {time.time() - t:.0f}s: acc {schemes['a_random_split_70_30']['accuracy']:.3f}")

    t = time.time()
    skf = StratifiedKFold(n_splits=10, shuffle=True, random_state=SEED_FOLDS)
    p_b, ref_b, _ = run_folds(list(skf.split(X, y)), X, y, RF_PRIMARY, SEED_MODEL)
    schemes["b_random_10fold"] = score(y, p_b, ref_b)
    add_preds("b", p_b)
    print(f"b done {time.time() - t:.0f}s: acc {schemes['b_random_10fold']['accuracy']:.3f}")

    t = time.time()
    sgk = StratifiedGroupKFold(n_splits=10, shuffle=True, random_state=SEED_FOLDS)
    splits_c = list(sgk.split(X, y, region))
    p_c, ref_c, fold_c = run_folds(splits_c, X, y, RF_PRIMARY, SEED_MODEL)
    schemes["c_region_grouped_10fold"] = score(y, p_c, ref_c)
    schemes["c_region_grouped_10fold"]["fold_sizes"] = [int(len(te_)) for _, te_ in splits_c]
    schemes["c_region_grouped_10fold"]["fold_regions"] = [
        sorted(int(r) for r in np.unique(region[te_]))
        if len(np.unique(region[te_])) <= 12
        else int(len(np.unique(region[te_])))
        for _, te_ in splits_c
    ]
    add_preds("c", p_c)
    preds["fold_c"] = fold_c
    print(
        f"c done {time.time() - t:.0f}s: acc {schemes['c_region_grouped_10fold']['accuracy']:.3f}"
    )

    t = time.time()
    p_cal, _, _ = run_folds(splits_c, X, y, RF_PRIMARY, SEED_MODEL, groups=region, calibrate=True)
    schemes["c_region_grouped_10fold_isotonic"] = score(y, p_cal, ref_c)
    add_preds("c_isotonic", p_cal)
    print(f"c isotonic done {time.time() - t:.0f}s")

    t = time.time()
    p_c2, ref_c2, _ = run_folds(splits_c, X, y, RF_SECONDARY, 42)
    schemes["c_region_grouped_10fold_secondary_spec"] = score(y, p_c2, ref_c2)
    print(f"c secondary done {time.time() - t:.0f}s")
    results["schemes"] = schemes

    t = time.time()
    loro = []
    for r in regions:
        if r["n"] < MIN_LOCO:
            continue
        te_m = region == r["region"]
        p = fit_predict(RF_PRIMARY, SEED_MODEL, X[~te_m], y[~te_m], X[te_m])
        ref = np.tile(train_frequencies(y[~te_m]), (te_m.sum(), 1))
        entry = score(y[te_m], p, ref)
        entry.update(region=r["region"], name=r["name"])
        loro.append(entry)
        print(f"  loro region {r['region']} n={r['n']} acc {entry['accuracy']:.3f}")
    results["leave_one_region_out"] = loro
    print(f"d done {time.time() - t:.0f}s")

    results["runtime_seconds"] = time.time() - t0
    with open(args.out / "classifier_spatial_validation.json", "w") as f:
        json.dump(results, f, indent=1)
    preds.to_csv(
        args.out / "classifier_spatial_validation_predictions.csv", index=False, float_format="%.6g"
    )
    print(f"total {time.time() - t0:.0f}s; wrote files to {args.out}")


if __name__ == "__main__":
    main()
