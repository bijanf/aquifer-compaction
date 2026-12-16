"""Compare observed well trends (2000-2014) with the random-forest subsidence class and probability.

Inputs : well_trend_comparison_wells.csv.gz (from well_trend_comparison.py), predictor rasters,
         RF_probability_greater_1cm.tif. The classifier is refitted with the stored settings
         (300 trees, seed 42) to obtain the predicted class at the well pixels.
Outputs: well_classifier_check.json in --out.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from scipy import stats
from sklearn.ensemble import RandomForestClassifier

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from config import OUTPUT_DIR, PREDICTORS_DIR  # noqa: E402
from well_trend_comparison import (  # noqa: E402
    BOXES,
    DEFAULT_OUT,
    N_BOOT,
    SEED,
    in_box,
    jsonable,
    log,
)

PIXEL = 0.02
CLASSES = np.array([1, 5, 10])
RF_KWARGS = dict(
    n_estimators=300,
    max_depth=14,
    min_samples_split=7,
    class_weight="balanced",
    n_jobs=1,
    random_state=42,
)


def pixel_index(lat, lon):
    return np.floor((90.0 - lat) / PIXEL).astype(int), np.floor((lon + 180.0) / PIXEL).astype(int)


def read_valid(path: Path) -> np.ndarray:
    with rasterio.open(path) as src:
        arr = src.read(1).astype(np.float32)
        nd = src.nodata
    return np.where(arr == nd, np.nan, arr) if nd is not None else arr


def extract_tables(wells: pd.DataFrame):
    """Predictor values at training pixels and at well pixels in one pass over the rasters."""
    label = read_valid(PREDICTORS_DIR / "Subsidence.tif")
    tr_r, tr_c = np.where(np.isin(label, CLASSES))
    y = label[tr_r, tr_c].astype(int)
    wr, wc = pixel_index(wells["lat"].values, wells["lon"].values)
    well_label = label[wr, wc]
    del label
    names = [p.stem for p in sorted(PREDICTORS_DIR.glob("*.tif")) if p.stem != "Subsidence"]
    xt, xw = {}, {}
    for name in names:
        arr = read_valid(PREDICTORS_DIR / f"{name}.tif")
        xt[name], xw[name] = arr[tr_r, tr_c], arr[wr, wc]
        del arr
        log(f"read {name}")
    xt, xw = pd.DataFrame(xt), pd.DataFrame(xw)
    keep = ~xt.isna().any(axis=1).values
    return xt[keep].reset_index(drop=True), y[keep], xw, well_label


def stored_probability(wells: pd.DataFrame) -> np.ndarray:
    arr = read_valid(OUTPUT_DIR / "UQ" / "RF_probability_greater_1cm.tif")
    r, c = pixel_index(wells["lat"].values, wells["lon"].values)
    return arr[r, c]


def boot_rho(x, y, groups=None, n_boot=N_BOOT, seed=SEED):
    """Spearman correlation with a bootstrap interval; resamples groups when given, else points."""
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    if len(x) < 5:
        return dict(n=int(len(x)))
    rho = float(stats.spearmanr(x, y)[0])
    rng = np.random.default_rng(seed)
    draws = np.empty(n_boot)
    if groups is None:
        for b in range(n_boot):
            k = rng.integers(0, len(x), len(x))
            draws[b] = stats.spearmanr(x[k], y[k])[0]
        return dict(
            n=int(len(x)), rho=rho, ci95=[float(v) for v in np.nanpercentile(draws, [2.5, 97.5])]
        )
    g = np.asarray(groups)[ok]
    uniq, inv = np.unique(g, return_inverse=True)
    members = [np.where(inv == i)[0] for i in range(len(uniq))]
    for b in range(n_boot):
        pick = rng.integers(0, len(uniq), len(uniq))
        k = np.concatenate([members[i] for i in pick])
        draws[b] = stats.spearmanr(x[k], y[k])[0]
    return dict(
        n=int(len(x)),
        clusters=int(len(uniq)),
        rho=rho,
        ci95=[float(v) for v in np.nanpercentile(draws, [2.5, 97.5])],
    )


def by_class(w: pd.DataFrame, col: str) -> dict:
    out = {}
    for c in CLASSES:
        s = w.loc[w["pred_class"] == c, col]
        out[int(c)] = dict(
            n=int(len(s)),
            median=float(s.median()) if len(s) else None,
            q25=float(s.quantile(0.25)) if len(s) else None,
            q75=float(s.quantile(0.75)) if len(s) else None,
            share_decline_gt_0p1=float((s < -0.1).mean()) if len(s) else None,
            share_decline_gt_0p5=float((s < -0.5).mean()) if len(s) else None,
        )
    return out


def correlations(w: pd.DataFrame, prob_col: str) -> dict:
    cell = (
        w.groupby(["row", "col"])
        .agg(ts=("ts", "median"), p=(prob_col, "median"), n=("ts", "size"))
        .reset_index()
    )
    return dict(
        well_level_wells_resampled=boot_rho(w[prob_col].values, w["ts"].values),
        well_level_cells_resampled=boot_rho(
            w[prob_col].values, w["ts"].values, groups=w["row"].values * 1000 + w["col"].values
        ),
        cell_median_level=boot_rho(cell["p"].values, cell["ts"].values),
        n_cells=int(len(cell)),
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = ap.parse_args()
    t0 = time.time()
    wells = pd.read_csv(args.out / "well_trend_comparison_wells.csv.gz")
    X, y, xw, well_label = extract_tables(wells)
    log(f"training pixels {len(y):,}")
    clf = RandomForestClassifier(**RF_KWARGS).fit(X, y)
    valid = ~xw.isna().any(axis=1).values
    wells["pred_class"] = np.nan
    wells["p_refit"] = np.nan
    proba = clf.predict_proba(xw[valid])
    wells.loc[valid, "pred_class"] = clf.classes_[proba.argmax(1)]
    wells.loc[valid, "p_refit"] = proba[
        :, [list(clf.classes_).index(5), list(clf.classes_).index(10)]
    ].sum(1)
    wells["p_stored"] = stored_probability(wells)
    wells["on_training_pixel"] = np.isin(well_label, CLASSES)
    ok = wells["p_stored"].notna() & wells["p_refit"].notna()
    res = dict(
        wells=int(len(wells)),
        wells_with_all_predictors=int(valid.sum()),
        wells_with_stored_probability=int(wells["p_stored"].notna().sum()),
        wells_on_labelled_training_pixel=int(wells["on_training_pixel"].sum()),
        refit_vs_stored_probability=dict(
            n=int(ok.sum()),
            max_abs_difference=float(
                (wells.loc[ok, "p_refit"] - wells.loc[ok, "p_stored"]).abs().max()
            ),
            spearman=float(stats.spearmanr(wells.loc[ok, "p_refit"], wells.loc[ok, "p_stored"])[0]),
        ),
        training_class_counts={int(k): int(v) for k, v in zip(*np.unique(y, return_counts=True))},
    )
    w = wells[wells["pred_class"].notna() & wells["p_stored"].notna()]
    res["analysed_wells"] = int(len(w))
    res["by_predicted_class_ts_trend_m_yr"] = by_class(w, "ts")
    res["by_predicted_class_ols_trend_m_yr"] = by_class(w, "ols")
    res["probability_vs_trend_ts"] = correlations(w, "p_stored")
    res["share_with_probability_gt_0p5"] = float((w["p_stored"] > 0.5).mean())
    res["not_on_training_pixel"] = correlations(w[~w["on_training_pixel"]], "p_stored")
    res["boxes"] = {}
    for name, box in BOXES.items():
        m = in_box(w["lat"], w["lon"], box)
        if m.sum() >= 200:
            sub = w[m]
            res["boxes"][name] = dict(
                wells=int(m.sum()),
                correlation=correlations(sub, "p_stored"),
                by_class=by_class(sub, "ts"),
            )
        else:
            res["boxes"][name] = dict(wells=int(m.sum()))
    res["runtime_s"] = round(time.time() - t0)
    (args.out / "well_classifier_check.json").write_text(json.dumps(jsonable(res), indent=1))
    log("done")


if __name__ == "__main__":
    main()
