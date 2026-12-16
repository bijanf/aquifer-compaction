"""SHAP-based Water Hazard Index and its comparison with the Gini-based index of
compute_icwhi_p.py. Weights are the global TreeSHAP mean|SHAP| values of the canonical
random forest (300 trees, depth 14, min_samples_split 7, balanced, seed 42); the
percentile-rank, land mask and inversion are those of the Gini index, and two predictor
sets are used (top four, and the cumulative-80% set).
Outputs: model_output/UQ/{WHI_SHAP.tif, WHI_SHAP_cum80.tif}, figures/shap_whi_summary.json
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import rasterio

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))

import shap  # noqa: E402

# Reuse the EXACT Gini-WHI machinery so the two indices differ only in weights.
from compute_icwhi_p import (  # noqa: E402
    BASINS,
    _bbox_slice,
    _categorise,
    _load_masked,
    _percentile_rank,
)
from compute_icwhi_p import (
    PREDICTORS as GINI_PREDICTORS,  # [(filename, gini, invert), ...]
)
from config import PREDICTORS_DIR  # noqa: E402
from explain_rf_surrogate import (  # noqa: E402
    RANDOM_STATE,
    load_training_table,
    train_rf,
)

UQ_DIR = REPO / "model_output" / "UQ"
SI_DIR = REPO / "figures"
UQ_DIR.mkdir(parents=True, exist_ok=True)
SI_DIR.mkdir(parents=True, exist_ok=True)

GINI_TIF = UQ_DIR / "ICWHI_P.tif"

HIGH_CLASS = 10  # >5 cm/yr subsidence = highest-hazard class
N_SHAP_SAMPLE = 4000  # rows for TreeSHAP (tree_path_dependent, exact per row)
CUM_TARGET = 0.80  # cumulative mean|SHAP| target


def _stem(fn: str) -> str:
    return fn[:-4] if fn.endswith(".tif") else fn


# The four Gini-WHI predictors and their hardcoded directions, by stem.
GINI_STEMS = {_stem(fn): (gini, inv) for fn, gini, inv in GINI_PREDICTORS}


def compute_shap_importance(rf, X_sample):
    """Return (abs_mean[f], shap_high[n,f]) for the trained multiclass RF."""
    explainer = shap.TreeExplainer(rf)  # tree_path_dependent (exact, no background)
    sv = explainer.shap_values(X_sample, check_additivity=False)
    classes = list(rf.classes_)
    hi = classes.index(HIGH_CLASS)
    if isinstance(sv, list):
        # list of K arrays, each (n_samples, n_features)
        stack = np.stack([np.abs(s) for s in sv], axis=0)  # (K, n, f)
        abs_mean = stack.mean(axis=(0, 1))  # (f,)
        shap_high = np.asarray(sv[hi])  # (n, f)
    else:
        sv = np.asarray(sv)  # (n, f, K)
        abs_mean = np.abs(sv).mean(axis=(0, 2))  # (f,)
        shap_high = sv[:, :, hi]  # (n, f)
    return abs_mean.astype(np.float64), shap_high.astype(np.float64)


def direction_from_shap(feat_values, shap_high_col):
    """Sign of corr(feature value, SHAP contribution to the high-hazard class).

    >= 0  -> higher value raises hazard  -> use percentile directly.
    <  0  -> higher value lowers hazard  -> invert (1 - percentile).
    Returns (corr, invert_bool).
    """
    fv = np.asarray(feat_values, dtype=np.float64)
    sh = np.asarray(shap_high_col, dtype=np.float64)
    ok = np.isfinite(fv) & np.isfinite(sh)
    if ok.sum() < 10 or np.std(fv[ok]) < 1e-12 or np.std(sh[ok]) < 1e-12:
        return 0.0, False
    c = float(np.corrcoef(fv[ok], sh[ok])[0, 1])
    return c, (c < 0.0)


def build_whi(selected, weights, directions, ref_shape):
    """Build a WHI raster from the given predictor stems/weights/directions.

    selected     : list of predictor stems
    weights      : np.array, same length, sums to 1
    directions   : dict stem -> invert(bool)
    Returns (whi[H,W] float32 with NaN off-land, land_mask).

    Memory-frugal: never holds more than one full raster at a time. Pass 1
    builds the common-valid land mask; pass 2 accumulates the weighted
    percentile ranks in place. This matters because the cumulative-80% set can pull in many
    predictors, and each full 2 km raster is ~1 GB.
    """
    # Pass 1: land mask = all selected predictors finite.
    land_mask = np.ones(ref_shape, dtype=bool)
    for stem in selected:
        arr, _ = _load_masked(Path(PREDICTORS_DIR) / f"{stem}.tif")
        if arr.shape != ref_shape:
            raise RuntimeError(f"{stem} shape {arr.shape} != {ref_shape}")
        land_mask &= np.isfinite(arr)
        del arr
    # Pass 2: accumulate weighted percentile ranks one predictor at a time.
    acc = np.zeros(ref_shape, dtype=np.float32)
    for stem, wgt in zip(selected, weights):
        arr, _ = _load_masked(Path(PREDICTORS_DIR) / f"{stem}.tif")
        r = _percentile_rank(arr, land_mask)
        del arr
        if directions[stem]:
            r = np.where(np.isfinite(r), 1.0 - r, np.nan).astype(np.float32)
        acc[land_mask] += np.float32(wgt) * r[land_mask]
        del r
    whi = np.full(ref_shape, np.nan, dtype=np.float32)
    whi[land_mask] = acc[land_mask]
    return whi, land_mask


def write_raster(whi, profile_ref, out_path):
    prof = dict(profile_ref)
    prof.update(dtype="float32", count=1, nodata=-9999.0, compress="lzw", tiled=False)
    for k in ("blockxsize", "blockysize"):
        prof.pop(k, None)
    out = np.where(np.isfinite(whi), whi, -9999.0).astype(np.float32)
    with rasterio.open(out_path, "w", **prof) as dst:
        dst.write(out, 1)


def compare_maps(whi_shap, gini_arr):
    """Cell-by-cell comparison on cells valid in BOTH maps."""
    common = np.isfinite(whi_shap) & np.isfinite(gini_arr)
    n = int(common.sum())
    a = whi_shap[common].astype(np.float64)
    b = gini_arr[common].astype(np.float64)
    pearson = float(np.corrcoef(a, b)[0, 1])

    # Spearman on a capped random sample (full rank of 30M+ is unnecessary).
    rng = np.random.RandomState(RANDOM_STATE)
    m = min(500_000, n)
    idx = rng.choice(n, m, replace=False)
    from scipy.stats import spearmanr

    spearman = float(spearmanr(a[idx], b[idx]).statistic)

    a_hot = a >= 0.75
    b_hot = b >= 0.75
    inter = int((a_hot & b_hot).sum())
    union = int((a_hot | b_hot).sum())
    jaccard = float(inter / union) if union else float("nan")
    overlap_of_gini = float(inter / int(b_hot.sum())) if b_hot.sum() else float("nan")

    cat_a = np.clip(np.digitize(a, [0.25, 0.50, 0.75]), 0, 3)
    cat_b = np.clip(np.digitize(b, [0.25, 0.50, 0.75]), 0, 3)
    cat_agree = float((cat_a == cat_b).mean())

    return dict(
        n_common=n,
        pearson_r=pearson,
        spearman_r=spearman,
        gini_hotspot_n=int(b_hot.sum()),
        shap_hotspot_n=int(a_hot.sum()),
        hotspot_intersection=inter,
        hotspot_union=union,
        hotspot_jaccard=jaccard,
        hotspot_overlap_frac_of_gini=overlap_of_gini,
        category_agreement=cat_agree,
    )


def main():
    print("[shap-whi] loading global training table from", PREDICTORS_DIR)
    X, y, _ = load_training_table(Path(PREDICTORS_DIR))
    feature_names = list(X.columns)
    print(f"[shap-whi] {len(X):,} pixels x {len(feature_names)} predictors")

    print("[shap-whi] training canonical RF (300 trees, depth 14, seed 42)")
    rf = train_rf(X, y)

    # Sanity: the RF Gini importances should reproduce the published WHI weights.
    gini_imp = {f: float(g) for f, g in zip(feature_names, rf.feature_importances_)}
    print("[shap-whi] RF Gini importances for the four published WHI predictors:")
    for stem in GINI_STEMS:
        print(f"    {stem:<40s} gini={gini_imp.get(stem, float('nan')):.4f}")

    # TreeSHAP on a representative sample
    rng = np.random.RandomState(RANDOM_STATE)
    m = min(N_SHAP_SAMPLE, len(X))
    sidx = rng.choice(len(X), m, replace=False)
    X_shap = X.iloc[sidx].reset_index(drop=True)
    print(f"[shap-whi] TreeSHAP on {m:,} sampled pixels")
    abs_mean, shap_high = compute_shap_importance(rf, X_shap)

    # Per-feature direction (data-driven) and ranking.
    ranking = []
    for j, f in enumerate(feature_names):
        corr, invert = direction_from_shap(X_shap.iloc[:, j].values, shap_high[:, j])
        ranking.append(
            dict(
                feature=f,
                mean_abs_shap=float(abs_mean[j]),
                shap_high_corr=corr,
                invert=bool(invert),
                gini=gini_imp.get(f, float("nan")),
                is_gini_whi_predictor=(f in GINI_STEMS),
            )
        )
    ranking.sort(key=lambda d: d["mean_abs_shap"], reverse=True)
    total_shap = sum(d["mean_abs_shap"] for d in ranking)
    cum = 0.0
    for d in ranking:
        d["shap_frac"] = d["mean_abs_shap"] / total_shap
        cum += d["shap_frac"]
        d["cum_frac"] = cum

    print("[shap-whi] global mean|SHAP| ranking:")
    for r, d in enumerate(ranking, 1):
        print(
            f"  {r:2d}. {d['feature']:<40s} |SHAP|={d['mean_abs_shap']:.4f} "
            f"frac={d['shap_frac']:.3f} cum={d['cum_frac']:.3f} "
            f"invert={d['invert']} gini={d['gini']:.4f}"
        )

    # Top-4 by mean|SHAP|
    topA = ranking[:4]
    selA = [d["feature"] for d in topA]
    wA = np.array([d["mean_abs_shap"] for d in topA], dtype=np.float64)
    wA = wA / wA.sum()
    dirA = {d["feature"]: d["invert"] for d in topA}
    same_as_gini = set(selA) == set(GINI_STEMS.keys())
    print(f"[shap-whi] top-4 set: {selA}")
    print(f"           weights: {[round(float(x), 4) for x in wA]}")
    print(f"           identical to the Gini four? {same_as_gini}")

    # Cumulative >= 80% of mean|SHAP|
    selB, wB_raw, dirB = [], [], {}
    for d in ranking:
        selB.append(d["feature"])
        wB_raw.append(d["mean_abs_shap"])
        dirB[d["feature"]] = d["invert"]
        if d["cum_frac"] >= CUM_TARGET:
            break
    wB = np.array(wB_raw, dtype=np.float64)
    wB = wB / wB.sum()
    print(
        f"[shap-whi] cumulative-80% set: {len(selB)} predictors reach {CUM_TARGET:.0%} "
        f"cumulative mean|SHAP|: {selB}"
    )

    # Persist the ranking + selections now, before the heavy raster build, so
    # the (expensive) SHAP results survive even if a later stage is interrupted.
    partial = dict(
        rf_hyperparams=dict(
            n_estimators=300,
            max_depth=14,
            min_samples_split=7,
            class_weight="balanced",
            random_state=RANDOM_STATE,
        ),
        n_shap_sample=int(m),
        n_features=len(feature_names),
        gini_whi_predictors=list(GINI_STEMS.keys()),
        ranking=ranking,
        option_A_top4=dict(
            predictors=selA,
            weights=[float(x) for x in wA],
            directions={k: bool(v) for k, v in dirA.items()},
            identical_to_gini_four=bool(same_as_gini),
        ),
        option_B_cum80=dict(
            n_predictors=len(selB),
            predictors=selB,
            weights=[float(x) for x in wB],
            cumulative_target=CUM_TARGET,
        ),
    )
    (SI_DIR / "shap_whi_summary.json").write_text(json.dumps(partial, indent=2))
    print("[shap-whi] wrote partial ranking JSON")

    # Free the training-stage objects (multi-GB) before loading full rasters.
    del X, X_shap, shap_high, rf
    import gc

    gc.collect()

    # Reference grid / profile from the first predictor
    _, profile_ref = _load_masked(Path(PREDICTORS_DIR) / f"{selA[0]}.tif")
    ref_shape = (profile_ref["height"], profile_ref["width"])

    # Build SHAP-WHI rasters
    print("[shap-whi] building SHAP-WHI (top-4)")
    whiA, _ = build_whi(selA, wA, dirA, ref_shape)
    write_raster(whiA, profile_ref, UQ_DIR / "WHI_SHAP.tif")
    print(f"  wrote {(UQ_DIR / 'WHI_SHAP.tif').relative_to(REPO)}")

    print("[shap-whi] building SHAP-WHI (cumulative-80%)")
    whiB, _ = build_whi(selB, wB, dirB, ref_shape)
    write_raster(whiB, profile_ref, UQ_DIR / "WHI_SHAP_cum80.tif")
    print(f"  wrote {(UQ_DIR / 'WHI_SHAP_cum80.tif').relative_to(REPO)}")

    # Compare with the Gini-WHI
    if not GINI_TIF.exists():
        raise FileNotFoundError(f"{GINI_TIF} missing -- run compute_icwhi_p.py first.")
    with rasterio.open(GINI_TIF) as src:
        gini_arr = src.read(1).astype(np.float32)
        nd = src.nodata
    if nd is not None:
        gini_arr = np.where(gini_arr == nd, np.nan, gini_arr)

    print("[shap-whi] comparing SHAP-WHI vs Gini-WHI")
    cmpA = compare_maps(whiA, gini_arr)
    cmpB = compare_maps(whiB, gini_arr)
    print(
        f"  top-4 set: r_pearson={cmpA['pearson_r']:.3f} "
        f"r_spearman={cmpA['spearman_r']:.3f} "
        f"hotspot_overlap_of_gini={cmpA['hotspot_overlap_frac_of_gini']:.3f} "
        f"jaccard={cmpA['hotspot_jaccard']:.3f}"
    )
    print(
        f"  cumulative-80% set: r_pearson={cmpB['pearson_r']:.3f} "
        f"r_spearman={cmpB['spearman_r']:.3f} "
        f"hotspot_overlap_of_gini={cmpB['hotspot_overlap_frac_of_gini']:.3f} "
        f"jaccard={cmpB['hotspot_jaccard']:.3f}"
    )

    # Per-basin SHAP-WHI (top-4) means, mirroring the Gini-WHI diagnostics.
    transform = profile_ref["transform"]
    catA = _categorise(whiA)
    basin_out = {}
    for name, lo, la, loM, laM in BASINS:
        rs, cs = _bbox_slice(transform, ref_shape, lo, la, loM, laM)
        vals = whiA[rs, cs]
        finite = np.isfinite(vals)
        if not finite.any():
            continue
        basin_out[name] = dict(
            mean=float(np.nanmean(vals)),
            critical_fraction=float(((catA[rs, cs] == 4) & finite).sum() / finite.sum()),
            n_land=int(finite.sum()),
        )

    summary = dict(
        method=(
            "SHAP-WHI: percentile-rank, land-mask and inversion identical to the "
            "Gini-WHI (compute_icwhi_p.py); only weights and predictor set differ. "
            "Weights = normalized global mean|SHAP| (TreeSHAP, tree_path_dependent) "
            "over a stratified random sample of training pixels. Per-predictor "
            "direction set by the sign of corr(value, SHAP contribution to the "
            ">5 cm/yr class): negative -> inverted (1 - percentile)."
        ),
        rf_hyperparams=dict(
            n_estimators=300,
            max_depth=14,
            min_samples_split=7,
            class_weight="balanced",
            random_state=RANDOM_STATE,
        ),
        n_shap_sample=int(m),
        n_features=len(feature_names),
        gini_whi_predictors=list(GINI_STEMS.keys()),
        ranking=ranking,
        option_A_top4=dict(
            predictors=selA,
            weights=[float(x) for x in wA],
            directions={k: bool(v) for k, v in dirA.items()},
            identical_to_gini_four=bool(same_as_gini),
            comparison=cmpA,
        ),
        option_B_cum80=dict(
            n_predictors=len(selB),
            predictors=selB,
            weights=[float(x) for x in wB],
            cumulative_target=CUM_TARGET,
            comparison=cmpB,
        ),
        basins_shap_whi_optA=basin_out,
    )
    out_json = SI_DIR / "shap_whi_summary.json"
    out_json.write_text(json.dumps(summary, indent=2))
    print(f"[shap-whi] wrote {out_json.relative_to(REPO)}")


if __name__ == "__main__":
    main()
