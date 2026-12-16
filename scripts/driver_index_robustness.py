"""Weight robustness of the four-driver composite index.

Reproduces the index on the 2 km grid, evaluates deterministic weighting
variants and 1,000 Dirichlet weight draws (10 km block means), and writes
driver_index_robustness.json.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import rasterio
from scipy.stats import kendalltau, rankdata

sys.path.insert(0, str(Path(__file__).resolve().parent))
import driver_index_lib as L  # noqa: E402


def read_at(path, rows, cols, nodata_below=-1.0):
    with rasterio.open(path) as s:
        a = s.read(1)
    v = a[rows, cols].astype(np.float32)
    del a
    v[(v < nodata_below) | ~np.isfinite(v)] = np.nan
    return v


def hot_sets(idx, valid, n_match):
    """Hotspot masks: fixed cut and top-n_match cells among valid cells."""
    fixed = valid & (idx >= L.HOT)
    v = idx[valid]
    thr = np.partition(v, v.size - n_match)[v.size - n_match]
    return fixed, valid & (idx >= thr)


def tau(a, b):
    ok = np.isfinite(a) & np.isfinite(b)
    return float(kendalltau(a[ok], b[ok])[0])


def group_summary(g, idx, hot, valid):
    mean, share, h, c = g.stats(idx, hot, valid)
    return dict(mean=mean, share=share, hot=h, n=c)


def compare(idx, base, rows_g, name, n_match_base):
    """Statistics of one variant against the baseline on common valid cells."""
    valid = np.isfinite(idx) & np.isfinite(base)
    nb = int((valid & (base >= L.HOT)).sum())
    bfix, bmat = hot_sets(base, valid, nb)
    xfix, xmat = hot_sets(idx, valid, nb)
    out = dict(n_valid=int(valid.sum()), n_hot_baseline=nb, n_hot_variant_fixed=int(xfix.sum()))
    for tag, b, x in (("fixed", bfix, xfix), ("matched", bmat, xmat)):
        inter = int((b & x).sum())
        out["jaccard_" + tag] = inter / max(int((b | x).sum()), 1)
        out["retained_" + tag] = inter / max(int(b.sum()), 1)
    out["hot_all_fixed_mask"] = xfix
    rb = rankdata(base[valid])
    rx = rankdata(idx[valid])
    out["spearman_all_cells"] = float(np.corrcoef(rb, rx)[0, 1])
    del rb, rx
    res = {}
    for gname, g in rows_g.items():
        sb = group_summary(g, base, bfix, valid)
        sx = group_summary(g, idx, xfix, valid)
        res[gname] = dict(
            mean_rank=ranks_list(sx["mean"]),
            share_rank=ranks_list(sx["share"]),
            tau_mean=tau(sb["mean"], sx["mean"]),
            tau_share=tau(sb["share"], sx["share"]),
            mean=sx["mean"].tolist(),
            share=sx["share"].tolist(),
            base_mean=sb["mean"].tolist(),
            base_share=sb["share"].tolist(),
        )
    out["groups"] = res
    return out


def ranks_list(v):
    return [
        None if not np.isfinite(r) else float(r) for r in L.ranks_desc(np.nan_to_num(v, nan=-9))
    ]


def block_means(comps, rows, cols, f=5, ncol=3600, min_cells=13):
    bid = (rows // f).astype(np.int64) * ncol + (cols // f)
    cnt = np.bincount(bid, minlength=300 * ncol * 5)
    keep = np.flatnonzero(cnt >= min_cells)
    lut = np.full(cnt.size, -1, dtype=np.int64)
    lut[keep] = np.arange(keep.size)
    pos = lut[bid]
    ok = pos >= 0
    X = np.zeros((4, keep.size))
    for k in range(4):
        X[k] = np.bincount(pos[ok], weights=comps[k][ok], minlength=keep.size) / cnt[keep]
    brow, bcol = keep // ncol, keep % ncol
    return X, brow, bcol


def dirichlet(X, groups, lab, base_w, n_draw, seed):
    rng = np.random.default_rng(seed)
    base = base_w @ X
    nb = int((base >= L.HOT).sum())
    nbm = np.full(base.size, True)
    bfix, bmat = hot_sets(base, nbm, nb)
    rb = rankdata(base)
    sb = {n: group_summary(g, base, bfix, nbm) for n, g in groups.items()}
    rec = {k: [] for k in ("jac_fixed", "ret_fixed", "jac_matched", "ret_matched", "spearman")}
    for n in groups:
        rec["tau_mean_" + n] = []
        rec["tau_share_" + n] = []
        rec["mean_rank_" + n] = []
        rec["share_rank_" + n] = []
    W = rng.dirichlet(np.ones(4), size=n_draw)
    for w in W:
        x = (w @ X).astype(np.float32)
        xfix, xmat = hot_sets(x, nbm, nb)
        for tag, b, h in (("fixed", bfix, xfix), ("matched", bmat, xmat)):
            inter = int((b & h).sum())
            rec["jac_" + tag].append(inter / max(int((b | h).sum()), 1))
            rec["ret_" + tag].append(inter / max(int(b.sum()), 1))
        rec["spearman"].append(float(np.corrcoef(rb, rankdata(x))[0, 1]))
        for n, g in groups.items():
            sx = group_summary(g, x, xfix, nbm)
            rec["tau_mean_" + n].append(tau(sb[n]["mean"], sx["mean"]))
            rec["tau_share_" + n].append(tau(sb[n]["share"], sx["share"]))
            rec["mean_rank_" + n].append(L.ranks_desc(sx["mean"]).tolist())
            rec["share_rank_" + n].append(L.ranks_desc(sx["share"]).tolist())
    return W, rec


def summarise(a):
    a = np.asarray(a, dtype=float)
    return dict(
        median=float(np.nanmedian(a)),
        p05=float(np.nanpercentile(a, 5)),
        p95=float(np.nanpercentile(a, 95)),
        min=float(np.nanmin(a)),
        max=float(np.nanmax(a)),
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(Path(__file__).resolve().parents[1] / "data" / "analysis"))
    ap.add_argument("--draws", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=20261216)
    ap.add_argument("--rebuild", action="store_true")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    cache = out / "_cache_driver_index"
    t0 = time.time()
    if a.rebuild or not (cache / "components.npy").exists():
        L.build_components(cache)
        print("components built", round(time.time() - t0), "s", flush=True)
    comps, rows, cols = L.load_components(cache)
    n = comps.shape[1]
    res = dict(
        n_land_cells=int(n),
        predictors=[p[0] for p in L.PREDICTORS],
        component_names=L.NAMES,
        hotspot_cut=L.HOT,
        seed=a.seed,
    )
    vw = L.variant_weights()
    base = L.combine(comps, *vw["baseline"])
    uq = L.OUTPUT_DIR / "UQ"
    stored = read_at(uq / "ICWHI_P.tif", rows, cols, -1.0)
    res["reproduction"] = dict(
        max_abs_diff=float(np.nanmax(np.abs(base - stored))),
        n_nan_stored=int(np.isnan(stored).sum()),
        n_hot_rebuilt=int((base >= L.HOT).sum()),
        n_hot_stored=int((stored >= L.HOT).sum()),
    )
    del stored
    lon, lat = L.cell_lonlat(rows, cols)
    lab = L.region_labels(lon, lat)
    groups = dict(basins=L.basin_groups(lon, lat), regions=L.region_groups(lab))
    allv = np.ones(n, dtype=bool)
    hot = base >= L.HOT
    res["weights"] = dict(zip(L.NAMES, vw["baseline"][0].tolist()))
    res["normalisation"] = (
        "percentile rank (rank-0.5)/N over land cells valid in all four rasters; aridity as 1-rank"
    )
    bs = {}
    for gname, g in groups.items():
        s = group_summary(g, base, hot, allv)
        tot_hot, tot_mass = float(hot.sum()), float(base.sum(dtype=np.float64))
        mass, _ = g.sums(base, allv)
        bs[gname] = [
            dict(
                name=g.names[i],
                n_cells=int(s["n"][i]),
                mean_index=float(s["mean"][i]),
                n_hot=int(s["hot"][i]),
                hot_share_of_cells=float(s["share"][i]),
                share_of_global_hot=float(s["hot"][i] / tot_hot),
                share_of_global_index_mass=float(mass[i] / tot_mass),
            )
            for i in range(g.n)
        ]
    res["baseline"] = dict(n_hot=int(hot.sum()), by=bs)
    del lon, lat

    vres = {}
    for name, (w, rs) in vw.items():
        if name == "baseline":
            continue
        idx = L.combine(comps, w, rs)
        vres[name] = compare(idx, base, groups, name, int(hot.sum()))
        vres[name]["weights"] = w.tolist()
        vres[name]["river_sign"] = rs
        vres[name].pop("hot_all_fixed_mask")
        print(name, round(vres[name]["jaccard_fixed"], 3), round(time.time() - t0), "s", flush=True)
    shap = read_at(uq / "WHI_SHAP.tif", rows, cols, -1.0)
    vres["shap_weights_stored"] = compare(shap, base, groups, "shap", int(hot.sum()))
    vres["shap_weights_stored"]["note"] = (
        "stored raster with confining-layer thickness in place of river distance; common valid cells only"
    )
    vres["shap_weights_stored"].pop("hot_all_fixed_mask")
    del shap
    res["variants"] = vres
    res["note_drop_river"] = (
        "removing the river term with renormalised weights is variant drop_river_distance (e)"
    )

    X, brow, bcol = block_means(comps, rows, cols)
    blon, blat = L.cell_lonlat(brow, bcol, res=0.1)
    blab = L.region_labels(blon, blat)
    g10 = dict(basins=L.basin_groups(blon, blat), regions=L.region_groups(blab))
    bw = vw["baseline"][0]
    b10 = bw @ X
    hot10 = b10 >= L.HOT
    v10 = np.ones(b10.size, dtype=bool)
    chk = {}
    for i, nm in enumerate(g10["basins"].names):
        s10 = group_summary(g10["basins"], b10, hot10, v10)["share"][i]
        chk[nm] = dict(
            share_2km=bs["basins"][i]["hot_share_of_cells"],
            share_10km=float(s10),
            n_cells_10km=int((g10["basins"].grp == i).sum()),
        )
    nb2 = int(hot.sum()) / n
    thr10 = np.partition(b10, int(b10.size * (1 - nb2)))[int(b10.size * (1 - nb2))]
    m10 = b10 >= thr10
    s10m = group_summary(g10["basins"], b10, m10, v10)["share"]
    for i, nm in enumerate(g10["basins"].names):
        chk[nm]["share_10km_matched_count"] = float(s10m[i])
    eq10 = compare(
        np.float32(0.25) * X.sum(0).astype(np.float32),
        b10.astype(np.float32),
        g10,
        "eq10",
        int(hot10.sum()),
    )
    res["grid_10km_check"] = dict(
        n_cells_10km=int(b10.size),
        n_hot_10km_fixed=int(hot10.sum()),
        hot_fraction_2km=nb2,
        hot_fraction_10km_fixed=float(hot10.mean()),
        by_basin=chk,
        equal_weights_jaccard_fixed_10km=eq10["jaccard_fixed"],
        equal_weights_jaccard_matched_10km=eq10["jaccard_matched"],
        equal_weights_spearman_10km=eq10["spearman_all_cells"],
    )
    W, rec = dirichlet(X, g10, blab, bw, a.draws, a.seed)
    dres = dict(
        n_draws=a.draws,
        grid="10 km block means",
        weight_mean=W.mean(0).tolist(),
        weight_min=W.min(0).tolist(),
        weight_max=W.max(0).tolist(),
    )
    for k in ("jac_fixed", "ret_fixed", "jac_matched", "ret_matched", "spearman"):
        dres[k] = summarise(rec[k])
    for gname, g in g10.items():
        d = {}
        d["tau_mean"] = summarise(rec["tau_mean_" + gname])
        d["tau_share"] = summarise(rec["tau_share_" + gname])
        for metric in ("mean", "share"):
            R = np.array(rec[metric + "_rank_" + gname])
            d[metric + "_rank"] = {
                nm: dict(
                    median=float(np.median(R[:, i])),
                    p05=float(np.percentile(R[:, i], 5)),
                    p95=float(np.percentile(R[:, i], 95)),
                    min=float(R[:, i].min()),
                    max=float(R[:, i].max()),
                    frac_top5=float((R[:, i] <= 5).mean()),
                )
                for i, nm in enumerate(g.names)
            }
        dres[gname] = d
    res["dirichlet"] = dres
    res["runtime_s"] = round(time.time() - t0)
    (out / "driver_index_robustness.json").write_text(json.dumps(res, indent=1))
    print("done", res["runtime_s"], "s")


if __name__ == "__main__":
    main()
