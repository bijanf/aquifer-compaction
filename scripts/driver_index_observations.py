"""Compare the composite driver index with InSAR, GRACE and well observations.

Uses block bootstrap intervals; adds an "observations" section to
driver_index_robustness.json. Requires the component cache written by
driver_index_robustness.py. The 2 km Iran file is stored at one tenth of the
native rate and is multiplied by 10 to give cm/yr.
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
from rasterio.windows import Window
from scipy.stats import rankdata

sys.path.insert(0, str(Path(__file__).resolve().parent))
import driver_index_lib as L  # noqa: E402

CACHE_ROOT = L.OUTPUT_DIR
DATA = Path(L.PREDICTORS_DIR).parent
INSAR = {
    "California": (DATA / "public_insar_CA/Subsidence_CA_continuous.tif", -9999.0),
    "Iran": (DATA / "public_insar_IR/Subsidence_IR_continuous.tif", -9999.0),
    "Coachella": (
        DATA / "public_insar_US_sites/coachella/Subsidence_coachella_continuous.tif",
        -9999.0,
    ),
}
UQ = L.OUTPUT_DIR / "UQ"
SCALE = {"Iran": 10.0}


def read_window(path, r0, c0, h, w, nodata):
    with rasterio.open(path) as s:
        a = s.read(1, window=Window(c0, r0, w, h)).astype(np.float32)
    a[~np.isfinite(a) | (a == nodata) | (a < -1e6)] = np.nan
    return a


def metrics(obs, sc):
    """Spearman, AUC for obs>1, and top-decile/quintile hit rates for obs>1, obs>5."""
    rx, ry = rankdata(sc), rankdata(obs)
    out = {"spearman": float(np.corrcoef(rx, ry)[0, 1])}
    pos = obs > 1
    n1, n0 = int(pos.sum()), int((~pos).sum())
    out["auc_gt1"] = float((rx[pos].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)) if n1 and n0 else np.nan
    for top in (0.10, 0.20):
        k = int(np.floor(sc.size * (1 - top)))
        thr = np.partition(sc, k)[k]
        sel = sc >= thr
        for t in (1, 5):
            p = obs > t
            out[f"hit_top{int(top * 100)}_gt{t}"] = float(sel[p].mean()) if p.any() else np.nan
    return out


def boot(obs, sc, block, draws, rng):
    """Block bootstrap of metrics; returns {name: [p2.5, p97.5]}."""
    ub, inv = np.unique(block, return_inverse=True)
    members = [np.flatnonzero(inv == i) for i in range(ub.size)]
    keys, vals = None, []
    for _ in range(draws):
        pick = rng.integers(0, ub.size, ub.size)
        ix = np.concatenate([members[i] for i in pick])
        vals.append(metrics(obs[ix], sc[ix]))
    keys = vals[0].keys()
    return {
        k: [
            float(np.nanpercentile([v[k] for v in vals], 2.5)),
            float(np.nanpercentile([v[k] for v in vals], 97.5)),
        ]
        for k in keys
    }


def evaluate(obs, scores, block, draws, seed):
    res = {}
    for name, sc in scores.items():
        ok = np.isfinite(obs) & np.isfinite(sc)
        o, s, b = obs[ok], sc[ok], block[ok]
        m = metrics(o, s)
        m.update(n_pixels=int(ok.sum()), n_gt1=int((o > 1).sum()), n_gt5=int((o > 5).sum()))
        m["ci95"] = boot(o, s, b, draws, np.random.default_rng(seed)) if o.size > 20 else None
        res[name] = m
    return res


def load_scores(comps, sel, r0, c0, h, w, rows, cols):
    """Score arrays on a window for all index variants and benchmarks."""
    pos = (rows[sel].astype(np.int64) - r0) * w + (cols[sel].astype(np.int64) - c0)
    sub = comps[:, sel]
    sc = {}
    for name, (wt, rs) in L.variant_weights().items():
        a = np.full(h * w, np.nan, dtype=np.float32)
        a[pos] = L.combine(sub, wt, rs)
        sc[name] = a
    a = np.full(h * w, np.nan, dtype=np.float32)
    a[pos] = sub[0]
    sc["single_net_abstraction"] = a
    shap = read_window(UQ / "WHI_SHAP.tif", r0, c0, h, w, -9999.0).ravel()
    sc["shap_weights_stored"] = shap
    rf = read_window(UQ / "RF_probability_greater_1cm.tif", r0, c0, h, w, -9999.0).ravel()
    sc["classifier_probability_gt1"] = rf
    return sc


def insar_section(comps, rows, cols, draws, seed):
    res = {}
    for name, (path, nd) in INSAR.items():
        with rasterio.open(path) as s:
            b, res_ = s.bounds, s.res[0]
            h, w = s.shape
        c0, r0 = int(round((b.left + 180) / res_)), int(round((90 - b.top) / res_))
        with rasterio.open(path) as s:
            obs = s.read(1).astype(np.float32)
        obs[~np.isfinite(obs) | (obs == nd)] = np.nan
        obs *= SCALE.get(name, 1.0)
        sel = np.flatnonzero((rows >= r0) & (rows < r0 + h) & (cols >= c0) & (cols < c0 + w))
        sc = load_scores(comps, sel, r0, c0, h, w, rows, cols)
        ii, jj = np.divmod(np.arange(h * w), w)
        block = ((r0 + ii) // 25).astype(np.int64) * 1000 + (c0 + jj) // 25
        res[name] = evaluate(obs.ravel(), sc, block, draws, seed)
        res[name]["n_insar_pixels"] = int(np.isfinite(obs).sum())
        print("insar", name, round(time.time()), flush=True)
    return res


def coarse_means(vec, cid, ncell, min_cells):
    s = np.bincount(cid, weights=vec, minlength=ncell)
    c = np.bincount(cid, minlength=ncell)
    with np.errstate(invalid="ignore", divide="ignore"):
        m = s / c
    m[c < min_cells] = np.nan
    return m


def grace_section(comps, rows, cols, draws, seed, min_cells=156):
    with rasterio.open(L.OUTPUT_DIR / "grace/grace_trend_2002_2019.tif") as s:
        tr = s.read(1).astype(np.float64)
        tr[tr < -9000] = np.nan
    nr, nc = tr.shape
    cid = (rows // 25).astype(np.int64) * nc + cols // 25
    clat = 90 - (np.arange(nr) + 0.5) * 0.5
    clon = -180 + (np.arange(nc) + 0.5) * 0.5
    LON, LAT = np.meshgrid(clon, clat)
    inb = np.zeros(tr.shape, dtype=bool)
    for _, x0, x1, y0, y1 in L.BASINS:
        inb |= (LON >= x0) & (LON <= x1) & (LAT >= y0) & (LAT <= y1)
    block = ((np.arange(nr)[:, None] // 10) * 1000 + np.arange(nc)[None, :] // 10) * np.ones(
        tr.shape, int
    )
    y = tr.ravel()
    out = {"min_fine_cells_per_coarse_cell": min_cells}
    sets = {"all_land_cells": np.ones(y.size, bool), "basin_cells": inb.ravel()}
    vars_ = {k: L.combine(comps, *v) for k, v in L.variant_weights().items()}
    vars_["single_net_abstraction"] = comps[0]
    for sname, mask in sets.items():
        out[sname] = {}
        for vn, vec in vars_.items():
            x = coarse_means(vec, cid, y.size, min_cells)
            ok = np.isfinite(x) & np.isfinite(y) & mask
            m = {
                "n_cells": int(ok.sum()),
                "spearman_index_vs_trend": float(
                    np.corrcoef(rankdata(x[ok]), rankdata(y[ok]))[0, 1]
                ),
            }
            if vn in ("baseline", "equal_weights", "river_inverted", "single_net_abstraction"):
                m["ci95"] = bootsp(x[ok], y[ok], block.ravel()[ok], draws, seed)
            out[sname][vn] = m
        print("grace", sname, flush=True)
    return out, vars_["baseline"], cid, y.size


def bootsp(x, y, block, draws, seed):
    rng = np.random.default_rng(seed)
    ub, inv = np.unique(block, return_inverse=True)
    members = [np.flatnonzero(inv == i) for i in range(ub.size)]
    vals = []
    for _ in range(draws):
        ix = np.concatenate([members[i] for i in rng.integers(0, ub.size, ub.size)])
        vals.append(np.corrcoef(rankdata(x[ix]), rankdata(y[ix]))[0, 1])
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]


def wells_section(base, cid, ncell, draws, seed, min_cells=156, y0=2000, y1=2014, min_years=8):
    t = pd.read_csv(DATA / "public_ggmn/AnnualDepthToGroundwater.csv")
    t = t[(t.IntegerYear >= y0) & (t.IntegerYear <= y1)]
    g = t.groupby("StnID")
    n = g.size()
    keep = n[n >= min_years].index
    t = t[t.StnID.isin(keep)].copy()
    t["x"] = t.IntegerYear - 2007
    t["xy"], t["xx"] = t.x * t.DepthToWater_m, t.x * t.x
    s = t.groupby("StnID").agg(
        n=("x", "size"),
        sx=("x", "sum"),
        sy=("DepthToWater_m", "sum"),
        sxy=("xy", "sum"),
        sxx=("xx", "sum"),
        lat=("Lat", "first"),
        lon=("Lon", "first"),
    )
    s["slope"] = (s.n * s.sxy - s.sx * s.sy) / (s.n * s.sxx - s.sx**2)
    nr, nc = 360, 720
    s["row"] = np.clip(((90 - s.lat) / 0.5).astype(int), 0, nr - 1)
    s["col"] = np.clip(((s.lon + 180) / 0.5).astype(int), 0, nc - 1)
    s["cell"] = s.row * nc + s.col
    cm = s.groupby("cell").slope.agg(["median", "size"])
    idx = coarse_means(base, cid, ncell, min_cells)
    out = {
        "n_wells": int(len(s)),
        "window": [y0, y1],
        "min_years": min_years,
        "sign_convention": "positive slope = depth to water increasing (declining level)",
    }
    for minw in (1, 3):
        c = cm[cm["size"] >= minw]
        x = idx[c.index.values]
        ok = np.isfinite(x)
        yv = c["median"].values[ok]
        blk = ((c.index.values // nc) // 10 * 1000 + (c.index.values % nc) // 10)[ok]
        out[f"min_wells_per_cell_{minw}"] = dict(
            n_cells=int(ok.sum()),
            spearman_index_vs_depth_trend=float(np.corrcoef(rankdata(x[ok]), rankdata(yv))[0, 1]),
            ci95=bootsp(x[ok], yv, blk, draws, seed) if ok.sum() > 20 else None,
        )
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(Path(__file__).resolve().parents[1] / "data" / "analysis"))
    ap.add_argument("--draws", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=20261216)
    a = ap.parse_args()
    out = Path(a.out)
    comps, rows, cols = L.load_components(out / "_cache_driver_index")
    t0 = time.time()
    obs = {
        "seed": a.seed,
        "bootstrap_draws": a.draws,
        "insar_block_deg": 0.5,
        "grace_wells_block_deg": 5.0,
    }
    obs["insar"] = insar_section(comps, rows, cols, a.draws, a.seed)
    obs["grace"], base, cid, ncell = grace_section(comps, rows, cols, a.draws, a.seed)
    obs["wells"] = wells_section(base, cid, ncell, a.draws, a.seed)
    obs["runtime_s"] = round(time.time() - t0)
    p = out / "driver_index_robustness.json"
    d = json.loads(p.read_text()) if p.exists() else {}
    d["observations"] = obs
    p.write_text(json.dumps(d, indent=1))
    print("done", obs["runtime_s"], "s")


if __name__ == "__main__":
    main()
