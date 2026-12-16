"""Water Hazard Index weighting and direction sensitivity. Rebuilds the four-predictor
index from the predictor rasters with the percentile-rank convention of
compute_icwhi_p.py, checks it against the stored raster and computes variants: equal
weights, inverted river-distance term and the SHAP-weighted index.
Output: model_output/diagnostics/whi_variants.json
"""

from __future__ import annotations

import gc
import json
import sys
from pathlib import Path

import numpy as np
import rasterio
import xarray as xr

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from config import PREDICTORS_DIR  # noqa: E402
from scripts.compute_icwhi_p import PREDICTORS, _load_masked  # noqa: E402

OUT = REPO / "model_output" / "diagnostics"
OUT.mkdir(parents=True, exist_ok=True)
UQ = REPO / "model_output/UQ"

# pass 1: land mask (all four predictors finite)
land = None
for fn, _, _ in PREDICTORS:
    a, prof = _load_masked(Path(PREDICTORS_DIR) / fn)
    m = np.isfinite(a)
    land = m if land is None else (land & m)
    del a
    gc.collect()
n_land = int(land.sum())
print("land cells", n_land, flush=True)

# pass 2: percentile ranks on the land vector, (rank - 0.5)/N as in the project
ranks = {}
for fn, g, inv in PREDICTORS:
    a, _ = _load_masked(Path(PREDICTORS_DIR) / fn)
    v = a[land]
    del a
    order = np.argsort(v, kind="stable")
    r = np.empty(v.size, dtype=np.float64)
    r[order] = np.arange(1, v.size + 1)
    p = ((r - 0.5) / v.size).astype(np.float32)
    ranks[fn] = (p, g, inv)
    del v, order, r
    gc.collect()
    print("ranked", fn, flush=True)

names = [p[0] for p in PREDICTORS]
gini = np.array([ranks[n][1] for n in names])
gw = gini / gini.sum()


def combine(weights, invert_flags):
    out = np.zeros(n_land, dtype=np.float32)
    for w, n, inv in zip(weights, names, invert_flags):
        p = ranks[n][0]
        out += np.float32(w) * ((1.0 - p) if inv else p)
    return out


pub_inv = [ranks[n][2] for n in names]
whi_pub = combine(gw, pub_inv)
whi_eq = combine(np.full(4, 0.25), pub_inv)
riv_inv = [inv if "River" not in n else (not inv) for n, inv in zip(names, pub_inv)]
whi_rivinv = combine(gw, riv_inv)
whi_rivinv_eq = combine(np.full(4, 0.25), riv_inv)

with rasterio.open(UQ / "ICWHI_P.tif") as s:
    stored = s.read(1)
    tf = s.transform
stored_l = stored[land].astype(np.float32)
stored_l = np.where(stored_l < -1, np.nan, stored_l)
with rasterio.open(UQ / "WHI_SHAP.tif") as s:
    shap = s.read(1)
shap_l = shap[land].astype(np.float32)
shap_l = np.where((shap_l < -1) | ~np.isfinite(shap_l), np.nan, shap_l)
del stored, shap
gc.collect()

res = dict(
    n_land=n_land,
    gini_weights=dict(zip(names, gw.round(4).tolist())),
    published_inversion=dict(zip(names, pub_inv)),
    check_rebuild_vs_stored_max_abs=float(np.nanmax(np.abs(whi_pub - stored_l))),
)
print("rebuild check", res["check_rebuild_vs_stored_max_abs"], flush=True)


def compare(x, ref, thr=0.75):
    m = np.isfinite(x) & np.isfinite(ref)
    hx, hr = (x >= thr) & m, (ref >= thr) & m
    inter = int((hx & hr).sum())
    return dict(
        n=int(m.sum()),
        pearson=float(np.corrcoef(x[m], ref[m])[0, 1]),
        hot_x=int(hx.sum()),
        hot_ref=int(hr.sum()),
        inter=inter,
        jaccard=inter / max(int((hx | hr).sum()), 1),
        frac_ref_hot_kept=inter / max(int(hr.sum()), 1),
        frac_x_hot_in_ref=inter / max(int(hx.sum()), 1),
    )


variants = dict(
    equal_weights=whi_eq,
    river_inverted=whi_rivinv,
    river_inverted_equal=whi_rivinv_eq,
    shap_top4=shap_l,
)
res["vs_published"] = {k: compare(v, whi_pub) for k, v in variants.items()}
allhot = (
    (whi_pub >= 0.75)
    & (whi_eq >= 0.75)
    & (whi_rivinv >= 0.75)
    & np.nan_to_num(shap_l, nan=0.0).__ge__(0.75)
)
res["hot_in_all_variants"] = int(allhot.sum())
res["hot_published"] = int((whi_pub >= 0.75).sum())
print(json.dumps(res["vs_published"], indent=1), flush=True)

# city values: 90th percentile of WHI within +-0.15 deg (~15 km) of the centre
cities = {
    "Jakarta": (-6.2, 106.85),
    "Dhaka": (23.8, 90.4),
    "Bangkok": (13.75, 100.5),
    "Shanghai": (31.2, 121.45),
    "Tianjin": (39.1, 117.2),
    "Manila": (14.6, 121.0),
    "Ho Chi Minh City": (10.8, 106.7),
    "Mexico City": (19.4, -99.1),
    "Tehran": (35.7, 51.4),
    "Cairo": (30.05, 31.25),
}
full = {}
for key, vec in (("published", whi_pub), ("shap", shap_l)):
    arr = np.full(land.shape, np.nan, dtype=np.float32)
    arr[land] = vec
    full[key] = arr
srt = np.sort(whi_pub)
city = {}
for c, (la, lo) in cities.items():
    r0 = int((tf.f - (la + 0.15)) / -tf.e)
    r1 = int((tf.f - (la - 0.15)) / -tf.e)
    c0 = int(((lo - 0.15) - tf.c) / tf.a)
    c1 = int(((lo + 0.15) - tf.c) / tf.a)
    d = {}
    for key, arr in full.items():
        w = arr[r0:r1, c0:c1]
        w = w[np.isfinite(w)]
        d[key] = dict(
            n=int(w.size),
            p90=float(np.percentile(w, 90)) if w.size else None,
            max=float(w.max()) if w.size else None,
        )
    if d["published"]["p90"] is not None:
        d["published"]["p90_global_percentile"] = float(
            np.searchsorted(srt, d["published"]["p90"]) / srt.size
        )
    city[c] = d
res["cities"] = city

# WHI (published) block-averaged to 0.5 deg versus breach status of aquitard-eligible cells
arr = full["published"]
H, W = arr.shape  # 7500 x 18000, 90N..60S
blk = arr.reshape(H // 25, 25, W // 25, 25)
with np.errstate(invalid="ignore"):
    whi05 = np.nanmean(blk, axis=(1, 3))  # 300 x 720
gcms = ["GFDL-ESM4", "IPSL-CM6A-LR", "MPI-ESM1-2-HR", "MRI-ESM2-0", "UKESM1-0-LL"]
di = np.stack(
    [
        xr.open_dataset(REPO / f"model_output/physics/hindcast/state_2014/{g}.nc")[
            "delta_inel"
        ].values
        for g in gcms
    ]
)
elig = np.any(np.nan_to_num(di) != 0, axis=0)
br = np.any(di > 1e-4, axis=0)
elig, br = elig[:300], br[:300]
ok = elig & np.isfinite(whi05)
wb, wn = whi05[ok & br], whi05[ok & ~br]
thr10 = np.nanpercentile(whi05[ok], 90)
top = ok & (whi05 >= thr10)
res["whi_vs_breach_05deg"] = dict(
    n_breached=int(wb.size),
    n_unbreached=int(wn.size),
    median_whi_breached=float(np.median(wb)),
    median_whi_unbreached=float(np.median(wn)),
    share_breached_in_top10pct_whi=float(br[top].mean()),
    share_breached_all=float(br[ok].mean()),
)
(OUT / "whi_variants.json").write_text(json.dumps(res, indent=2))
print(json.dumps({k: v for k, v in res.items() if k not in ("vs_published",)}, indent=1))
