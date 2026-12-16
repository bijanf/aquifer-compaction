"""Irreversibility-fraction statistics (IRfrac = capacity loss / |GRACE trend| on
1 deg cells with GRACE trend < -0.1 cm/yr, as in compute_irreversibility_fraction.py),
computed from one capacity-loss raster. Primary is the global-alpha baseline
(capacity_loss_1deg_global_alpha9.tif); the 5-box regional and polygon regional
rasters are reported for comparison.
Outputs: model_output/diagnostics/irreversibility_fraction_statistics{.json,_arrays.npz}
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import rasterio

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from scripts import compute_irreversibility_fraction as cif  # noqa: E402

OUT = REPO / "model_output" / "diagnostics"
OUT.mkdir(parents=True, exist_ok=True)
G = REPO / "model_output/grace"
VERSIONS = {
    "global_alpha9": G / "capacity_loss_1deg_global_alpha9.tif",
    "regional_5box": G / "capacity_loss_1deg_regional.tif",
    "regional_polygon": G / "capacity_loss_1deg_regional_polygon.tif",
}


def read(p):
    with rasterio.open(p) as s:
        a = s.read(1).astype(np.float64)
        nd = s.nodata
        tf = s.transform
    if nd is not None:
        a[a == nd] = np.nan
    return a, tf


gr, tf = read(G / "grace_trend_1deg.tif")
H, W = gr.shape
lat = tf.f + tf.e * (np.arange(H) + 0.5)
area = cif._cell_area_km2(lat, abs(tf.e))[:, None] * np.ones((1, W))
stored_ir, _ = read(G / "irreversibility_fraction_1deg.tif")


def stats(cap):
    decl = np.isfinite(gr) & (gr < -0.1) & np.isfinite(cap) & (cap > 0)
    irf = cap[decl] / -gr[decl]
    lossd = cap[decl] * area[decl]
    vol = np.where(np.isfinite(cap) & (cap > 0), cap * area * 1e-5, 0.0)  # km3/yr
    sall = np.sort(vol[vol > 0])[::-1]
    sdec = np.sort(lossd)[::-1]

    def top(s, q):
        return float(s[: max(1, round(q * s.size))].sum() / s.sum())

    r = dict(
        n_declining=int(decl.sum()),
        median=float(np.median(irf)),
        aggregate=float(lossd.sum() / (-gr[decl] * area[decl]).sum()),
        share_gt1=float((irf > 1).mean()),
        total_loss_km3_yr=float(vol.sum()),
        n_loss_cells=int(sall.size),
        share_loss_in_declining=float(vol[decl].sum() / vol.sum()),
        declining_top1=top(sdec, 0.01),
        declining_top5=top(sdec, 0.05),
        declining_top10=top(sdec, 0.10),
        declining_cells_for_half=int(np.searchsorted(np.cumsum(sdec) / sdec.sum(), 0.5) + 1),
        all_top1=top(sall, 0.01),
        all_top5=top(sall, 0.05),
        all_top10=top(sall, 0.10),
        all_cells_for_half=int(np.searchsorted(np.cumsum(sall) / sall.sum(), 0.5) + 1),
    )
    basins = {}
    for name, lo, la, loM, laM, _arch in cif.BASINS:
        r0, r1, c0, c1 = cif.bbox_idx(lo, la, loM, laM)
        sl = (slice(r0, r1), slice(c0, c1))
        d = decl[sl]
        if not d.any():
            continue
        c, g, a = cap[sl][d], -gr[sl][d], area[sl][d]
        basins[name] = dict(
            n=int(d.sum()),
            median=float(np.median(c / g)),
            aggregate=float((c * a).sum() / (g * a).sum()),
        )
    r["basins"] = basins
    return r, decl, irf, sall, sdec


res, arrays = {}, {}
for key, path in VERSIONS.items():
    cap, _ = read(path)
    r, decl, irf, sall, sdec = stats(cap)
    m = decl & np.isfinite(stored_ir)
    r["matches_archived_irfrac_raster"] = float(
        np.mean(np.isclose(stored_ir[m], cap[m] / -gr[m], rtol=1e-4))
    )
    res[key] = r
    arrays[key] = (irf, sall, sdec)
(OUT / "irreversibility_fraction_statistics.json").write_text(json.dumps(res, indent=2))
irf, sall, sdec = arrays["global_alpha9"]
np.savez_compressed(
    OUT / "irreversibility_fraction_arrays.npz", ir=irf, vol_sorted=sall, loss_sorted_declining=sdec
)
for k, r in res.items():
    print(
        f"== {k}: median {100 * r['median']:.2f}%  aggregate {100 * r['aggregate']:.2f}%  >1 {100 * r['share_gt1']:.1f}%  "
        f"total {r['total_loss_km3_yr']:.1f} km3/yr  match-archived {r['matches_archived_irfrac_raster']:.3f}"
    )
    print(
        f"   declining top1/5/10 {r['declining_top1']:.2f}/{r['declining_top5']:.2f}/{r['declining_top10']:.2f} "
        f"half={r['declining_cells_for_half']} of {r['n_declining']}; all top1/5/10 {r['all_top1']:.2f}/"
        f"{r['all_top5']:.2f}/{r['all_top10']:.2f} half={r['all_cells_for_half']} of {r['n_loss_cells']}; "
        f"share in declining {r['share_loss_in_declining']:.2f}"
    )
    print(
        "   basins:",
        {
            b: (round(100 * v["aggregate"], 1), round(100 * v["median"], 1))
            for b, v in r["basins"].items()
        },
    )
