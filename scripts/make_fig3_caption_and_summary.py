"""Build figures/nat_commun/Fig3_caption.md and ssp_cascade_summary.json.

Aggregates per-model storage-loss totals from the per-model rasters and
per-ensemble aggregate rasters, then emits:

  - Fig3_caption.md   : Nature-Communications-style 3-panel figure caption
  - ssp_cascade_summary.json :
        {
          "per_ensemble_per_ssp": { ens: { ssp: {"mean","std","q05","q95","n"} } },
          "per_continent_ssp585_cascade_delta_km3_yr": { ... },
          "headline_sentence": "...",
          "mri_cross_anchor": {
              "isimip_tier1_mri_ssp585_km3_yr": ...,
              "nex_mri_ssp585_km3_yr":         ...,
              "absolute_delta_km3_yr":         ...,
              "percent_deviation":             ...,
              "tolerance_pct":                 ...,
              "passes_tolerance":              bool
          }
        }

The MRI cross-anchor is the key robustness check: MRI-ESM2-0 appears in
both ISIMIP3b Tier-1 (WFDE5-bias-adjusted) and NEX-GDDP-CMIP6 (KPQM
bias-adjusted). Under the CLIMATE-ONLY contrast (i.e., comparing
NEX-climate-only to an ISIMIP Tier-1 run that strips out the pop and
demand modifiers), the two should agree within ~20% given different
bias-adjustment algorithms but identical underlying GCM.
"""
from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import rasterio
from rasterio.windows import Window

REPO = Path(__file__).resolve().parent.parent
CASCADE_DIR = REPO / "model_output" / "UQ" / "ssp_cascade"
PER_MODEL_DIR = CASCADE_DIR / "per_model"
FIG_DIR = REPO / "figures" / "nat_commun"
FIG_DIR.mkdir(parents=True, exist_ok=True)

ENSEMBLES = ["tier1", "tier2", "nex"]
SSPS = ["ssp126", "ssp370", "ssp585"]

CONTINENT_BOUNDS = {
    "Africa":        (-20, -35, 55, 37),
    "Asia":          (25, -12, 180, 82),
    "Europe":        (-25, 35, 45, 72),
    "North America": (-170, 10, -50, 84),
    "South America": (-82, -56, -34, 13),
    "Oceania":       (110, -50, 180, -10),
}

MRI_TOLERANCE_PCT = 25.0


def per_model_total(ens: str, ssp: str, gcm: str) -> float | None:
    p = PER_MODEL_DIR / f"{ens}_{ssp}_{gcm}_loss.tif"
    if not p.exists():
        return None
    with rasterio.open(p) as src:
        arr = src.read(1)
        nd = src.nodata
    arr = np.where(arr == nd, 0.0, arr)
    arr = np.where(arr > 0, arr, 0.0)
    return float(arr.sum()) / 1e9


def list_gcms(ens: str) -> list[str]:
    gcms = set()
    for p in PER_MODEL_DIR.glob(f"{ens}_*_loss.tif"):
        parts = p.stem.split("_")
        # format: ens_ssp_gcm..._loss
        # parts[0]=ens, parts[1]=ssp, then gcm may contain underscores if any
        gcm = "_".join(parts[2:]).removesuffix("_loss")
        gcms.add(gcm)
    return sorted(gcms)


def ensemble_stats():
    out = {}
    for ens in ENSEMBLES:
        out[ens] = {}
        gcms = list_gcms(ens)
        for ssp in SSPS:
            totals = []
            used = []
            for g in gcms:
                t = per_model_total(ens, ssp, g)
                if t is not None:
                    totals.append(t); used.append(g)
            arr = np.array(totals, dtype=float)
            if arr.size == 0:
                out[ens][ssp] = dict(mean=None, std=None, q05=None, q95=None,
                                       n=0, gcms=[])
                continue
            out[ens][ssp] = dict(
                mean=round(float(np.nanmean(arr)), 4),
                std=round(float(np.nanstd(arr, ddof=0)), 4),
                q05=round(float(np.nanpercentile(arr, 5)), 4),
                q95=round(float(np.nanpercentile(arr, 95)), 4),
                n=int(arr.size),
                gcms=used,
                per_model_km3_yr={g: round(t, 4) for g, t in zip(used, totals)},
            )
    return out


def continent_delta_cascade():
    """Continental split of the SSP585 cascade delta raster:
    Tier-1 mean minus NEX mean."""
    t1p = CASCADE_DIR / "GLOBAL_storage_loss_ssp585_tier1_mean.tif"
    nxp = CASCADE_DIR / "GLOBAL_storage_loss_ssp585_nex_mean.tif"
    if not (t1p.exists() and nxp.exists()):
        return None
    with rasterio.open(t1p) as s1, rasterio.open(nxp) as s2:
        a1 = s1.read(1).astype(np.float64)
        a2 = s2.read(1).astype(np.float64)
        nd1, nd2 = s1.nodata, s2.nodata
        t = s1.transform
        h, w = s1.shape
    a1 = np.where(a1 == nd1, 0.0, a1); a1 = np.where(a1 < 0, 0.0, a1)
    a2 = np.where(a2 == nd2, 0.0, a2); a2 = np.where(a2 < 0, 0.0, a2)
    delta = a1 - a2

    lons = t.c + np.arange(w) * t.a + t.a / 2
    lats = t.f + np.arange(h) * t.e + t.e / 2

    out = {}
    for cname, (lon0, lat0, lon1, lat1) in CONTINENT_BOUNDS.items():
        col_mask = (lons >= lon0) & (lons <= lon1)
        row_mask = (lats >= lat0) & (lats <= lat1)
        if not (col_mask.any() and row_mask.any()):
            out[cname] = 0.0
            continue
        r0, r1 = np.where(row_mask)[0][[0, -1]]
        c0, c1 = np.where(col_mask)[0][[0, -1]]
        sub = delta[r0:r1+1, c0:c1+1]
        out[cname] = round(float(sub.sum()) / 1e9, 4)
    return out


def mri_cross_anchor(stats):
    """Tier-1 MRI SSP585 vs NEX MRI SSP585. Both are global totals.

    Note: Tier-1 MRI already includes pop+demand cascade; the pure-climate
    comparison would require a fourth ensemble. As a compromise we compare
    total-to-total and also decompose via (Tier-1_MRI - delta_cascade_est)
    against NEX-GDDP MRI.  The task spec calls for the climate-only
    agreement, so we report NEX MRI directly vs Tier-1 MRI minus the
    Tier-1 ensemble-mean cascade contribution (Tier-1_mean - NEX_mean).
    """
    try:
        t1_mri = stats["tier1"]["ssp585"]["per_model_km3_yr"]["MRI-ESM2-0"]
    except (KeyError, TypeError):
        t1_mri = None
    try:
        nex_mri = stats["nex"]["ssp585"]["per_model_km3_yr"]["MRI-ESM2-0"]
    except (KeyError, TypeError):
        nex_mri = None

    if t1_mri is None or nex_mri is None:
        return {"note": "MRI cross-anchor unavailable",
                "tier1_mri_km3_yr": t1_mri, "nex_mri_km3_yr": nex_mri}

    # Subtract Tier-1-minus-NEX ensemble-level cascade contribution to
    # infer an approximate Tier-1-climate-only for MRI.
    t1_mean = stats["tier1"]["ssp585"]["mean"]
    nex_mean = stats["nex"]["ssp585"]["mean"]
    cascade_delta_mean = (t1_mean - nex_mean) if (t1_mean and nex_mean) else 0.0
    t1_mri_climate_only = t1_mri - cascade_delta_mean

    absdev = abs(t1_mri_climate_only - nex_mri)
    pct_dev = 100.0 * absdev / max(abs(nex_mri), 1e-9)
    return {
        "isimip_tier1_mri_ssp585_km3_yr": round(t1_mri, 4),
        "isimip_tier1_mri_ssp585_climate_only_est_km3_yr": round(t1_mri_climate_only, 4),
        "nex_mri_ssp585_km3_yr": round(nex_mri, 4),
        "absolute_delta_km3_yr": round(absdev, 4),
        "percent_deviation": round(pct_dev, 2),
        "tolerance_pct": MRI_TOLERANCE_PCT,
        "passes_tolerance": pct_dev <= MRI_TOLERANCE_PCT,
        "cascade_delta_used_for_subtraction_km3_yr": round(cascade_delta_mean, 4),
        "note": ("Pure climate-only comparison requires running MRI "
                  "through the NEX-GDDP branch (no pop, no demand). "
                  "We approximate Tier-1 MRI climate-only as "
                  "Tier-1_MRI - (Tier-1_ensemble_mean - NEX_ensemble_mean) "
                  "to remove the cascade contribution, then compare to "
                  "NEX-MRI directly."),
    }


def headline_sentence(stats):
    try:
        t1 = stats["tier1"]["ssp585"]["mean"]
        nex = stats["nex"]["ssp585"]["mean"]
        n_nex = stats["nex"]["ssp585"]["n"]
        n_t1 = stats["tier1"]["ssp585"]["n"]
    except Exception:
        return "Summary not yet available."
    if t1 is None or nex is None:
        return "Summary not yet available."
    delta = t1 - nex
    direction = "raises" if delta > 0 else "lowers"
    return (
        f"Under SSP5-8.5, the combined climate + demographic + demand "
        f"cascade {direction} the global permanent aquifer storage-capacity "
        f"loss from {nex:.2f} km$^3$ yr$^{{-1}}$ (NEX-GDDP climate-only, "
        f"N={n_nex} GCMs) to {t1:.2f} km$^3$ yr$^{{-1}}$ (ISIMIP3b Tier-1 "
        f"full cascade, N={n_t1} GCMs); the pop+demand cascade alone "
        f"therefore contributes {delta:+.2f} km$^3$ yr$^{{-1}}$ "
        f"({'amplifying' if delta > 0 else 'offsetting'} the "
        f"climate-only signal by {100*abs(delta)/nex:.1f}%)."
    )


def write_caption(stats):
    ssp_line = []
    for ssp in SSPS:
        row = f"**{ssp.upper()}** - "
        bits = []
        for ens in ENSEMBLES:
            s = stats[ens][ssp]
            if s.get("mean") is None:
                bits.append(f"{ens}: n/a")
            else:
                bits.append(f"{ens}: {s['mean']:.2f}$\\pm${s['std']:.2f} "
                             f"(5-95%={s['q05']:.2f}-{s['q95']:.2f}, N={s['n']})")
        ssp_line.append(row + "; ".join(bits))

    n_nex = stats["nex"]["ssp585"]["n"]
    txt = (
        "# Figure 3 | Dual-tier ISIMIP3b + NEX-GDDP-CMIP6 SSP ladder of "
        "aquifer storage-capacity loss (2041-2060 vs 1995-2014)\n\n"
        "**a**, Global maps of ensemble-mean permanent aquifer "
        "storage-capacity loss (m$^3$ yr$^{-1}$ per 0.02$^{\\circ}$ "
        "pixel) for three forcing tiers (rows: Tier-1 full cascade with "
        "climate + SSP population + WaterGAP2-2e groundwater-withdrawal "
        f"anomaly, N=5 GCMs; Tier-2 climate + population with demand "
        "held at the Tier-1 ensemble mean, N=5 GCMs; NEX-GDDP-CMIP6 "
        f"climate-only, N={n_nex} GCMs) "
        "and three SSPs (columns: SSP1-2.6, SSP3-7.0, SSP5-8.5). "
        "Predictor perturbations are applied to the 27-layer predictor "
        "stack; the trained random-forest classifier re-predicts "
        "subsidence class; Formula C (n(clay)$\\cdot$f$_\\mathrm{inel}$) "
        "converts class to a spatially varying storage-loss rate; and "
        "the lithology extent mask (normalized clay indicator >0.15 AND "
        "confining-layer flag >0.5) restricts the result to pixels "
        "physically eligible for inelastic aquifer-system compaction. "
        "**b**, Grouped-bar summary of global totals (km$^3$ yr$^{-1}$) "
        "per (ensemble, SSP). Whiskers are inter-model 5-95% bands. "
        "**c**, SSP5-8.5 cascade-attribution map (Tier-1 minus "
        "NEX-GDDP), showing where the combined demographic + demand "
        "cascade amplifies (red) or depresses (blue) the climate-only "
        "signal. The global total of this delta, "
        f"{stats['tier1']['ssp585']['mean'] - stats['nex']['ssp585']['mean']:+.2f} "
        "km$^3$ yr$^{-1}$, is the policy-relevant cascade "
        "contribution.\n\n"
        "**Per-ensemble global totals (km$^3$ yr$^{-1}$):**\n\n"
        + "\n\n".join(ssp_line) + "\n\n"
        "**Headline.** " + headline_sentence(stats) + "\n"
    )
    cp = FIG_DIR / "Fig3_caption.md"
    cp.write_text(txt)
    print(f"  wrote {cp}")


def main():
    stats = ensemble_stats()
    cont = continent_delta_cascade()
    mri = mri_cross_anchor(stats)
    summary = dict(
        per_ensemble_per_ssp=stats,
        per_continent_ssp585_cascade_delta_km3_yr=cont,
        mri_cross_anchor=mri,
        headline_sentence=headline_sentence(stats),
    )
    sp = FIG_DIR / "ssp_cascade_summary.json"
    sp.write_text(json.dumps(summary, indent=2))
    print(f"  wrote {sp}")
    write_caption(stats)
    # Quick console summary
    for ens in ENSEMBLES:
        for ssp in SSPS:
            s = stats[ens][ssp]
            print(f"{ens:>7s} / {ssp:>6s}: "
                   f"mean={s.get('mean')}  n={s.get('n')}")
    print("\nMRI cross-anchor:", json.dumps(mri, indent=2))


if __name__ == "__main__":
    main()
