"""Figure 3b: grouped bar chart of global storage-loss totals.

For each of the three ensembles (Tier-1, Tier-2, NEX-GDDP) and the three
SSPs (126, 370, 585), plot the ensemble-mean global total (km^3/yr) with
inter-model 5-95% error bars constructed from the per-GCM totals.

Inputs
------
Primary: model_output/UQ/ssp_cascade/perturbation_diagnostics.csv
         (one row per (ensemble, gcm, ssp)).

Fallback (if CSV row has NaN diagnostics): sum over per-model loss rasters.

Output
------
figures/nat_commun/Fig3b_ssp_bars.{png,pdf,svg}
"""
from __future__ import annotations

import csv
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import rasterio

REPO = Path(__file__).resolve().parent.parent
CASCADE_DIR = REPO / "model_output" / "UQ" / "ssp_cascade"
PER_MODEL_DIR = CASCADE_DIR / "per_model"
DIAG_CSV = CASCADE_DIR / "perturbation_diagnostics.csv"
FIG_DIR = REPO / "figures" / "nat_commun"
FIG_DIR.mkdir(parents=True, exist_ok=True)

ENSEMBLES = ["tier1", "tier2", "nex"]
ENSEMBLE_LABELS = {
    "tier1": "Tier-1 cascade",
    "tier2": "Tier-2 clim + pop",
    "nex":   "NEX-GDDP clim-only",
}
ENSEMBLE_COLORS = {
    "tier1": "#b2182b",
    "tier2": "#ef8a62",
    "nex":   "#2166ac",
}
SSPS = ["ssp126", "ssp370", "ssp585"]
SSP_LABELS = {"ssp126": "SSP1-2.6", "ssp370": "SSP3-7.0", "ssp585": "SSP5-8.5"}


def load_per_model_total(ens: str, ssp: str, gcm: str) -> float | None:
    p = PER_MODEL_DIR / f"{ens}_{ssp}_{gcm}_loss.tif"
    if not p.exists():
        return None
    with rasterio.open(p) as src:
        arr = src.read(1)
        nd = src.nodata
    arr = np.where(arr == nd, 0.0, arr)
    arr = np.where(arr > 0, arr, 0.0)
    return float(arr.sum()) / 1e9


def gather_totals():
    """Return { ensemble: { ssp: [totals...] } }."""
    by_gcm: dict[tuple[str, str], list[tuple[str, float]]] = defaultdict(list)
    if DIAG_CSV.exists():
        with open(DIAG_CSV) as f:
            rd = csv.DictReader(f)
            for r in rd:
                t = r.get("global_loss_km3_yr", "")
                if not t:
                    continue
                try:
                    total = float(t)
                except ValueError:
                    continue
                by_gcm[(r["ensemble"], r["ssp"])].append((r["gcm"], total))

    # Augment with rasters that may not yet be in the CSV
    for p in PER_MODEL_DIR.glob("*.tif"):
        parts = p.stem.split("_")
        if len(parts) < 3: continue
        ens, ssp = parts[0], parts[1]
        gcm = "_".join(parts[2:]).replace("_loss", "")
        key = (ens, ssp)
        if gcm in [g for g, _ in by_gcm.get(key, [])]:
            continue
        t = load_per_model_total(ens, ssp, gcm)
        if t is not None:
            by_gcm[key].append((gcm, t))

    totals = {e: {s: [] for s in SSPS} for e in ENSEMBLES}
    for (e, s), lst in by_gcm.items():
        if e in totals and s in totals[e]:
            totals[e][s] = [t for _, t in lst]
    return totals


def main():
    totals = gather_totals()

    x = np.arange(len(SSPS))
    width = 0.26

    fig, ax = plt.subplots(figsize=(10, 5.5))
    # Collect per-ensemble N for legend labels (use max n across SSPs).
    per_ens_n: dict[str, int] = {}
    for ens in ENSEMBLES:
        max_n = max(len(totals[ens][s]) for s in SSPS)
        per_ens_n[ens] = max_n

    for i, ens in enumerate(ENSEMBLES):
        means, q05s, q95s, stds, ns = [], [], [], [], []
        for ssp in SSPS:
            arr = np.array(totals[ens][ssp])
            if arr.size == 0:
                means.append(np.nan); q05s.append(np.nan); q95s.append(np.nan)
                stds.append(np.nan); ns.append(0)
                continue
            means.append(np.nanmean(arr))
            q05s.append(np.nanpercentile(arr, 5))
            q95s.append(np.nanpercentile(arr, 95))
            stds.append(np.nanstd(arr, ddof=0))
            ns.append(arr.size)

        bar_x = x + (i - 1) * width
        ax.bar(bar_x, means, width=width,
               color=ENSEMBLE_COLORS[ens],
               edgecolor="black", linewidth=0.6,
               label=f"{ENSEMBLE_LABELS[ens]} (n={per_ens_n[ens]})")

        yerr_lo = np.array(means) - np.array(q05s)
        yerr_hi = np.array(q95s) - np.array(means)
        ax.errorbar(bar_x, means,
                      yerr=[yerr_lo, yerr_hi],
                      fmt="none", ecolor="black",
                      elinewidth=1.0, capsize=3,
                      alpha=0.85)

        # Mean value ABOVE the upper whisker (avoids overlap with error bars).
        for xi, (mu, yh) in enumerate(zip(means, yerr_hi)):
            if np.isfinite(mu):
                top = mu + (yh if np.isfinite(yh) else 0) + 0.03
                ax.text(bar_x[xi], top, f"{mu:.2f}",
                        ha="center", va="bottom",
                        fontsize=7, color="black")

    ax.set_xticks(x)
    ax.set_xticklabels([SSP_LABELS[s] for s in SSPS], fontsize=11)
    ax.set_ylabel("Global permanent aquifer storage loss (km$^3$ yr$^{-1}$)",
                    fontsize=11)
    # Title removed; information is in the caption (journal-clean figure).
    ax.grid(axis="y", linestyle=":", alpha=0.4)
    ax.legend(loc="upper left", fontsize=9, frameon=True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    # Give a little headroom above highest whisker for legend.
    y_high = float(np.nanmax([v for v in (list(q95s) if q95s else [0]) if np.isfinite(v)] or [2.5]))
    ax.set_ylim(0, max(2.5, y_high * 1.25))

    fig.tight_layout()
    for ext in ("png", "pdf", "svg"):
        out = FIG_DIR / f"Fig3b_ssp_bars.{ext}"
        fig.savefig(out, dpi=220, bbox_inches="tight")
        print(f"  wrote {out}")
    plt.close(fig)


if __name__ == "__main__":
    main()
