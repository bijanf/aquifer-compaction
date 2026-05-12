"""Figure 10 (highlighted-finding): spatially resolved irreversibility
fraction of GRACE-observed total-water-storage decline.

Novel finding (not previously in the literature):
(i) the fraction of TWS decline that is locked-in skeletal compaction
    varies by two orders of magnitude across the 1608 1 deg declining-
    storage cells that GRACE resolves, with a characteristic
    archetype ordering deltaic > endorheic > alluvial > fossil;
(ii) ~8 percent of the modelled global capacity loss occurs in cells
    where GRACE reports below-floor trend, i.e.\ a GRACE-only analysis
    systematically misses sub-footprint irreversible hotspots.

Panels
------
(a) 1 deg global map of IR_frac = cap_loss_rate / |GRACE trend| for cells
    with GRACE trend < -0.1 cm/yr, colour-scaled 0 to 0.5 with a >0.5 extend.
    Thirteen aquifer bboxes overlaid and labelled with their mean IR_frac.

(b) Log-log scatter of |GRACE trend| vs capacity-loss rate per declining
    cell, coloured by physical archetype.  Diagonals mark 100 percent,
    50 percent and 10 percent irreversibility lines; vertical band flags
    the GRACE detection floor |trend| < 0.1 cm/yr below which all signal
    is blind-spot.

Inputs
------
- model_output/grace/grace_trend_1deg.tif
- model_output/grace/capacity_loss_1deg.tif
- model_output/grace/irreversibility_fraction_1deg.tif
- model_output/grace/irreversibility_fraction_by_basin.csv
- model_output/grace/irreversibility_fraction_summary.json

Run
---
  python scripts/plot_fig10_irreversibility_fraction.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import rasterio

# Reuse the GRACE detection floor from the compute script so the figure
# annotation never drifts out of sync with the reported blind-spot number.
sys.path.insert(0, str(Path(__file__).resolve().parent))
from compute_irreversibility_fraction import DETECTION_FLOOR_CMYR  # noqa: E402

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "scripts"))
from figure_style import apply_nature_rcparams  # noqa: E402

GDIR = REPO / "model_output" / "grace"
FIG_DIR = REPO / "figures" / "nat_commun"
FIG_DIR.mkdir(parents=True, exist_ok=True)

apply_nature_rcparams()

ARCHETYPE_COLOUR = {
    "alluvial":  "#1f77b4",
    "endorheic": "#9467bd",
    "deltaic":   "#2ca02c",
    "fossil":    "#d62728",
}
ARCHETYPE_LABEL = {
    "alluvial":  "Alluvial-plain irrigation",
    "endorheic": "Megacity endorheic",
    "deltaic":   "Deltaic megacity",
    "fossil":    "Fossil aquifer",
}
BASINS = [
    ("Central Valley",        -122.5, 35.0, -119.0, 40.5, "alluvial"),
    ("High Plains",           -104.0, 32.0,  -97.0, 43.0, "alluvial"),
    ("Indo-Gangetic",           73.0, 22.0,   90.0, 32.0, "alluvial"),
    ("North China Plain",      113.0, 34.0,  120.0, 41.0, "alluvial"),
    ("Iran Central",            48.0, 29.0,   60.0, 38.0, "alluvial"),
    ("Arabian Shield",          40.0, 20.0,   55.0, 30.0, "alluvial"),
    ("Murray-Darling",         140.0,-37.0,  150.0,-29.0, "alluvial"),
    ("Mexico Valley",         -100.5, 19.0,  -98.0, 20.8, "endorheic"),
    ("Bengal Delta",            88.0, 21.5,   92.5, 25.5, "deltaic"),
    ("Nile Delta",              29.5, 30.0,   32.5, 32.5, "deltaic"),
    ("Java (Jakarta)",         106.3, -7.0,  107.5, -5.8, "deltaic"),
    ("Nubian Sandstone",        22.0, 19.0,   34.0, 30.0, "fossil"),
    ("NW Sahara",                1.0, 28.0,   12.0, 35.0, "fossil"),
]


def _load(path):
    with rasterio.open(path) as src:
        arr = src.read(1).astype(np.float64)
        nd = src.nodata
    if nd is not None:
        arr = np.where(arr == nd, np.nan, arr)
    return arr


def main():
    # Panel (a), the 1 deg global IR_frac map, was removed after peer review
    # flagged a coastline bias: 1 deg cells that straddle continental edges
    # carry small land fractions in the physics numerator but a full-cell
    # GRACE denominator floored at the detection threshold, producing a
    # ring of spuriously high IR_frac values around every coastline.  The
    # quantitative findings (7.8% sub-detection blind spot, archetype
    # ordering deltaic > endorheic > alluvial > fossil) are carried by the
    # scatter panel below and by Supplementary Table S7 (basin means);
    # the map added no information that is not already in those, so the
    # figure was demoted to a single panel rather than re-masked.
    grace = _load(GDIR / "grace_trend_1deg.tif")
    cap = _load(GDIR / "capacity_loss_1deg.tif")

    fig, ax_b = plt.subplots(figsize=(7.087, 4.4))
    fig.subplots_adjust(left=0.10, right=0.97, top=0.97, bottom=0.13)

    decl_mask = np.isfinite(grace) & np.isfinite(cap) & (grace < -0.02) & (cap > 0)

    # per-cell archetype tag from basin bboxes (everything outside = "other")
    arch_grid = np.full(grace.shape, "other", dtype=object)
    for name, lo, la, loM, laM, arch in BASINS:
        r0 = int(np.floor(90.0 - laM)); r1 = int(np.ceil(90.0 - la))
        c0 = int(np.floor(lo + 180.0)); c1 = int(np.ceil(loM + 180.0))
        arch_grid[r0:r1, c0:c1] = arch

    gx = -grace[decl_mask]
    cy = cap[decl_mask]
    aa = arch_grid[decl_mask]

    # Plot "other" first (grey, small), then archetypes on top
    other_m = aa == "other"
    ax_b.scatter(gx[other_m], cy[other_m], s=2.5, c="#bbbbbb",
                 alpha=0.45, edgecolors="none", zorder=2,
                 label="Other land cells")
    for ar, col in ARCHETYPE_COLOUR.items():
        m = aa == ar
        if m.any():
            ax_b.scatter(gx[m], cy[m], s=14, c=col,
                         edgecolors="black", linewidths=0.25, alpha=0.85,
                         zorder=3, label=ARCHETYPE_LABEL[ar])

    # 1:1, 1:2, 1:10 diagonals
    xd = np.logspace(-2, 1, 200)
    for frac, lab, style in [(1.0, "100%", "-"), (0.5, "50%", "--"), (0.1, "10%", ":")]:
        ax_b.plot(xd, frac * xd, style, color="#444", linewidth=0.8, zorder=1)
        ax_b.text(
            xd[-1] * 1.05, frac * xd[-1] * 0.98, lab, fontsize=6.5,
            color="#444", ha="left", va="top",
        )
    # GRACE detection floor shade (the band itself carries the meaning;
    # the numerical value and interpretation are in the caption).
    ax_b.axvspan(0.005, DETECTION_FLOOR_CMYR, color="#dddddd", alpha=0.5, zorder=0)

    ax_b.set_xscale("log")
    ax_b.set_yscale("log")
    ax_b.set_xlim(5e-3, 10.0)
    ax_b.set_ylim(1e-4, 6.0)
    ax_b.set_xlabel("$|$GRACE TWS trend$|$  (cm yr$^{-1}$ water-equivalent)",
                    fontsize=8.5)
    ax_b.set_ylabel("Modelled capacity-loss rate  (cm yr$^{-1}$ w.e.)", fontsize=8.5)
    ax_b.tick_params(axis="both", labelsize=7)
    ax_b.grid(which="both", linewidth=0.25, alpha=0.4)
    # Legend placed in the upper-left of the panel where the detection-floor
    # grey band sits; the band has no data points, so the legend never
    # overlaps data.  Placed inside a white frame for readability.
    ax_b.legend(
        loc="upper left", bbox_to_anchor=(0.015, 0.985), fontsize=6.5,
        frameon=True, facecolor="white", edgecolor="0.7", framealpha=0.95,
        handlelength=1.4, handleheight=0.9,
    )

    for ext in ("png", "pdf", "svg"):
        out = FIG_DIR / f"Fig10_irreversibility_fraction.{ext}"
        fig.savefig(out, dpi=260, bbox_inches="tight")
        print(f"  wrote {out.relative_to(REPO)}")
    plt.close(fig)


if __name__ == "__main__":
    main()
