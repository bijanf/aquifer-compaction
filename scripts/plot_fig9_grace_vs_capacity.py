"""Figure 9: GRACE TWS trend vs modelled aquifer storage-capacity loss
across thirteen major aquifer systems, 1 deg aggregation.

Panel (a): 1 deg GRACE/GRACE-FO LWE thickness trend 2002-2019 (cm/yr
water-equivalent).  The thirteen aquifer bboxes are overlaid and labelled.

Panel (b): per-basin comparison of the GRACE TWS-loss rate (|trend|, cm/yr
water-equivalent) and the alpha-calibrated physics-model storage-capacity
loss rate (cm/yr water-equivalent), grouped by archetype (alluvial,
megacity endorheic, deltaic, fossil).

Provenance
----------
GRACE TWS trend is an observational input (JPL RL06.3 v4 mascon).
Capacity-loss rate is model output (Terzaghi 1D consolidation with
alpha=9.0 global calibration).  See Methods.

Output
------
  figures/nat_commun/Fig9_grace_vs_capacity.{pdf,png,svg}

Run
---
  python scripts/plot_fig9_grace_vs_capacity.py
"""
from __future__ import annotations

from pathlib import Path

import cartopy.crs as ccrs
import cartopy.feature as cfeature
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
import numpy as np
import pandas as pd
import rasterio

REPO = Path(__file__).resolve().parent.parent
GRACE_1DEG = REPO / "model_output" / "grace" / "grace_trend_1deg.tif"
CSV = REPO / "model_output" / "grace" / "grace_vs_capacity_loss_basins.csv"
FIG_DIR = REPO / "figures" / "nat_commun"
FIG_DIR.mkdir(parents=True, exist_ok=True)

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


def _load_1deg(path: Path) -> np.ndarray:
    with rasterio.open(path) as src:
        arr = src.read(1).astype(np.float64)
        nd = src.nodata
    if nd is not None:
        arr = np.where(arr == nd, np.nan, arr)
    return arr


def main():
    df = pd.read_csv(CSV)
    grace1 = _load_1deg(GRACE_1DEG)

    fig = plt.figure(figsize=(7.087, 8.5))
    gs = fig.add_gridspec(
        nrows=2, ncols=1, height_ratios=[1.0, 1.35],
        hspace=0.30, left=0.08, right=0.94, top=0.965, bottom=0.06,
    )

    # --- Panel (a): 1 deg GRACE trend map with basin bboxes ---
    ax_a = fig.add_subplot(gs[0, 0], projection=ccrs.Robinson())
    ax_a.set_global()
    ax_a.add_feature(cfeature.OCEAN, facecolor="#eaf2fb", zorder=0)
    ax_a.add_feature(cfeature.LAND, facecolor="#f5f3ef", zorder=1)
    ax_a.add_feature(cfeature.COASTLINE, linewidth=0.35, color="#3a3a3a", zorder=3)
    ax_a.add_feature(cfeature.BORDERS, linewidth=0.2, color="#8a8a8a", zorder=3)

    norm = TwoSlopeNorm(vmin=-2.5, vcenter=0.0, vmax=2.5)
    cmap = plt.get_cmap("RdBu").copy()
    cmap.set_bad(alpha=0)
    H, W = grace1.shape  # 180 x 360
    lons = np.linspace(-180, 180, W + 1)
    lats = np.linspace(90, -90, H + 1)
    im = ax_a.pcolormesh(
        lons, lats, np.ma.masked_invalid(grace1),
        transform=ccrs.PlateCarree(),
        cmap=cmap, norm=norm, shading="flat", rasterized=True, zorder=2,
    )

    # Basin bboxes and number labels
    for i, row in df.iterrows():
        lo, la, loM, laM = row.lon_min, row.lat_min, row.lon_max, row.lat_max
        col = ARCHETYPE_COLOUR[row.archetype]
        ax_a.plot(
            [lo, loM, loM, lo, lo],
            [la, la, laM, laM, la],
            "-", color=col, linewidth=0.9,
            transform=ccrs.PlateCarree(), zorder=4,
        )
        # Place the numbered label AT THE CENTRE OF THE BBOX so the number
        # is unambiguously attached to its basin -- earlier placement
        # outside the bbox left the label floating well away from the
        # marker it identifies.
        ax_a.text(
            (lo + loM) / 2, (la + laM) / 2, f"{i + 1}",
            transform=ccrs.PlateCarree(), fontsize=7,
            ha="center", va="center", fontweight="bold", zorder=5,
            bbox=dict(boxstyle="circle,pad=0.18", facecolor=col,
                      edgecolor="white", linewidth=0.6, alpha=0.95),
            color="white",
        )

    # Colourbar for panel (a) — axes-relative inset so it pins to the
    # Robinson map's drawn area instead of floating in whitespace below.
    cb_ax = ax_a.inset_axes([0.18, -0.08, 0.64, 0.035])
    cb = fig.colorbar(im, cax=cb_ax, orientation="horizontal", extend="both")
    cb.set_label("GRACE/GRACE-FO LWE trend (cm yr$^{-1}$ water-eq., 2002--2019)",
                 fontsize=8)
    cb.ax.tick_params(labelsize=7)

    # --- Panel (b): per-basin side-by-side bars ---
    ax_b = fig.add_subplot(gs[1, 0])
    df_sorted = df.sort_values(
        ["archetype", "grace_trend_cm_per_yr"], ascending=[True, True]
    ).reset_index(drop=True)

    y = np.arange(len(df_sorted))
    bar_h = 0.38
    # Magnitude of GRACE decline (positive means TWS LOSS)
    grace_mag = -df_sorted.grace_trend_cm_per_yr.values
    cap_mag = df_sorted.capacity_loss_cm_per_yr_we.values

    ax_b.barh(
        y + bar_h / 2, grace_mag, height=bar_h,
        color="#404040", edgecolor="black", linewidth=0.4,
        label="GRACE TWS loss rate  $|\\Delta_{\\rm TWS}|$  (cm yr$^{-1}$ w.e.)",
    )
    ax_b.barh(
        y - bar_h / 2, cap_mag, height=bar_h,
        color=[ARCHETYPE_COLOUR[a] for a in df_sorted.archetype],
        edgecolor="black", linewidth=0.4,
        label="Modelled capacity-loss rate  (cm yr$^{-1}$ w.e.)",
    )

    for i, row in df_sorted.iterrows():
        ratio = row.capacity_fraction_of_tws
        if np.isfinite(ratio) and ratio > 0 and ratio < 10:
            txt = f"{ratio*100:.1f}%"
        elif np.isfinite(ratio) and ratio >= 10:
            txt = ">1000%"
        else:
            txt = "n/a"
        ax_b.text(
            max(grace_mag[i], cap_mag[i]) + 0.03, i,
            txt, va="center", ha="left", fontsize=6.5,
            color="#333", style="italic",
        )

    labels = [f"{i+1}. {n}" for i, n in enumerate(df_sorted.basin)]
    ax_b.set_yticks(y)
    ax_b.set_yticklabels(labels, fontsize=7.5)
    ax_b.invert_yaxis()
    ax_b.set_xlabel("cm yr$^{-1}$ water-equivalent  (basin-mean, 1$^{\\circ}$ aggregation)",
                    fontsize=8)
    ax_b.axvline(0.0, color="#666", linewidth=0.3)
    ax_b.tick_params(axis="x", labelsize=7)
    ax_b.grid(axis="x", linewidth=0.25, alpha=0.4)
    ax_b.set_xlim(0, max(np.nanmax(grace_mag), np.nanmax(cap_mag)) * 1.18)

    # Archetype colour legend inside panel (b)
    from matplotlib.patches import Patch
    handles = [
        Patch(facecolor="#404040", edgecolor="black", label="GRACE TWS loss"),
        Patch(facecolor=ARCHETYPE_COLOUR["alluvial"],  edgecolor="black",
              label=ARCHETYPE_LABEL["alluvial"]),
        Patch(facecolor=ARCHETYPE_COLOUR["endorheic"], edgecolor="black",
              label=ARCHETYPE_LABEL["endorheic"]),
        Patch(facecolor=ARCHETYPE_COLOUR["deltaic"],   edgecolor="black",
              label=ARCHETYPE_LABEL["deltaic"]),
        Patch(facecolor=ARCHETYPE_COLOUR["fossil"],    edgecolor="black",
              label=ARCHETYPE_LABEL["fossil"]),
    ]
    ax_b.legend(
        handles=handles, loc="lower right", fontsize=6.5,
        ncol=1, frameon=True, framealpha=0.92,
        title="Capacity-loss bars by archetype",
        title_fontsize=6.8,
    )

    for ext in ("png", "pdf", "svg"):
        out = FIG_DIR / f"Fig9_grace_vs_capacity.{ext}"
        fig.savefig(out, dpi=260, bbox_inches="tight")
        print(f"  wrote {out.relative_to(REPO)}")
    plt.close(fig)


if __name__ == "__main__":
    main()
