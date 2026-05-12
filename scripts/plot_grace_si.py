"""Supplementary figure: 2-panel world map of GRACE + WaterGAP trends 2002-2019.

Produces ``figures/SI/FigS_grace_watergap.{pdf,png}``.  Panel (a): GRACE
JPL RL06.3 mascon LWE thickness trend (cm yr-1) 2002-2019.  Panel (b):
WaterGAP2-2e ISIMIP3b ensemble-mean ``groundwstor`` trend over the same
window, converted to cm water equivalent.  Major subsiding-basin bboxes
are overlaid on both panels so readers can visually locate the regions
reported in Supplementary Table~S4.

Run
---
  python scripts/plot_grace_si.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import cartopy.crs as ccrs
import cartopy.feature as cfeature
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
import numpy as np
import rasterio

REPO = Path(__file__).resolve().parent.parent
GRACE = REPO / "model_output" / "grace" / "grace_trend_2002_2019.tif"
WG    = REPO / "model_output" / "grace" / "watergap_trend_2002_2019.tif"
OUT_DIR = REPO / "figures" / "SI"
OUT_DIR.mkdir(parents=True, exist_ok=True)

BASINS = [
    ("Central Valley",      -122.5, 35.0, -119.0, 40.5),
    ("High Plains",         -104.0, 32.0,  -97.0, 43.0),
    ("Indo-Gangetic",         73.0, 22.0,   90.0, 32.0),
    ("North China Plain",    113.0, 34.0,  120.0, 41.0),
    ("Iran Central",          48.0, 29.0,   60.0, 38.0),
    ("Arabian",               40.0, 20.0,   55.0, 30.0),
]


def _load(path):
    with rasterio.open(path) as src:
        arr = src.read(1).astype(np.float64)
        nd = src.nodata
        t = src.transform
    if nd is not None:
        arr = np.where(arr == nd, np.nan, arr)
    return arr, t


def _plot_panel(ax, arr, title, vmin=-2.0, vmax=2.0):
    ax.set_global()
    ax.add_feature(cfeature.OCEAN, facecolor="#eaf2fb", zorder=0)
    ax.add_feature(cfeature.LAND, facecolor="#f5f3ef", zorder=1)
    ax.add_feature(cfeature.COASTLINE, linewidth=0.4, color="#3a3a3a", zorder=3)
    ax.add_feature(cfeature.BORDERS, linewidth=0.25, color="#8a8a8a", zorder=3)

    norm = TwoSlopeNorm(vmin=vmin, vcenter=0.0, vmax=vmax)
    H, W = arr.shape
    lons = np.linspace(-180, 180, W + 1)
    lats = np.linspace(90, -90, H + 1)
    mesh = ax.pcolormesh(
        lons, lats, arr,
        transform=ccrs.PlateCarree(),
        cmap="RdBu", norm=norm,
        shading="flat", rasterized=True, zorder=2,
    )

    # Basin bboxes
    for name, lo, la, loM, laM in BASINS:
        ax.plot(
            [lo, loM, loM, lo, lo],
            [la, la, laM, laM, la],
            "k-", linewidth=0.6, transform=ccrs.PlateCarree(), zorder=4,
        )
        ax.text(
            (lo + loM) / 2, laM + 0.8, name,
            transform=ccrs.PlateCarree(), fontsize=5.5,
            ha="center", va="bottom", fontweight="bold", zorder=5,
            bbox=dict(boxstyle="round,pad=0.12", facecolor="white",
                      edgecolor="none", alpha=0.85),
        )

    ax.set_title(title, fontsize=10.5, fontweight="bold")
    return mesh


def main():
    grace, _ = _load(GRACE)
    wg, _ = _load(WG)

    fig = plt.figure(figsize=(12, 7))
    proj = ccrs.Robinson()
    ax1 = fig.add_subplot(2, 1, 1, projection=proj)
    ax2 = fig.add_subplot(2, 1, 2, projection=proj)

    m1 = _plot_panel(
        ax1, grace,
        "(a) GRACE/GRACE-FO JPL RL06.3 mascon LWE trend 2002–2019 "
        "(cm yr$^{-1}$ water-equivalent)",
    )
    m2 = _plot_panel(
        ax2, wg,
        "(b) WaterGAP2-2e ISIMIP3b groundwstor trend 2002–2019 "
        "(cm yr$^{-1}$ water-equivalent, 5-GCM ensemble mean)",
    )

    # Shared colorbar
    fig.subplots_adjust(left=0.03, right=0.92, top=0.94, bottom=0.05,
                        hspace=0.12)
    cbar_ax = fig.add_axes([0.93, 0.15, 0.015, 0.7])
    cb = fig.colorbar(m1, cax=cbar_ax)
    cb.set_label("cm yr$^{-1}$ (water-equivalent)", fontsize=9)

    for ext in ("pdf", "png"):
        out = OUT_DIR / f"FigS_grace_watergap.{ext}"
        fig.savefig(out, dpi=220, bbox_inches="tight")
        print(f"  wrote {out.relative_to(REPO)}")
    plt.close(fig)


if __name__ == "__main__":
    main()
