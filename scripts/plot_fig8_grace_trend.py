"""Figure 8: GRACE/GRACE-FO RL06.3 mascon LWE trend 2002-2019.

Single-panel simple map with numerical longitude/latitude axes and NO
in-map annotations (no basin bboxes, no hotspot labels, no title text
layered over the map).  Per-basin numerical values are provided in
Fig.~9 and Supplementary Table~S5 and therefore do not need to be
re-reported here.

Projection: PlateCarree so the x-axis is longitude in degrees and the
y-axis is latitude in degrees.  Colorbar lives in its own GridSpec
row below the map per the project figure-layout rule.

Provenance: GRACE / GRACE-FO JPL RL06.3 v4 mascon LWE thickness, PO.DAAC
granule GRCTellus.JPL.200204_202602.GLO.RL06.3M.MSCNv04CRI.nc.  This is
observational input; the pixel-wise linear slope 2002-2019 is computed
by scripts/grace_watergap_bias.py::grace_trend_cm_per_yr().

Output
------
  figures/nat_commun/Fig8_grace_trend.{pdf,png,svg}

Run
---
  python scripts/plot_fig8_grace_trend.py
"""
from __future__ import annotations

from pathlib import Path

import cartopy.crs as ccrs
import cartopy.feature as cfeature
from cartopy.mpl.gridliner import LongitudeFormatter, LatitudeFormatter
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
import numpy as np
import rasterio

REPO = Path(__file__).resolve().parent.parent
GRACE = REPO / "model_output" / "grace" / "grace_trend_2002_2019.tif"
FIG_DIR = REPO / "figures" / "nat_commun"
FIG_DIR.mkdir(parents=True, exist_ok=True)


def _load(path: Path) -> np.ndarray:
    with rasterio.open(path) as src:
        arr = src.read(1).astype(np.float64)
        nd = src.nodata
    if nd is not None:
        arr = np.where(arr == nd, np.nan, arr)
    return arr


def main():
    trend = _load(GRACE)
    H, W = trend.shape  # 0.5 deg global: 360 x 720

    fig = plt.figure(figsize=(11.0, 5.8))
    gs = fig.add_gridspec(
        nrows=2, ncols=1, height_ratios=[1.0, 0.045],
        left=0.065, right=0.985, top=0.97, bottom=0.10, hspace=0.22,
    )

    ax = fig.add_subplot(gs[0, 0], projection=ccrs.PlateCarree())
    ax.set_extent([-180, 180, -90, 90], crs=ccrs.PlateCarree())
    ax.add_feature(cfeature.OCEAN, facecolor="#eaf2fb", zorder=0)
    ax.add_feature(cfeature.LAND, facecolor="#f5f3ef", zorder=1)
    ax.add_feature(cfeature.COASTLINE, linewidth=0.4, color="#3a3a3a",
                   zorder=3)
    ax.add_feature(cfeature.BORDERS, linewidth=0.2, color="#8a8a8a",
                   zorder=3)

    norm = TwoSlopeNorm(vmin=-2.5, vcenter=0.0, vmax=2.5)
    cmap = plt.get_cmap("RdBu").copy()
    cmap.set_bad(alpha=0)

    lons = np.linspace(-180, 180, W + 1)
    lats = np.linspace(90, -90, H + 1)
    im = ax.pcolormesh(
        lons, lats, np.ma.masked_invalid(trend),
        transform=ccrs.PlateCarree(),
        cmap=cmap, norm=norm, shading="flat", rasterized=True, zorder=2,
    )

    # Numerical longitude/latitude degree tick labels.  Longitude labels
    # are placed on the TOP edge of the map so that no text sits between
    # the map and the colorbar below (user figure-layout preference).
    # Latitude labels remain on the left edge.  No explicit "Longitude"
    # or "Latitude" axis text labels: the degree suffixes (deg E, deg N)
    # on the ticks are self-explanatory.
    x_major = np.arange(-180, 181, 60)
    y_major = np.arange(-90, 91, 30)
    ax.set_xticks(x_major, crs=ccrs.PlateCarree())
    ax.set_yticks(y_major, crs=ccrs.PlateCarree())
    ax.xaxis.set_major_formatter(LongitudeFormatter())
    ax.yaxis.set_major_formatter(LatitudeFormatter())
    # Move x-axis ticks/labels to the top of the map.
    ax.xaxis.tick_top()
    ax.xaxis.set_label_position("top")
    ax.tick_params(axis="both", labelsize=9, direction="out", pad=3)

    # Faint interior gridlines at the same intervals for readability.
    ax.gridlines(
        xlocs=x_major, ylocs=y_major,
        linewidth=0.25, color="0.55", alpha=0.5, zorder=4,
        draw_labels=False,
    )

    # Dedicated colorbar axis (never inside the map extent).
    cax = fig.add_subplot(gs[1, 0])
    cb = fig.colorbar(im, cax=cax, orientation="horizontal", extend="both")
    cb.set_label(
        r"GRACE/GRACE-FO RL06.3 mascon LWE thickness trend  "
        r"(cm yr$^{-1}$ water-equivalent, 2002--2019)",
        fontsize=9,
    )
    cb.ax.tick_params(labelsize=8)

    for ext in ("png", "pdf", "svg"):
        out = FIG_DIR / f"Fig8_grace_trend.{ext}"
        fig.savefig(out, dpi=260, bbox_inches="tight")
        print(f"  wrote {out.relative_to(REPO)}")
    plt.close(fig)


if __name__ == "__main__":
    main()
