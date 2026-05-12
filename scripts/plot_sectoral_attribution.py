"""Two-panel ED figure for sectoral attribution of cumulative storage loss.

Panel a: Robinson-projection map of irrigation-attributed cumulative
inelastic storage-capacity loss (1901-2014, regional-alpha calibration),
log color scale; per 0.5 deg cell, km3 water-equivalent.

Panel b: Top-15 countries stacked horizontal bar (irrigation, domestic,
industrial), ordered by total cumulative loss.

Output: figures/nat_commun/FigED_sectoral_attribution.{pdf,png}
"""
from __future__ import annotations

from pathlib import Path

import cartopy.crs as ccrs
import cartopy.feature as cfeature
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
import numpy as np
import pandas as pd
import rasterio

REPO = Path(__file__).resolve().parents[1]
IRR_TIF = REPO / "model_output" / "sectoral" / "irrigation_attributed_loss_km3.tif"
CSV = REPO / "model_output" / "sectoral" / "country_sector_loss.csv"
OUT_DIR = REPO / "figures" / "nat_commun"
OUT_DIR.mkdir(parents=True, exist_ok=True)

try:
    from scripts.figure_style import apply_nature_rcparams
    apply_nature_rcparams()
except Exception:
    pass


def main() -> None:
    with rasterio.open(IRR_TIF) as src:
        irr = src.read(1).astype(np.float64)
    irr = np.where(irr <= 0, np.nan, irr)
    df = pd.read_csv(CSV).sort_values("total_km3", ascending=False).head(15)

    lat = np.linspace(89.75, -89.75, 360)
    lon = np.linspace(-179.75, 179.75, 720)

    fig = plt.figure(figsize=(9.0, 9.6))
    gs = fig.add_gridspec(
        2, 1, height_ratios=[0.85, 1.05], hspace=0.18,
        left=0.06, right=0.96, top=0.98, bottom=0.06,
    )

    # Panel a: map with a thin colorbar inset along the bottom-centre.
    ax_map = fig.add_subplot(gs[0, 0], projection=ccrs.Robinson())
    ax_map.set_global()
    ax_map.add_feature(cfeature.OCEAN, facecolor="#cfe1f4", zorder=0)
    ax_map.add_feature(cfeature.LAND, facecolor="#f5f3ef", zorder=1)
    ax_map.add_feature(cfeature.COASTLINE, linewidth=0.3,
                       edgecolor="#3a3a3a", zorder=2)
    # Dilate per-cell values with a 2-iteration neighbour-max so 0.5 deg
    # cells are visible at the rendered Robinson resolution (other ED
    # global maps in this paper apply the same trick).
    irr_dil = irr.copy()
    finite_mask = np.isfinite(irr_dil)
    for _ in range(2):
        from scipy.ndimage import maximum_filter
        max_filt = maximum_filter(np.where(finite_mask, irr_dil, 0.0),
                                  size=3, mode="nearest")
        new_mask = (max_filt > 0)
        irr_dil = np.where(new_mask & ~finite_mask, max_filt, irr_dil)
        finite_mask = finite_mask | new_mask

    pc = ax_map.pcolormesh(
        lon, lat, irr_dil, cmap="YlOrBr", shading="nearest",
        norm=LogNorm(vmin=1e-4, vmax=1e0),
        transform=ccrs.PlateCarree(), zorder=3,
    )
    ax_map.text(-0.005, 1.005, "a", transform=ax_map.transAxes,
                va="bottom", ha="left", fontsize=11, fontweight="bold")

    # Inset colorbar at bottom of map axes, outside the map extent.
    pos = ax_map.get_position()
    cax = fig.add_axes([pos.x0 + 0.18 * pos.width,
                        pos.y0 - 0.025,
                        0.64 * pos.width, 0.012])
    cb = fig.colorbar(pc, cax=cax, orientation="horizontal")
    cb.set_label(r"irrigation-attributed loss (km$^3$ per 0.5$^\circ$ cell)",
                 fontsize=9, labelpad=2)
    cb.ax.tick_params(labelsize=8, length=3, width=0.5,
                      direction="out", pad=2)
    cb.outline.set_linewidth(0.5)

    ax_bar = fig.add_subplot(gs[1, 0])
    countries = df["country"].tolist()[::-1]
    irr_v = df["irrigation_km3"].values[::-1]
    dom_v = df["domestic_km3"].values[::-1]
    ind_v = df["industrial_km3"].values[::-1]
    y = np.arange(len(countries))
    ax_bar.barh(y, irr_v, color="#a86a3e", edgecolor="none",
                label="irrigation")
    ax_bar.barh(y, dom_v, left=irr_v, color="#1b7c83",
                edgecolor="none", label="domestic")
    ax_bar.barh(y, ind_v, left=irr_v + dom_v, color="#5a4e8c",
                edgecolor="none", label="industrial")
    ax_bar.set_yticks(y)
    ax_bar.set_yticklabels(countries, fontsize=8)
    ax_bar.set_xlabel(r"cumulative inelastic loss 1901--2014 (km$^3$)",
                      fontsize=9)
    ax_bar.tick_params(axis="x", labelsize=8)
    ax_bar.spines["top"].set_visible(False)
    ax_bar.spines["right"].set_visible(False)
    ax_bar.legend(loc="lower right", frameon=False, fontsize=8,
                  handlelength=1.5, handletextpad=0.5)
    ax_bar.text(-0.06, 1.02, "b", transform=ax_bar.transAxes,
                va="bottom", ha="left", fontsize=11, fontweight="bold")

    for ext in ("pdf", "png"):
        out = OUT_DIR / f"FigED_sectoral_attribution.{ext}"
        fig.savefig(out, dpi=260 if ext == "png" else None,
                    bbox_inches="tight")
        print(f"  wrote {out.relative_to(REPO)}")
    plt.close(fig)


if __name__ == "__main__":
    main()
