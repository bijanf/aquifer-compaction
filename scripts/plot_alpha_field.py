"""Three-panel ED figure of the GP-built regional-alpha field.

Panel a: alpha field on Robinson projection, log color scale [1, 100].
Panel b: 95% CI half-width (uncertainty), log scale.
Panel c: extrapolation mask (cells > 3 sigma Mahalanobis flagged).

Output: figures/nat_commun/FigED_alpha_field.{pdf,png}
"""
from __future__ import annotations

import json
from pathlib import Path

import cartopy.crs as ccrs
import cartopy.feature as cfeature
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm, ListedColormap
from matplotlib.patches import Rectangle
from matplotlib.ticker import FixedLocator, FixedFormatter
import numpy as np
import pandas as pd
import rasterio

REPO = Path(__file__).resolve().parents[1]
ALPHA_FIELD_TIF = REPO / "model_output" / "physics" / "alpha_field_0.5deg.tif"
ALPHA_UNC_TIF = REPO / "model_output" / "physics" / "alpha_field_uncertainty_0.5deg.tif"
EXTRAP_MASK_TIF = REPO / "model_output" / "physics" / "alpha_field_extrapolation_mask.tif"
SUMMARY_JSON = REPO / "model_output" / "physics" / "alpha_field_summary.json"
ANCHORS_CSV = REPO / "data" / "basin_alpha_anchors.csv"
OUT_DIR = REPO / "figures" / "nat_commun"
OUT_DIR.mkdir(parents=True, exist_ok=True)

try:
    from scripts.figure_style import apply_nature_rcparams
    apply_nature_rcparams()
except Exception:
    pass


def _read(path):
    with rasterio.open(path) as src:
        arr = src.read(1).astype(np.float64)
        nd = src.nodata
    if nd is not None:
        arr = np.where(arr == nd, np.nan, arr)
    return arr


def main() -> None:
    alpha = _read(ALPHA_FIELD_TIF)
    unc = _read(ALPHA_UNC_TIF)
    extrap = _read(EXTRAP_MASK_TIF).astype(np.float32)
    extrap = np.where(extrap == 255, np.nan, extrap)
    summary = json.loads(SUMMARY_JSON.read_text())
    anchors = pd.read_csv(ANCHORS_CSV)

    lat = np.linspace(89.75, -89.75, 360)
    lon = np.linspace(-179.75, 179.75, 720)

    # Layout: 3 stacked maps with a thin colorbar column.  Figure is sized so
    # that, when included at width=0.78\linewidth in a single-column page,
    # each panel is large enough that the per-cell 0.5 deg structure is
    # legible.  Vertical spacing kept tight to maximise panel height.
    fig = plt.figure(figsize=(8.4, 10.5))
    gs = fig.add_gridspec(
        3, 2, height_ratios=[1.0, 1.0, 1.0], width_ratios=[1.0, 0.022],
        hspace=0.06, wspace=0.025,
        left=0.04, right=0.93, top=0.99, bottom=0.04,
    )

    def _panel_letter(ax, letter):
        ax.text(-0.005, 1.005, letter, transform=ax.transAxes,
                va="bottom", ha="left", fontsize=11, fontweight="bold")

    def _style_log_cbar(cb, ticks, label):
        cb.set_ticks(ticks)
        cb.ax.set_yticklabels([f"{t:g}" for t in ticks])
        cb.ax.tick_params(labelsize=8, length=3, width=0.5,
                          direction="out", pad=2)
        cb.outline.set_linewidth(0.5)
        cb.set_label(label, fontsize=9, labelpad=4, rotation=90)

    # Panel a: alpha field
    ax_a = fig.add_subplot(gs[0, 0], projection=ccrs.Robinson())
    ax_a.set_global()
    ax_a.add_feature(cfeature.OCEAN, facecolor="#eaf2fb", zorder=0)
    ax_a.add_feature(cfeature.LAND, facecolor="#f5f3ef", zorder=1)
    ax_a.add_feature(cfeature.COASTLINE, linewidth=0.3, edgecolor="#3a3a3a", zorder=2)
    pc_a = ax_a.pcolormesh(
        lon, lat, alpha, cmap="cividis", shading="nearest",
        norm=LogNorm(vmin=1, vmax=50),
        transform=ccrs.PlateCarree(), zorder=3,
    )
    for _, r in anchors.iterrows():
        ax_a.add_patch(Rectangle(
            (r.lon_min, r.lat_min), r.lon_max - r.lon_min, r.lat_max - r.lat_min,
            transform=ccrs.PlateCarree(),
            fill=False, edgecolor="#9e2a2b", linewidth=0.6, zorder=4,
        ))
    _panel_letter(ax_a, "a")
    cax_a = fig.add_subplot(gs[0, 1])
    cb_a = fig.colorbar(pc_a, cax=cax_a)
    _style_log_cbar(cb_a, [1, 3, 10, 30, 50], r"$\alpha$")

    # Panel b: uncertainty (95% CI half-width on alpha)
    ax_b = fig.add_subplot(gs[1, 0], projection=ccrs.Robinson())
    ax_b.set_global()
    ax_b.add_feature(cfeature.OCEAN, facecolor="#eaf2fb", zorder=0)
    ax_b.add_feature(cfeature.LAND, facecolor="#f5f3ef", zorder=1)
    ax_b.add_feature(cfeature.COASTLINE, linewidth=0.3, edgecolor="#3a3a3a", zorder=2)
    valid_unc = np.where(np.isfinite(unc) & (unc > 0), unc, np.nan)
    pc_b = ax_b.pcolormesh(
        lon, lat, valid_unc, cmap="magma_r", shading="nearest",
        norm=LogNorm(vmin=0.5, vmax=50),
        transform=ccrs.PlateCarree(), zorder=3,
    )
    _panel_letter(ax_b, "b")
    cax_b = fig.add_subplot(gs[1, 1])
    cb_b = fig.colorbar(pc_b, cax=cax_b)
    _style_log_cbar(cb_b, [0.5, 1, 3, 10, 30, 50], r"$\Delta\alpha_{95}$")

    # Panel c: extrapolation mask.  Ocean and land basemap colours bumped
    # to a more saturated pale-blue and clean off-white, and the
    # extrapolation cells re-coloured to a warm brown that contrasts
    # strongly with both basemap layers and with the teal in-distribution
    # fill.
    ax_c = fig.add_subplot(gs[2, 0], projection=ccrs.Robinson())
    ax_c.set_global()
    ax_c.add_feature(cfeature.OCEAN, facecolor="#cfe1f4", zorder=0)
    ax_c.add_feature(cfeature.LAND, facecolor="#f5f3ef", zorder=1)
    ax_c.add_feature(cfeature.COASTLINE, linewidth=0.3, edgecolor="#3a3a3a", zorder=2)
    cmap_extrap = ListedColormap(["#a86a3e", "#1b7c83"])
    pc_c = ax_c.pcolormesh(
        lon, lat, extrap, cmap=cmap_extrap, vmin=-0.5, vmax=1.5,
        shading="nearest", transform=ccrs.PlateCarree(), zorder=3,
    )
    _panel_letter(ax_c, "c")
    fig.add_subplot(gs[2, 1]).axis("off")
    from matplotlib.patches import Patch
    handles = [
        Patch(facecolor="#1b7c83", edgecolor="none", label="in-distribution"),
        Patch(facecolor="#a86a3e", edgecolor="none", label=r"extrapolation ($\alpha=9$)"),
    ]
    ax_c.legend(
        handles=handles, loc="lower center",
        bbox_to_anchor=(0.5, 0.005), ncol=2, fontsize=8,
        frameon=False, handlelength=1.5, handletextpad=0.5, columnspacing=2.0,
    )

    for ext in ("pdf", "png"):
        out = OUT_DIR / f"FigED_alpha_field.{ext}"
        fig.savefig(out, dpi=260 if ext == "png" else None, bbox_inches="tight")
        print(f"  wrote {out.relative_to(REPO)}")
    plt.close(fig)


if __name__ == "__main__":
    main()
