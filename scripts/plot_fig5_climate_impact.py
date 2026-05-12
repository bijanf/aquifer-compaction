"""Figure 5: Spatial pattern of climate-driven irreversible aquifer storage loss.

Panel (a): Present-day rate of irreversible compaction from the physics model
           (2010-2014 mean, calibrated against Hasan 2023).
Panel (b): Additional cumulative loss by 2100 under SSP5-8.5 vs SSP1-2.6,
           showing WHERE high-emissions climate change amplifies aquifer damage.

Inputs
------
model_output/physics/hindcast/rate_2010_2014_mean.tif
model_output/physics/ssp/ensemble_cum_2100_ssp585.tif
model_output/physics/ssp/ensemble_cum_2100_ssp126.tif

Output
------
figures/nat_commun/Fig5_climate_impact.{png,pdf,svg}
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm, SymLogNorm
import numpy as np
import rasterio
import cartopy.crs as ccrs
import cartopy.feature as cfeature

REPO = Path(__file__).resolve().parent.parent
PHYS_DIR = REPO / "model_output" / "physics"
FIG_DIR = REPO / "figures" / "nat_commun"
FIG_DIR.mkdir(parents=True, exist_ok=True)

DILATE_ITERS = 3  # conservative: at 0.5 deg native grid, each iteration
                   # spreads values one cell (~55 km); higher iterations
                   # bleed neighbour-max into adjacent ocean cells


def load_halfdeg(path):
    with rasterio.open(path) as src:
        data = src.read(1).astype(np.float64)
        nd = src.nodata
        t = src.transform
    data = np.where(data == nd, np.nan, data)
    return data, t


def dilate_valid(arr, iters=1):
    out = arr.copy()
    for _ in range(iters):
        stack = np.stack([
            np.roll(out, 1, axis=0), np.roll(out, -1, axis=0),
            np.roll(out, 1, axis=1), np.roll(out, -1, axis=1),
        ])
        with np.errstate(invalid="ignore"):
            nbr_max = np.nanmax(stack, axis=0)
        fill = np.isnan(out) & ~np.isnan(nbr_max)
        out = np.where(fill, nbr_max, out)
    return out


def dilate_signed(arr, iters=1):
    out = arr.copy()
    for _ in range(iters):
        stack = np.stack([
            np.roll(out, 1, axis=0), np.roll(out, -1, axis=0),
            np.roll(out, 1, axis=1), np.roll(out, -1, axis=1),
        ])
        with np.errstate(invalid="ignore"):
            nbr = np.nanmax(np.abs(stack), axis=0)
            nbr_sign = np.where(np.nansum(stack, axis=0) >= 0, 1.0, -1.0)
        fill_val = nbr * nbr_sign
        out = np.where(np.isnan(out) & ~np.isnan(fill_val), fill_val, out)
    return out


def style_map(ax):
    ax.add_feature(cfeature.OCEAN, facecolor="#eaf2fb", zorder=0)
    ax.add_feature(cfeature.LAND, facecolor="#e8e4de", zorder=1)
    ax.add_feature(cfeature.COASTLINE, linewidth=0.5, color="#3a3a3a", zorder=3)
    ax.add_feature(cfeature.BORDERS, linewidth=0.3, color="#777777", zorder=3)


def main():
    rate, t = load_halfdeg(PHYS_DIR / "hindcast" / "rate_2010_2014_mean.tif")
    cum585, _ = load_halfdeg(PHYS_DIR / "ssp" / "ensemble_cum_2100_ssp585.tif")
    cum126, _ = load_halfdeg(PHYS_DIR / "ssp" / "ensemble_cum_2100_ssp126.tif")

    rate_pos = np.where(np.isfinite(rate) & (rate > 0), rate, np.nan)
    total_rate_km3 = np.nansum(rate_pos)
    print(f"Present-day rate total: {total_rate_km3:.1f} (raw units at 0.5°)")

    cum585 = np.where(np.isfinite(cum585) & (cum585 > 0), cum585, 0.0)
    cum126 = np.where(np.isfinite(cum126) & (cum126 > 0), cum126, 0.0)
    delta = cum585 - cum126
    delta = np.where(delta == 0, np.nan, delta)
    total_delta = np.nansum(delta)
    print(f"SSP585-SSP126 cumulative delta total: {total_delta:.1f}")
    print(f"  Cells worsened: {np.nansum(delta > 0)}, improved: {np.nansum(delta < 0)}")

    rate_disp = dilate_valid(rate_pos, iters=DILATE_ITERS)
    delta_disp = dilate_signed(delta, iters=DILATE_ITERS)

    H, W = rate_disp.shape
    lons = t.c + np.arange(W + 1) * t.a
    lats = t.f + np.arange(H + 1) * t.e

    fig = plt.figure(figsize=(14, 7.5))
    proj = ccrs.Robinson()

    # Panel (a): present-day rate
    ax1 = fig.add_subplot(1, 2, 1, projection=proj)
    ax1.set_global()
    style_map(ax1)

    cmap_rate = plt.cm.YlOrRd.copy()
    cmap_rate.set_bad(alpha=0)
    vmin_r, vmax_r = 1.0, 55.0

    im1 = ax1.pcolormesh(
        lons, lats, rate_disp,
        transform=ccrs.PlateCarree(),
        cmap=cmap_rate,
        norm=LogNorm(vmin=vmin_r, vmax=vmax_r),
        shading="flat", zorder=2, rasterized=True,
    )
    # Axes-relative inset colorbar — pinned to the panel so the cbar
    # tracks the Robinson globe and never drifts into whitespace below it.
    cax1 = ax1.inset_axes([0.10, -0.12, 0.80, 0.050])
    cb1 = fig.colorbar(im1, cax=cax1, orientation="horizontal", extend="max")
    cb1.set_label("Inelastic compaction rate (m\u00b3 yr\u207b\u00b9 per 0.5\u00b0 cell)",
                  fontsize=8)
    cb1.ax.tick_params(labelsize=7)

    # Panel (b): SSP585 - SSP126 delta
    ax2 = fig.add_subplot(1, 2, 2, projection=proj)
    ax2.set_global()
    style_map(ax2)

    cmap_div = plt.cm.RdBu_r.copy()
    cmap_div.set_bad(alpha=0)
    vmax_d = 15.0
    linthresh = 0.5

    im2 = ax2.pcolormesh(
        lons, lats, delta_disp,
        transform=ccrs.PlateCarree(),
        cmap=cmap_div,
        norm=SymLogNorm(linthresh=linthresh, vmin=-vmax_d, vmax=vmax_d, base=10),
        shading="flat", zorder=2, rasterized=True,
    )

    cax2 = ax2.inset_axes([0.10, -0.12, 0.80, 0.050])
    cb2 = fig.colorbar(im2, cax=cax2, orientation="horizontal", extend="both")
    cb2.set_label(
        "Additional cumulative compaction (m\u00b3 per 0.5\u00b0 cell)",
        fontsize=8,
    )
    cb2.ax.tick_params(labelsize=7)

    # Under-panel strapline with cell counts removed; numbers are in caption.

    # Figure-level title removed; information is in the caption.

    fig.subplots_adjust(left=0.03, right=0.97, top=0.90, bottom=0.16, wspace=0.06)

    for ext in ("png", "pdf", "svg"):
        out = FIG_DIR / f"Fig5_climate_impact.{ext}"
        fig.savefig(out, dpi=220, bbox_inches="tight")
        print(f"  wrote {out}")
    plt.close(fig)


if __name__ == "__main__":
    main()
