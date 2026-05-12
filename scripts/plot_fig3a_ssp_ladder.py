"""Figure 3a: Single representative RF prediction map (Tier-1 SSP5-8.5).

Shows the spatial pattern of the random-forest storage-loss prediction
under the Tier-1 full cascade for SSP5-8.5. All 9 (3 tiers x 3 SSPs)
maps are visually identical — this single panel captures the spatial
pattern while Fig 3b proves the quantitative flatness across SSPs.

Output: figures/nat_commun/Fig3a_ssp_ladder.{png,pdf,svg}
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
import numpy as np
import rasterio
import cartopy.crs as ccrs
import cartopy.feature as cfeature

REPO = Path(__file__).resolve().parent.parent
CASCADE_DIR = REPO / "model_output" / "UQ" / "ssp_cascade"
FIG_DIR = REPO / "figures" / "nat_commun"
FIG_DIR.mkdir(parents=True, exist_ok=True)

DOWNSAMPLE = 20
DILATE_ITERS = 3  # conservative: neighbour-max spreads into ocean at higher iters
VMIN, VMAX = 1e4, 2e5


def maxpool(arr, block):
    h, w = arr.shape
    nh, nw = h // block, w // block
    a = arr[:nh * block, :nw * block].reshape(nh, block, nw, block)
    with np.errstate(invalid="ignore"):
        return np.nanmax(a, axis=(1, 3))


def dilate_valid(arr, iters=1):
    out = arr.copy()
    for _ in range(iters):
        stack = np.stack([
            np.roll(out, 1, axis=0), np.roll(out, -1, axis=0),
            np.roll(out, 1, axis=1), np.roll(out, -1, axis=1),
        ])
        with np.errstate(invalid="ignore"):
            nbr_max = np.nanmax(stack, axis=0)
        out = np.where(np.isnan(out) & ~np.isnan(nbr_max), nbr_max, out)
    return out


def load_mean(ssp: str, ens: str):
    p = CASCADE_DIR / f"GLOBAL_storage_loss_{ssp}_{ens}_mean.tif"
    if not p.exists():
        return None, None, None
    with rasterio.open(p) as src:
        data = src.read(1)
        t = src.transform
        nd = src.nodata
    if nd is not None:
        data = np.where(data == nd, np.nan, data)
    data = np.where(np.isfinite(data) & (data > 0), data, np.nan).astype(np.float32)
    agg = maxpool(data, DOWNSAMPLE)
    agg = dilate_valid(agg, iters=DILATE_ITERS)
    sh, sw = agg.shape
    lons = t.c + np.arange(sw + 1) * t.a * DOWNSAMPLE
    lats = t.f + np.arange(sh + 1) * t.e * DOWNSAMPLE
    return agg, lons, lats


def main():
    data, lons, lats = load_mean("ssp585", "tier1")
    if data is None:
        print("Data not found for tier1 ssp585")
        return

    fig = plt.figure(figsize=(10, 5.5))
    ax = fig.add_subplot(1, 1, 1, projection=ccrs.Robinson())
    ax.set_global()
    ax.add_feature(cfeature.OCEAN, facecolor="#eaf2fb", zorder=0)
    ax.add_feature(cfeature.LAND, facecolor="#e8e4de", zorder=1)
    ax.add_feature(cfeature.COASTLINE, linewidth=0.4, color="#3a3a3a", zorder=3)
    ax.add_feature(cfeature.BORDERS, linewidth=0.25, color="#888888", zorder=3)

    cmap = plt.cm.YlOrRd.copy()
    cmap.set_bad(alpha=0)

    im = ax.pcolormesh(
        lons, lats, data,
        transform=ccrs.PlateCarree(),
        cmap=cmap,
        norm=LogNorm(vmin=VMIN, vmax=VMAX),
        shading="flat",
        rasterized=True,
        zorder=2,
    )

    # Colorbar in dedicated strip below map; italic note placed BELOW
    # the colorbar using fig-coords so labels do not collide.
    cax = fig.add_axes([0.20, 0.13, 0.60, 0.022])
    cbar = fig.colorbar(im, cax=cax, orientation="horizontal", extend="both")
    cbar.set_label(
        "Peak storage loss (m$^3$ yr$^{-1}$ per pixel, max-pooled + dilated)",
        fontsize=9,
    )
    cbar.ax.tick_params(labelsize=8)

    # Title and italic strapline removed; information is in the caption.

    fig.subplots_adjust(left=0.03, right=0.97, top=0.92, bottom=0.22)

    for ext in ("png", "pdf", "svg"):
        out = FIG_DIR / f"Fig3a_ssp_ladder.{ext}"
        fig.savefig(out, dpi=220, bbox_inches="tight")
        print(f"  wrote {out}")
    plt.close(fig)


if __name__ == "__main__":
    main()
