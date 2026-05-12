"""Figure 3c: cascade attribution under SSP5-8.5.

Delta = Tier-1_cascade_mean - NEX-GDDP_climate-only_mean   (both for SSP585)

This isolates the contribution from the demographic (pop ratio) +
demand (WaterGAP2-2e withdrawal anomaly) cascade, because the only
predictor-perturbation difference between those two ensembles is the
pop + demand multiplicative modifiers. Regions where Tier-1 exceeds
NEX-GDDP are those where the cascade amplifies climate-only storage
loss; regions where Tier-1 is smaller indicate demand relief.

This is the POLICY figure.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm, SymLogNorm
import numpy as np
import rasterio
import cartopy.crs as ccrs
import cartopy.feature as cfeature

REPO = Path(__file__).resolve().parent.parent
CASCADE_DIR = REPO / "model_output" / "UQ" / "ssp_cascade"
FIG_DIR = REPO / "figures" / "nat_commun"
FIG_DIR.mkdir(parents=True, exist_ok=True)

DOWNSAMPLE = 20  # max-pool block = 0.4 deg display cell; matches Fig 3a
DILATE_ITERS = 3  # conservative: neighbour-max spreads into ocean at higher iters
# Symmetric log scale for delta around zero, threshold = 1e4 m^3/yr
LINTHRESH = 1e3
VMAX = 2e5   # signed m^3/yr per native pixel (max-pooled + dilated)


def read_masked(path):
    with rasterio.open(path) as src:
        data = src.read(1).astype(np.float64)
        nd = src.nodata
        t = src.transform
    data = np.where(data == nd, 0.0, data)
    data = np.where(data < 0, 0.0, data)
    return data, t


def main():
    tier1_p = CASCADE_DIR / "GLOBAL_storage_loss_ssp585_tier1_mean.tif"
    nex_p = CASCADE_DIR / "GLOBAL_storage_loss_ssp585_nex_mean.tif"
    if not (tier1_p.exists() and nex_p.exists()):
        print(f"missing input(s): {tier1_p.exists()=}, {nex_p.exists()=}", flush=True)
        return

    t1, transf = read_masked(tier1_p)
    nx, _ = read_masked(nex_p)
    delta = t1 - nx  # m^3/yr per pixel

    # Global totals
    total_t1 = t1.sum() / 1e9
    total_nx = nx.sum() / 1e9
    total_d = delta.sum() / 1e9
    print(f"SSP585 Tier-1_cascade = {total_t1:.3f} km3/yr")
    print(f"SSP585 NEX-GDDP       = {total_nx:.3f} km3/yr")
    print(f"SSP585 cascade delta  = {total_d:.3f} km3/yr")

    # Signed max-pool: take the element with largest |value| per block,
    # preserving sign.  Then dilate for visibility.
    H, W = delta.shape
    Hn = (H // DOWNSAMPLE) * DOWNSAMPLE
    Wn = (W // DOWNSAMPLE) * DOWNSAMPLE
    blk = delta[:Hn, :Wn].reshape(Hn // DOWNSAMPLE, DOWNSAMPLE,
                                    Wn // DOWNSAMPLE, DOWNSAMPLE)
    abs_max = np.nanmax(np.abs(blk), axis=(1, 3))
    sign = np.where(np.nansum(blk, axis=(1, 3)) >= 0, 1.0, -1.0)
    sub = abs_max * sign
    sub = np.where(sub == 0.0, np.nan, sub)
    # Dilate for visibility (same as Fig 3a).
    for _ in range(DILATE_ITERS):
        stack = np.stack([
            np.roll(sub, 1, axis=0), np.roll(sub, -1, axis=0),
            np.roll(sub, 1, axis=1), np.roll(sub, -1, axis=1),
        ])
        with np.errstate(invalid="ignore"):
            nbr = np.nanmax(np.abs(stack), axis=0)
            nbr_sign = np.where(np.nansum(stack, axis=0) >= 0, 1, -1)
        fill = nbr * nbr_sign
        sub = np.where(np.isnan(sub) & ~np.isnan(fill), fill, sub)
    sh, sw = sub.shape
    lons = transf.c + np.arange(sw + 1) * transf.a * DOWNSAMPLE
    lats = transf.f + np.arange(sh + 1) * transf.e * DOWNSAMPLE

    fig = plt.figure(figsize=(11.5, 6.0))
    ax = fig.add_subplot(1, 1, 1, projection=ccrs.Robinson())
    ax.set_global()
    ax.add_feature(cfeature.OCEAN, facecolor="#f7fbfd", zorder=0)
    ax.add_feature(cfeature.LAND, facecolor="#fafafa", zorder=1)
    ax.add_feature(cfeature.COASTLINE, linewidth=0.3, color="#666666", zorder=3)
    ax.add_feature(cfeature.BORDERS, linewidth=0.2, color="#aaaaaa", zorder=3)

    cmap = plt.cm.RdBu_r.copy()
    cmap.set_bad(alpha=0)
    norm = SymLogNorm(linthresh=LINTHRESH, vmin=-VMAX, vmax=VMAX, base=10)

    im = ax.pcolormesh(lons, lats, sub,
                         transform=ccrs.PlateCarree(),
                         cmap=cmap, norm=norm,
                         shading="flat", zorder=2,
                         rasterized=True)

    cax = fig.add_axes([0.15, 0.08, 0.7, 0.024])
    cb = fig.colorbar(im, cax=cax, orientation="horizontal", extend="both")
    cb.set_label(
        "SSP5-8.5 cascade delta: Tier-1 $-$ NEX-GDDP (m$^3$ yr$^{-1}$, max-pooled + dilated)",
        fontsize=9,
    )
    import matplotlib.ticker as mticker
    cb.set_ticks([-1e5, -1e4, -1e3, 0, 1e3, 1e4, 1e5])
    cb.set_ticklabels(["$-10^5$", "$-10^4$", "$-10^3$", "0", "$10^3$", "$10^4$", "$10^5$"])
    cb.ax.tick_params(labelsize=7)

    # Title and global-headline strap removed; information is in the caption.

    for ext in ("png", "pdf", "svg"):
        out = FIG_DIR / f"Fig3c_cascade_attribution.{ext}"
        fig.savefig(out, dpi=220, bbox_inches="tight")
        print(f"  wrote {out}")
    plt.close(fig)


if __name__ == "__main__":
    main()
