"""Main-text Figure 6: Water Hazard Index (WHI) continuous [0,1].

The composite hazard ICWHI (physics-model composite of severity,
uncertainty and climate commitment) is decommissioned; the manuscript
now uses the transparent, RF-free predictor-based index WHI as the
single hazard map.  WHI is the Gini-weighted mean of percentile-
ranked top-4 random-forest predictors:

  WHI = 0.41 * S_nag + 0.25 * (1 - S_AI) + 0.17 * S_irr + 0.17 * S_riv

Each S_. is the percentile rank on the common-valid land domain (38.6 M
2 km cells), the aridity index S_AI is inverted because UNEP P/PET
assigns higher values to wetter cells, and the weights are Gini
importances renormalised to sum to one.

Figure design
-------------
- Single-panel Robinson world map of the continuous [0,1] WHI field.
- Sequential YlOrRd colormap, Normalize(vmin=0, vmax=1).
- Dedicated horizontal colorbar axis below the map (GridSpec slot) per
  the project figure-layout rule -- never overlaps the map.
- NO megacity markers, NO formula box, NO italic explanatory strap --
  the mathematical definition and context belong in the caption.

Output
------
  figures/nat_commun/Fig6_WHI.{pdf,png,svg}

Run
---
  python scripts/compute_icwhi_p.py          # first (produces ICWHI_P.tif)
  python scripts/plot_fig6_whi_main.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import cartopy.crs as ccrs
import cartopy.feature as cfeature
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
import numpy as np
import rasterio

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

CONT_TIF = REPO / "model_output" / "UQ" / "ICWHI_P.tif"
FIG_DIR = REPO / "figures" / "nat_commun"
FIG_DIR.mkdir(parents=True, exist_ok=True)

BLOCK = 20
DILATE_ITERS = 2

def maxpool(arr: np.ndarray, block: int) -> np.ndarray:
    h, w = arr.shape
    nh, nw = h // block, w // block
    a = arr[:nh * block, :nw * block].reshape(nh, block, nw, block)
    with np.errstate(invalid="ignore"):
        return np.nanmax(a, axis=(1, 3))


def dilate_valid(arr: np.ndarray, iters: int = 1) -> np.ndarray:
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


def main():
    if not CONT_TIF.exists():
        raise FileNotFoundError(
            f"{CONT_TIF} missing -- run scripts/compute_icwhi_p.py first."
        )
    with rasterio.open(CONT_TIF) as src:
        arr = src.read(1).astype(np.float32)
        nd = src.nodata
        t = src.transform
    if nd is not None:
        arr = np.where(arr == nd, np.nan, arr)
    arr = np.clip(arr, 0.0, 1.0)

    v = arr[np.isfinite(arr)]
    print(f"  WHI valid pixels: {v.size:,}")
    print(f"  min {v.min():.3f}  p25 {np.percentile(v,25):.3f}  "
          f"p50 {np.percentile(v,50):.3f}  p75 {np.percentile(v,75):.3f}  "
          f"max {v.max():.3f}")
    print(f"  pixels with WHI >= 0.50: {int((v >= 0.50).sum()):,}")
    print(f"  pixels with WHI >= 0.75: {int((v >= 0.75).sum()):,}")

    pool = maxpool(np.where(np.isfinite(arr), arr, np.nan), BLOCK)
    disp = dilate_valid(pool, iters=DILATE_ITERS)

    sh, sw = disp.shape
    lons = t.c + np.arange(sw + 1) * t.a * BLOCK
    lats = t.f + np.arange(sh + 1) * t.e * BLOCK

    # --- Figure with dedicated colorbar slot ---
    fig = plt.figure(figsize=(12, 7.0))
    gs = fig.add_gridspec(
        nrows=2, ncols=1, height_ratios=[1.0, 0.045],
        left=0.03, right=0.97, top=0.965, bottom=0.08, hspace=0.15,
    )

    ax = fig.add_subplot(gs[0, 0], projection=ccrs.Robinson())
    ax.set_global()
    ax.add_feature(cfeature.OCEAN, facecolor="#eaf2fb", zorder=0)
    ax.add_feature(cfeature.LAND, facecolor="#f0ede8", zorder=1)
    ax.add_feature(cfeature.COASTLINE, linewidth=0.5, color="#3a3a3a", zorder=3)
    ax.add_feature(cfeature.BORDERS, linewidth=0.3, color="#888888", zorder=3)

    cmap = plt.get_cmap("YlOrRd").copy()
    cmap.set_bad(alpha=0)
    norm = Normalize(vmin=0.0, vmax=1.0)

    im = ax.pcolormesh(
        lons, lats, np.ma.masked_invalid(disp),
        transform=ccrs.PlateCarree(),
        cmap=cmap, norm=norm,
        shading="flat", zorder=2, rasterized=True,
    )

    # Dedicated colorbar axis.
    cax = fig.add_subplot(gs[1, 0])
    cb = fig.colorbar(im, cax=cax, orientation="horizontal")
    cb.set_label(
        r"WHI  $\in$  [0, 1]  (predictor-based hazard index; "
        r"$0$ = low susceptibility, $1$ = maximum across the four drivers)",
        fontsize=9,
    )
    cb.set_ticks([0.0, 0.25, 0.50, 0.75, 1.0])
    cb.ax.tick_params(labelsize=8)

    for ext in ("png", "pdf", "svg"):
        out = FIG_DIR / f"Fig6_WHI.{ext}"
        fig.savefig(out, dpi=260, bbox_inches="tight")
        print(f"  wrote {out.relative_to(REPO)}")
    plt.close(fig)


if __name__ == "__main__":
    main()
