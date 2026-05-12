"""Two-panel ED figure: regional-alpha reweighted breach map.

Reviewer-#1 response companion plot.  Reads
``model_output/physics/alpha_reweighted_breach.npz`` and renders:

    panel a: global-alpha (=9.0) breach map, the 76% baseline.
    panel b: regional-mixed-alpha breach map, anchor basins outlined.

Both maps are Robinson-projected with a binary breached/not-breached
shading to make the spatial reorganisation under regional-alpha
weighting immediately legible.

Output
------
- figures/nat_commun/FigED_alpha_reweighted_breach.{pdf,png}
"""
from __future__ import annotations

import json
from pathlib import Path

import cartopy.crs as ccrs
import cartopy.feature as cfeature
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np

REPO = Path(__file__).resolve().parents[1]
PHYS_DIR = REPO / "model_output" / "physics"
OUT_DIR = REPO / "figures" / "nat_commun"
OUT_DIR.mkdir(parents=True, exist_ok=True)

try:
    from scripts.figure_style import apply_nature_rcparams
    apply_nature_rcparams()
except Exception:
    pass


def _draw_panel(ax, breached_mask: np.ndarray, lon, lat, letter: str,
                basins=None):
    ax.set_global()
    ax.add_feature(cfeature.OCEAN, facecolor="#eaf2fb", zorder=0)
    ax.add_feature(cfeature.LAND, facecolor="#f5f3ef", zorder=1)
    ax.add_feature(cfeature.COASTLINE, linewidth=0.3, edgecolor="#3a3a3a", zorder=2)

    arr = np.where(breached_mask > 0, 1.0, np.nan)
    cmap = matplotlib.colors.ListedColormap(["#9e2a2b"])
    ax.pcolormesh(
        lon, lat, arr, cmap=cmap, vmin=0.5, vmax=1.5,
        transform=ccrs.PlateCarree(), zorder=3, shading="nearest",
    )
    if basins:
        for name, lo_lo, lo_hi, la_lo, la_hi, alpha in basins:
            ax.add_patch(Rectangle(
                (lo_lo, la_lo), lo_hi - lo_lo, la_hi - la_lo,
                transform=ccrs.PlateCarree(),
                fill=False, edgecolor="#0c2c84", linewidth=0.9, zorder=4,
            ))
    ax.text(-0.005, 1.005, letter, transform=ax.transAxes,
            va="bottom", ha="left", fontsize=11, fontweight="bold")


def main() -> None:
    npz = np.load(PHYS_DIR / "alpha_reweighted_breach.npz")
    baseline = npz["baseline"]
    mixed = npz["regional_mixed"]
    lat = npz["lat"]
    lon = npz["lon"]

    summary = json.loads((PHYS_DIR / "alpha_reweighted_breach.json").read_text())
    base_pct = 100 * summary["baseline"]["fraction_breached"]
    mix_pct = 100 * summary["regional_mixed"]["fraction_breached"]
    low_pct = 100 * summary["uniform_low"]["fraction_breached"]
    high_pct = 100 * summary["uniform_high"]["fraction_breached"]

    basins = [
        (b["name"], b["lon_box"][0], b["lon_box"][1],
         b["lat_box"][0], b["lat_box"][1], b["alpha"])
        for b in summary["regional_mixed"]["basins"]
    ]

    fig = plt.figure(figsize=(10.0, 7.0))
    gs = fig.add_gridspec(
        2, 1, height_ratios=[1.0, 1.0], hspace=0.10,
        left=0.03, right=0.97, top=0.95, bottom=0.07,
    )
    ax_a = fig.add_subplot(gs[0, 0], projection=ccrs.Robinson())
    ax_b = fig.add_subplot(gs[1, 0], projection=ccrs.Robinson())

    _draw_panel(ax_a, baseline, lon, lat, letter="a", basins=None)
    _draw_panel(ax_b, mixed, lon, lat, letter="b", basins=basins)

    for ext in ("pdf", "png"):
        out = OUT_DIR / f"FigED_alpha_reweighted_breach.{ext}"
        fig.savefig(out, dpi=260 if ext == "png" else None, bbox_inches="tight")
        print(f"  wrote {out.relative_to(REPO)}")
    plt.close(fig)


if __name__ == "__main__":
    main()
