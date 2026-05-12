"""
Cross-validate the global storage-capacity-loss map against NASA GRACE/GRACE-FO
total water storage (TWS) trends (2002-2024) for 7 major aquifer systems.

Reuses GRACE download and trend computation from grace_crossval.py, but
operates on the global q50 storage-loss raster and validates across:
  Central Valley, Ogallala/High Plains, North China Plain,
  Indo-Gangetic Basin, Tigris-Euphrates, Southern Europe, Great Artesian Basin.

Requires: Earthdata credentials in ~/.netrc
"""

import json
import sys
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import rasterio
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config import REPO_ROOT, OUTPUT_DIR

from grace_crossval import download_grace, compute_grace_trend

warnings.filterwarnings("ignore", category=RuntimeWarning)

FIGURES_DIR = REPO_ROOT / "figures"
STORAGE_LOSS_Q50 = OUTPUT_DIR / "UQ" / "GLOBAL_storage_loss_q50.tif"

AQUIFERS = {
    "Central Valley": {"bbox": (-122.5, 34.5, -118.5, 40.5)},
    "Ogallala / High Plains": {"bbox": (-104.0, 31.0, -96.0, 43.0)},
    "North China Plain": {"bbox": (112.0, 33.0, 120.0, 41.0)},
    "Indo-Gangetic Basin": {"bbox": (68.0, 23.0, 82.0, 32.0)},
    "Tigris-Euphrates": {"bbox": (38.0, 29.0, 50.0, 38.0)},
    "Southern Europe": {"bbox": (0.0, 37.0, 16.0, 46.0)},
    "Great Artesian Basin": {"bbox": (136.0, -30.0, 150.0, -22.0)},
}


def load_storage_loss_1deg():
    """
    Load the global 0.02-deg storage-loss grid and aggregate to 1-degree cells.
    Returns (agg_grid, agg_lons, agg_lats).
    """
    with rasterio.open(STORAGE_LOSS_Q50) as src:
        data = src.read(1).astype(np.float64)
        data[data == src.nodata] = np.nan
        bounds = src.bounds

    res_orig = 0.02
    factor = int(round(1.0 / res_orig))

    ny_out = int(np.ceil(data.shape[0] / factor))
    nx_out = int(np.ceil(data.shape[1] / factor))
    agg = np.full((ny_out, nx_out), np.nan)

    for j in range(ny_out):
        for i in range(nx_out):
            block = data[j * factor:(j + 1) * factor, i * factor:(i + 1) * factor]
            finite = block[np.isfinite(block)]
            if len(finite) > 0:
                agg[j, i] = np.nansum(block)

    lons_out = np.arange(bounds.left + 0.5, bounds.right, 1.0)[:nx_out]
    lats_out = np.arange(bounds.top - 0.5, bounds.bottom, -1.0)[:ny_out]

    return agg, lons_out, lats_out


def match_grids(grace_trend, grace_lons, grace_lats, sl_agg, sl_lons, sl_lats, bbox):
    """
    Extract matching pixels within a bounding box from both grids.
    Returns (grace_vals, sl_vals) as 1D arrays.
    """
    lon_min, lat_min, lon_max, lat_max = bbox

    si = np.where((sl_lons >= lon_min) & (sl_lons <= lon_max))[0]
    sj = np.where((sl_lats >= lat_min) & (sl_lats <= lat_max))[0]

    g_vals, s_vals = [], []
    for jj in sj:
        for ii in si:
            sv = sl_agg[jj, ii]
            if not np.isfinite(sv) or sv <= 0:
                continue
            slon, slat = sl_lons[ii], sl_lats[jj]
            gi_mask = (grace_lons >= slon - 0.5) & (grace_lons <= slon + 0.5)
            gj_mask = (grace_lats >= slat - 0.5) & (grace_lats <= slat + 0.5)
            grace_block = grace_trend[np.ix_(gj_mask, gi_mask)]
            gv = np.nanmean(grace_block)
            if np.isfinite(gv):
                g_vals.append(gv)
                s_vals.append(sv)

    return np.array(g_vals), np.array(s_vals)


def compute_aquifer_stats(grace_trend, grace_lons, grace_lats,
                          sl_agg, sl_lons, sl_lats):
    """Compute per-aquifer correlation statistics."""
    all_stats = {}
    for name, info in AQUIFERS.items():
        gv, sv = match_grids(
            grace_trend, grace_lons, grace_lats,
            sl_agg, sl_lons, sl_lats,
            info["bbox"],
        )
        if len(gv) < 5:
            all_stats[name] = {"n": int(len(gv)), "pearson_r": None,
                               "spearman_rho": None}
            continue

        r_p, p_p = stats.pearsonr(gv, sv)
        rho_s, p_s = stats.spearmanr(gv, sv)
        all_stats[name] = {
            "n": int(len(gv)),
            "pearson_r": round(float(r_p), 4),
            "pearson_p": round(float(p_p), 6),
            "spearman_rho": round(float(rho_s), 4),
            "spearman_p": round(float(p_s), 6),
        }
    return all_stats


def plot_crossval_figure(grace_trend, grace_lons, grace_lats,
                         sl_agg, sl_lons, sl_lats, all_stats):
    """
    7-panel scatter with a map inset showing aquifer locations.
    """
    try:
        import cartopy.crs as ccrs
        import cartopy.feature as cfeature
        has_cartopy = True
    except ImportError:
        has_cartopy = False

    fig = plt.figure(figsize=(18, 14))

    # Map inset at top
    if has_cartopy:
        ax_map = fig.add_axes([0.1, 0.72, 0.8, 0.25],
                              projection=ccrs.Robinson())
        ax_map.set_global()
        ax_map.add_feature(cfeature.LAND, facecolor="#e8e8e8")
        ax_map.add_feature(cfeature.COASTLINE, linewidth=0.5)
        ax_map.add_feature(cfeature.BORDERS, linewidth=0.3, linestyle=":")
    else:
        ax_map = fig.add_axes([0.1, 0.72, 0.8, 0.25])

    colors = plt.cm.tab10(np.linspace(0, 1, len(AQUIFERS)))

    for idx, (name, info) in enumerate(AQUIFERS.items()):
        lon_min, lat_min, lon_max, lat_max = info["bbox"]
        cx, cy = (lon_min + lon_max) / 2, (lat_min + lat_max) / 2
        if has_cartopy:
            from matplotlib.patches import Rectangle
            ax_map.add_patch(Rectangle(
                (lon_min, lat_min), lon_max - lon_min, lat_max - lat_min,
                transform=ccrs.PlateCarree(),
                facecolor=colors[idx], alpha=0.4, edgecolor=colors[idx],
                linewidth=1.5,
            ))
            ax_map.text(cx, cy, str(idx + 1), transform=ccrs.PlateCarree(),
                        ha="center", va="center", fontsize=9, fontweight="bold",
                        color="k",
                        bbox=dict(boxstyle="round,pad=0.15", fc="white", alpha=0.7))
        else:
            from matplotlib.patches import Rectangle
            ax_map.add_patch(Rectangle(
                (lon_min, lat_min), lon_max - lon_min, lat_max - lat_min,
                facecolor=colors[idx], alpha=0.4, edgecolor=colors[idx],
                linewidth=1.5,
            ))
            ax_map.text(cx, cy, str(idx + 1), ha="center", va="center",
                        fontsize=9, fontweight="bold")

    if not has_cartopy:
        ax_map.set_xlim(-180, 180)
        ax_map.set_ylim(-60, 90)

    ax_map.set_title("Aquifer locations", fontsize=12, fontweight="bold")

    # 7 scatter panels in 2 rows below the map
    gs = fig.add_gridspec(2, 4, left=0.06, right=0.97, bottom=0.04,
                          top=0.65, hspace=0.35, wspace=0.35)

    for idx, (name, info) in enumerate(AQUIFERS.items()):
        row, col = divmod(idx, 4)
        ax = fig.add_subplot(gs[row, col])

        gv, sv = match_grids(
            grace_trend, grace_lons, grace_lats,
            sl_agg, sl_lons, sl_lats,
            info["bbox"],
        )

        st = all_stats[name]

        if len(gv) < 5:
            ax.text(0.5, 0.5, f"{name}\nn<5 matched pixels",
                    ha="center", va="center", transform=ax.transAxes, fontsize=9)
            ax.set_title(f"({idx+1}) {name}", fontsize=10, fontweight="bold",
                         color=colors[idx])
            continue

        ax.scatter(gv, sv, s=16, alpha=0.55, color=colors[idx],
                   edgecolor="k", linewidth=0.3)

        if len(gv) > 2:
            z = np.polyfit(gv, sv, 1)
            xfit = np.linspace(gv.min(), gv.max(), 50)
            ax.plot(xfit, np.polyval(z, xfit), "k-", linewidth=1.0)

        ax.set_xlabel("GRACE TWS trend [cm/yr]", fontsize=8)
        ax.set_ylabel(r"permanent aquifer storage-capacity loss [km$^3$]",
                      fontsize=8)
        ax.set_title(f"({idx+1}) {name}", fontsize=10, fontweight="bold",
                     color=colors[idx])
        ax.tick_params(labelsize=7)

        ax.annotate(
            f"r = {st['pearson_r']:.3f}  (p={st['pearson_p']:.2e})\n"
            f"\u03c1 = {st['spearman_rho']:.3f}  (p={st['spearman_p']:.2e})\n"
            f"n = {st['n']}",
            xy=(0.05, 0.95), xycoords="axes fraction",
            va="top", fontsize=8,
            bbox=dict(boxstyle="round,pad=0.3", fc="wheat", alpha=0.7),
        )

    fig.suptitle(
        "GRACE TWS trend vs permanent aquifer storage-capacity loss\n"
        "(7 major aquifer systems, 1\u00b0 aggregation)",
        fontsize=14, fontweight="bold", y=0.99,
    )

    for fmt in ("png", "pdf"):
        fig.savefig(FIGURES_DIR / f"grace_crossval_global.{fmt}",
                    dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("Saved grace_crossval_global.{png,pdf}")


def main():
    print("=" * 60)
    print("Global GRACE cross-validation (7 aquifer systems)")
    print("=" * 60)

    nc_path = download_grace()

    print("\nComputing GRACE TWS trends ...")
    trend, lons, lats = compute_grace_trend(nc_path)
    finite_pct = np.isfinite(trend).sum() / trend.size * 100
    print(f"  Grid: {trend.shape}, {finite_pct:.1f}% finite trend pixels")

    print("\nAggregating global storage-loss grid to 1 degree ...")
    sl_agg, sl_lons, sl_lats = load_storage_loss_1deg()
    finite_sl = np.isfinite(sl_agg).sum()
    print(f"  Aggregated grid: {sl_agg.shape}, {finite_sl} finite cells")

    print("\nComputing per-aquifer statistics ...")
    all_stats = compute_aquifer_stats(trend, lons, lats, sl_agg, sl_lons, sl_lats)

    print("\nGenerating 7-panel figure ...")
    plot_crossval_figure(trend, lons, lats, sl_agg, sl_lons, sl_lats, all_stats)

    sig_count = sum(
        1 for st in all_stats.values()
        if st.get("pearson_p") is not None and st["pearson_p"] < 0.05
    )
    headline = (
        f"In {sig_count} of {len(AQUIFERS)} major aquifers the model's "
        f"storage-loss estimate correlates with independent GRACE TWS "
        f"trend at p<0.05"
    )

    summary = {
        "grace_source": "JPL GRACE/GRACE-FO mascon RL06.3 CRI v4",
        "storage_loss_source": str(STORAGE_LOSS_Q50),
        "aggregation": "1 degree",
        "n_aquifers": len(AQUIFERS),
        "n_significant_p05": sig_count,
        "headline": headline,
        "aquifer_stats": all_stats,
    }
    summary_path = FIGURES_DIR / "grace_crossval_global_summary.json"
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSaved {summary_path.name}")

    print("\n--- Per-aquifer results ---")
    for name, st in all_stats.items():
        if st.get("pearson_r") is not None:
            print(f"  {name}: r={st['pearson_r']:.3f}, "
                  f"rho={st['spearman_rho']:.3f}, n={st['n']}, "
                  f"p_pearson={st['pearson_p']:.2e}")
        else:
            print(f"  {name}: insufficient data (n={st['n']})")
    print(f"\n{headline}")


if __name__ == "__main__":
    main()
