"""
Cross-validate our storage-capacity-loss map against NASA GRACE/GRACE-FO
total water storage (TWS) trends (2002-2024).

Downloads JPL GRACE mascon RL06.1 CRI-filtered data from PO.DAAC,
computes per-cell linear TWS trends in cm/yr, and correlates with our
2 km storage-loss grid (aggregated to 1 degree).

Requires: Earthdata credentials in ~/.netrc
"""

import json
import os
import sys
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import rasterio
import requests
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config import REPO_ROOT, OUTPUT_DIR

warnings.filterwarnings("ignore", category=RuntimeWarning)

FIGURES_DIR = REPO_ROOT / "figures"
GRACE_DIR = REPO_ROOT / "data" / "grace"
GRACE_DIR.mkdir(parents=True, exist_ok=True)

STORAGE_LOSS_Q50 = OUTPUT_DIR / "UQ" / "NA_storage_loss_q50.tif"

AQUIFERS = {
    "Central Valley": {"bbox": (-122.5, 34.5, -118.5, 40.5)},
    "Ogallala / High Plains": {"bbox": (-104.0, 31.0, -96.0, 43.0)},
}


# ---------------------------------------------------------------------------
# GRACE download helpers
# ---------------------------------------------------------------------------

def _earthdata_session():
    """Create a requests session with Earthdata Login credentials from ~/.netrc."""
    import netrc
    nrc = netrc.netrc()
    login, _, password = nrc.authenticators("urs.earthdata.nasa.gov")
    s = requests.Session()
    s.auth = (login, password)
    return s


def _find_grace_url():
    """Use CMR to find the JPL GRACE mascon RL06.3 CRI NetCDF granule URL."""
    cmr = "https://cmr.earthdata.nasa.gov/search/granules.json"
    params = {
        "short_name": "TELLUS_GRAC-GRFO_MASCON_CRI_GRID_RL06.3_V4",
        "page_size": 5,
        "sort_key": "-start_date",
    }
    r = requests.get(cmr, params=params, timeout=30)
    r.raise_for_status()
    entries = r.json().get("feed", {}).get("entry", [])

    for entry in entries:
        for link in entry.get("links", []):
            href = link.get("href", "")
            if href.endswith(".nc") and "protected" in href:
                return href

    for entry in entries:
        for link in entry.get("links", []):
            href = link.get("href", "")
            if href.endswith(".nc"):
                return href

    raise RuntimeError(
        "Could not find GRACE mascon NetCDF URL via CMR. "
        "Entries found: " + str(len(entries))
    )


def download_grace():
    """Download GRACE mascon NetCDF if not already cached."""
    cached = list(GRACE_DIR.glob("GRCTellus*.nc"))
    if cached:
        print(f"Using cached GRACE file: {cached[0].name}")
        return cached[0]

    print("Searching CMR for GRACE mascon data...")
    url = _find_grace_url()
    fname = url.split("/")[-1].split("?")[0]
    dest = GRACE_DIR / fname
    print(f"Downloading {fname} ...")

    sess = _earthdata_session()
    resp = sess.get(url, stream=True, allow_redirects=True, timeout=120)
    resp.raise_for_status()
    total = int(resp.headers.get("content-length", 0))
    wrote = 0
    with open(dest, "wb") as f:
        for chunk in resp.iter_content(chunk_size=1 << 20):
            f.write(chunk)
            wrote += len(chunk)
            if total:
                pct = wrote * 100 // total
                print(f"\r  {pct}% ({wrote>>20}/{total>>20} MB)", end="", flush=True)
    print()
    return dest


# ---------------------------------------------------------------------------
# GRACE trend computation
# ---------------------------------------------------------------------------

def compute_grace_trend(nc_path):
    """
    Load GRACE mascon monthly TWS anomalies and compute linear trend.

    Returns (trend_cm_yr, lons, lats) where trend is in cm/yr on a
    regular 0.5-degree grid.
    """
    import xarray as xr

    ds = xr.open_dataset(nc_path)

    tws_var = None
    for name in ["lwe_thickness", "lwe_thickness_land", "lwe_thickness_ocean_land"]:
        if name in ds:
            tws_var = name
            break
    if tws_var is None:
        for name in ds.data_vars:
            if "lwe" in name.lower() or "thickness" in name.lower():
                tws_var = name
                break
    if tws_var is None:
        raise KeyError(f"No TWS variable found. Variables: {list(ds.data_vars)}")

    print(f"TWS variable: {tws_var}, shape: {ds[tws_var].shape}")

    tws = ds[tws_var]
    lons = ds["lon"].values
    lats = ds["lat"].values

    # Convert 0-360 longitude to -180/180
    shift = lons >= 180
    lons[shift] -= 360
    sort_idx = np.argsort(lons)
    lons = lons[sort_idx]

    times = ds["time"].values
    n_times = len(times)

    # Time axis in fractional years for regression
    t0 = times[0]
    t_years = np.array([(t - t0) / np.timedelta64(365, "D") for t in times],
                       dtype=np.float64)

    tws_np = tws.values
    if tws_np.ndim != 3:
        raise ValueError(f"Unexpected TWS shape: {tws_np.shape}")

    # Re-order longitude axis
    tws_np = tws_np[:, :, sort_idx]
    ny, nx = tws_np.shape[1], tws_np.shape[2]

    trend = np.full((ny, nx), np.nan, dtype=np.float64)

    for j in range(ny):
        for i in range(nx):
            ts = tws_np[:, j, i]
            valid = np.isfinite(ts)
            if valid.sum() < 24:
                continue
            slope, _, _, p, _ = stats.linregress(t_years[valid], ts[valid])
            if p < 0.05:
                trend[j, i] = slope  # already cm/yr via t_years in years

    ds.close()
    return trend, lons, lats


def plot_grace_trend(trend, lons, lats):
    """Save global GRACE TWS trend map."""
    try:
        import cartopy.crs as ccrs
        has_cartopy = True
    except ImportError:
        has_cartopy = False

    fig, ax = plt.subplots(
        figsize=(14, 6),
        subplot_kw={"projection": ccrs.Robinson()} if has_cartopy else {},
    )

    vmax = np.nanpercentile(np.abs(trend), 98)
    lon2d, lat2d = np.meshgrid(lons, lats)

    if has_cartopy:
        import cartopy.feature as cfeature
        ax.set_global()
        ax.add_feature(cfeature.COASTLINE, linewidth=0.5)
        ax.add_feature(cfeature.BORDERS, linewidth=0.3, linestyle=":")
        im = ax.pcolormesh(
            lon2d, lat2d, trend,
            transform=ccrs.PlateCarree(),
            cmap="RdBu", vmin=-vmax, vmax=vmax, shading="auto",
        )
    else:
        im = ax.pcolormesh(
            lon2d, lat2d, trend,
            cmap="RdBu", vmin=-vmax, vmax=vmax, shading="auto",
        )

    cbar = plt.colorbar(im, ax=ax, shrink=0.6, pad=0.05)
    cbar.set_label("GRACE TWS trend [cm/yr]", fontsize=11)
    ax.set_title("GRACE/GRACE-FO total water storage trend (2002\u20132024)", fontsize=13)

    for fmt in ("png", "pdf"):
        fig.savefig(FIGURES_DIR / f"grace_tws_trend.{fmt}", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("Saved grace_tws_trend.{png,pdf}")


# ---------------------------------------------------------------------------
# Storage-loss aggregation and cross-validation
# ---------------------------------------------------------------------------

def load_storage_loss_1deg():
    """
    Load the 2 km storage-loss grid and aggregate to 1-degree cells.

    Returns (agg_grid, agg_lons, agg_lats) where agg_grid has units
    matching the original raster (km3/pixel), summed per 1-degree cell.
    """
    with rasterio.open(STORAGE_LOSS_Q50) as src:
        data = src.read(1).astype(np.float64)
        data[data == src.nodata] = np.nan
        transform = src.transform
        bounds = src.bounds

    res_orig = 0.02
    factor = int(round(1.0 / res_orig))

    lons_orig = np.arange(bounds.left + res_orig / 2, bounds.right, res_orig)
    lats_orig = np.arange(bounds.top - res_orig / 2, bounds.bottom, -res_orig)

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

    For each 1-degree storage-loss cell, averages the overlapping GRACE
    0.5-degree pixels.  Returns (grace_vals, sl_vals) — 1D arrays.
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
            # Average GRACE pixels within ±0.5 deg of this 1-deg cell center
            gi_mask = (grace_lons >= slon - 0.5) & (grace_lons <= slon + 0.5)
            gj_mask = (grace_lats >= slat - 0.5) & (grace_lats <= slat + 0.5)
            grace_block = grace_trend[np.ix_(gj_mask, gi_mask)]
            gv = np.nanmean(grace_block)
            if np.isfinite(gv):
                g_vals.append(gv)
                s_vals.append(sv)

    return np.array(g_vals), np.array(s_vals)


def crossval_scatter(grace_trend, grace_lons, grace_lats, sl_agg, sl_lons, sl_lats):
    """
    Per-aquifer scatter: GRACE TWS trend vs aggregated storage-capacity loss.
    Returns dict of correlation stats.
    """
    n_aq = len(AQUIFERS)
    fig, axes = plt.subplots(1, n_aq, figsize=(6 * n_aq, 5), squeeze=False)
    axes = axes.ravel()

    all_stats = {}

    for idx, (name, info) in enumerate(AQUIFERS.items()):
        ax = axes[idx]
        gv, sv = match_grids(
            grace_trend, grace_lons, grace_lats,
            sl_agg, sl_lons, sl_lats,
            info["bbox"],
        )

        if len(gv) < 5:
            ax.text(0.5, 0.5, f"{name}\nn<5 matched pixels",
                    ha="center", va="center", transform=ax.transAxes, fontsize=10)
            all_stats[name] = {"n": int(len(gv)), "pearson_r": None, "spearman_rho": None}
            continue

        r_p, p_p = stats.pearsonr(gv, sv)
        rho_s, p_s = stats.spearmanr(gv, sv)

        ax.scatter(gv, sv, s=18, alpha=0.6, edgecolor="k", linewidth=0.3)
        if len(gv) > 2:
            z = np.polyfit(gv, sv, 1)
            xfit = np.linspace(gv.min(), gv.max(), 50)
            ax.plot(xfit, np.polyval(z, xfit), "r-", linewidth=1.2)
        ax.set_xlabel("GRACE TWS trend [cm/yr]", fontsize=10)
        ax.set_ylabel(r"permanent storage-capacity loss [km$^3$]", fontsize=10)
        ax.set_title(name, fontsize=11, fontweight="bold")
        ax.annotate(
            f"r = {r_p:.3f}  (p={p_p:.2e})\n"
            f"\u03c1 = {rho_s:.3f}  (p={p_s:.2e})\n"
            f"n = {len(gv)}",
            xy=(0.05, 0.95), xycoords="axes fraction",
            va="top", fontsize=9,
            bbox=dict(boxstyle="round,pad=0.3", fc="wheat", alpha=0.7),
        )

        all_stats[name] = {
            "n": int(len(gv)),
            "pearson_r": round(float(r_p), 4),
            "pearson_p": round(float(p_p), 6),
            "spearman_rho": round(float(rho_s), 4),
            "spearman_p": round(float(p_s), 6),
        }

    fig.suptitle(
        "GRACE TWS trend vs permanent storage-capacity loss (1\u00b0 aggregation)",
        fontsize=13, fontweight="bold", y=1.02,
    )
    fig.tight_layout()
    for fmt in ("png", "pdf"):
        fig.savefig(FIGURES_DIR / f"grace_crossval_scatter.{fmt}",
                    dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("Saved grace_crossval_scatter.{png,pdf}")
    return all_stats


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    print("=" * 60)
    print("GRACE / GRACE-FO TWS cross-validation")
    print("=" * 60)

    nc_path = download_grace()

    print("\nComputing GRACE TWS trends (2002-2024) ...")
    trend, lons, lats = compute_grace_trend(nc_path)
    finite_pct = np.isfinite(trend).sum() / trend.size * 100
    print(f"  Grid: {trend.shape}, {finite_pct:.1f}% finite trend pixels")
    print(f"  Trend range: {np.nanmin(trend):.2f} to {np.nanmax(trend):.2f} cm/yr")

    plot_grace_trend(trend, lons, lats)

    print("\nAggregating storage-loss grid to 1 degree ...")
    sl_agg, sl_lons, sl_lats = load_storage_loss_1deg()
    finite_sl = np.isfinite(sl_agg).sum()
    print(f"  Aggregated grid: {sl_agg.shape}, {finite_sl} finite cells")

    print("\nPer-aquifer cross-validation ...")
    all_stats = crossval_scatter(trend, lons, lats, sl_agg, sl_lons, sl_lats)

    summary = {
        "grace_source": "JPL GRACE/GRACE-FO mascon RL06.3 CRI v4",
        "grace_grid": f"{trend.shape[1]}x{trend.shape[0]}",
        "storage_loss_source": str(STORAGE_LOSS_Q50),
        "aggregation": "1 degree",
        "aquifer_stats": all_stats,
    }
    summary_path = FIGURES_DIR / "grace_crossval_summary.json"
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSaved {summary_path.name}")

    print("\n--- Results ---")
    for name, st in all_stats.items():
        if st.get("pearson_r") is not None:
            print(f"  {name}: r={st['pearson_r']:.3f}, rho={st['spearman_rho']:.3f}, n={st['n']}")
        else:
            print(f"  {name}: insufficient data (n={st['n']})")


if __name__ == "__main__":
    main()
