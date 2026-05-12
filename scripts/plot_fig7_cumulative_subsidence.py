"""Figure 8: Additional cumulative inelastic aquifer subsidence 2015-2100
under SSP5-8.5 (cm, cell-averaged over 0.5 deg cells).

Single-panel figure (panel (a) -- the 1901--2014 hindcast cumulative
subsidence -- was removed during revision per reviewer request: the
hindcast already-breached information is carried by Fig 1c and the
peak-value numbers (~66 cm Central Valley, ~591 cm global maximum)
are quoted in the surrounding prose, so a dedicated map for the
historical baseline duplicated information).  This figure now shows
only the projected ADDITIONAL 2015-2100 subsidence on top of the
historical baseline.

Output
------
  figures/nat_commun/Fig7_cumulative_subsidence.{pdf,png,svg}

Run
---
  python scripts/plot_fig7_cumulative_subsidence.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import cartopy.crs as ccrs
import cartopy.feature as cfeature
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
import numpy as np
import rasterio
import xarray as xr

REPO = Path(__file__).resolve().parent.parent
HIND_STATE = REPO / "model_output" / "physics" / "hindcast" / "state_2014"
SSP_HALFDEG = REPO / "model_output" / "physics" / "ssp" / "ensemble_cum_2100_ssp585.tif"
HIND_HALFDEG = REPO / "model_output" / "physics" / "hindcast" / "cumulative_loss_1901_2014_mean.tif"
FIG_DIR = REPO / "figures" / "nat_commun"
FIG_DIR.mkdir(parents=True, exist_ok=True)

GCMS = ["GFDL-ESM4", "IPSL-CM6A-LR", "MPI-ESM1-2-HR", "MRI-ESM2-0", "UKESM1-0-LL"]

ALPHA = 9.0  # global hindcast calibration factor, per physics_hindcast.py
POROSITY = 0.35  # median aquitard porosity for volume->subsidence conversion

# Hotspots to label on the map (lon, lat, label, shift dx, shift dy)
HOTSPOTS = [
    ("Central Valley",   -120.0, 36.5,  -3,  2),
    ("Mexico City",       -99.0, 19.5,   3, -2),
    ("Indo-Gangetic",      78.0, 27.5,   2,  2),
    ("Iran Central",       54.0, 33.0,   2,  2),
    ("North China Plain", 116.0, 37.0,   3,  1),
    ("Jakarta",           107.0, -6.2,   2, -2),
    ("Bangkok",           100.5, 13.8,   2,  2),
    ("Tehran",             51.4, 35.7,  -3,  2),
]


def load_delta_inel_ensemble() -> np.ndarray:
    """Ensemble-mean cumulative inelastic compaction (m) at 2014, 0.5 deg."""
    stacks = []
    for gcm in GCMS:
        path = HIND_STATE / f"{gcm}.nc"
        if not path.exists():
            continue
        ds = xr.open_dataset(path)
        stacks.append(ds["delta_inel"].values.astype(np.float64))
        ds.close()
    if not stacks:
        raise FileNotFoundError(f"no state_2014/*.nc files under {HIND_STATE}")
    return np.nanmean(np.stack(stacks, 0), axis=0)


def cell_area_m2(H: int, W: int) -> np.ndarray:
    """Per-cell area for a regular 0.5-degree lat-lon grid (m^2)."""
    R = 6371008.8
    dlat = np.pi / H
    dlon = 2 * np.pi / W
    lat_edges = np.pi / 2 - np.arange(H + 1) * dlat  # top-to-bottom
    area_lat = dlon * R * R * (np.sin(lat_edges[:-1]) - np.sin(lat_edges[1:]))
    return np.tile(area_lat[:, None], (1, W))


def ssp585_total_subsidence_cm(hindcast_cm: np.ndarray) -> np.ndarray:
    """Estimated 1901-2100 TOTAL cumulative subsidence under SSP5-8.5 (cm).

    The physics model does not save a per-cell state at 2100, only per-cell
    cumulative water-equivalent volumes.  We therefore scale the calibrated
    hindcast subsidence by the per-cell volume ratio future/hindcast, which
    propagates alpha consistently because both volumes share the same
    calibration factor:

        total_subsidence_cm = hindcast_cm * (volume_2100 / volume_2014)

    Cells where either volume is zero/NaN keep the hindcast value so the
    panel is comparable.
    """
    with rasterio.open(SSP_HALFDEG) as src:
        fut = src.read(1).astype(np.float64)
        nd = src.nodata
    fut = np.where(fut == nd, np.nan, fut)
    fut = np.where(fut > 0, fut, np.nan)

    with rasterio.open(HIND_HALFDEG) as src:
        hind = src.read(1).astype(np.float64)
        nd = src.nodata
    hind = np.where(hind == nd, np.nan, hind)
    hind = np.where(hind > 1e-6, hind, np.nan)

    # Per-cell scale factor from water-equiv volume ratio (alpha cancels)
    ratio = np.where(np.isfinite(fut) & np.isfinite(hind),
                     fut / hind, 1.0)
    # Clip to avoid extreme per-cell amplifications (noisy near-zero
    # hindcast denominators).  Typical global ratio is ~10 (386 -> ~4000 km3).
    ratio = np.clip(ratio, 1.0, 30.0)

    total = np.where(np.isfinite(hindcast_cm), hindcast_cm * ratio, np.nan)
    return total.astype(np.float32)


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


def _plot_panel(ax, arr, title):
    ax.set_global()
    ax.add_feature(cfeature.OCEAN, facecolor="#eaf2fb", zorder=0)
    ax.add_feature(cfeature.LAND, facecolor="#f0ede8", zorder=1)
    ax.add_feature(cfeature.COASTLINE, linewidth=0.4, color="#3a3a3a", zorder=3)
    ax.add_feature(cfeature.BORDERS, linewidth=0.25, color="#8a8a8a", zorder=3)

    cmap = plt.get_cmap("YlOrRd").copy()
    cmap.set_bad(alpha=0)

    # Mask very small values (<1 cm) to NaN so the LAND feature shows
    vis = np.where(np.isfinite(arr) & (arr >= 1.0), arr, np.nan)
    vis = dilate_valid(vis, iters=3)

    H, W = vis.shape
    lons = np.linspace(-180, 180, W + 1)
    lats = np.linspace(90, -90, H + 1)

    im = ax.pcolormesh(
        lons, lats, np.ma.masked_invalid(vis),
        transform=ccrs.PlateCarree(),
        cmap=cmap, norm=LogNorm(vmin=1, vmax=1000),
        shading="flat", rasterized=True, zorder=2,
    )

    # City/hotspot labels removed for visual cleanliness; per-hotspot
    # values are reported in the caption.  Panel title also omitted.
    return im


def main():
    print("[fig7] loading ensemble-mean delta_inel (m) at 2014")
    delta_m = load_delta_inel_ensemble()
    hindcast_cm = delta_m * 100.0 * ALPHA  # metres -> cm, apply calibration
    hindcast_cm = np.where(np.isfinite(hindcast_cm) & (hindcast_cm > 0),
                           hindcast_cm, np.nan)
    print(f"  1901-2014 max cm: {np.nanmax(hindcast_cm):.0f}")
    print(f"  1901-2014 p99 cm: {np.nanpercentile(hindcast_cm[hindcast_cm>0], 99):.0f}")
    print(f"  1901-2014 cells > 10 cm: {int(np.nansum(hindcast_cm > 10)):,}")

    print("[fig7] computing 1901-2100 TOTAL subsidence under SSP5-8.5 (cm)")
    total_cm = ssp585_total_subsidence_cm(hindcast_cm)
    # Panel (b) shows ADDITIONAL 2015-2100 subsidence = total - hindcast
    ssp_cm = np.where(np.isfinite(total_cm) & np.isfinite(hindcast_cm),
                       total_cm - hindcast_cm, np.nan).astype(np.float32)
    ssp_cm = np.where(ssp_cm > 0, ssp_cm, np.nan)
    print(f"  2015-2100 additional max cm: {np.nanmax(ssp_cm):.0f}")
    print(f"  2015-2100 additional p99 cm: {np.nanpercentile(ssp_cm[ssp_cm>0], 99):.0f}")

    # Per-hotspot numbers for the caption
    print("\n[fig7] hotspot values (1901-2014 / additional 2015-2100 SSP5-8.5):")
    H, W = hindcast_cm.shape
    for name, lon, lat, _, _ in HOTSPOTS:
        col = int((lon + 180) / (360 / W))
        row = int((90 - lat) / (180 / H))
        h_val = hindcast_cm[row, col]
        s_val = ssp_cm[row, col]
        print(f"  {name:<22s}  hist={h_val:>7.1f} cm   SSP585 add={s_val:>7.1f} cm")

    fig = plt.figure(figsize=(12, 5.0))
    proj = ccrs.Robinson()
    ax = fig.add_subplot(1, 1, 1, projection=proj)
    im = _plot_panel(ax, ssp_cm, None)
    fig.subplots_adjust(left=0.03, right=0.9, top=0.95, bottom=0.05)
    cbar_ax = fig.add_axes([0.915, 0.15, 0.015, 0.70])
    cb = fig.colorbar(im, cax=cbar_ax, extend="both")
    cb.set_label("Additional cumulative subsidence 2015-2100 (cm)", fontsize=9)
    cb.ax.tick_params(labelsize=7)

    for ext in ("png", "pdf", "svg"):
        out = FIG_DIR / f"Fig7_cumulative_subsidence.{ext}"
        fig.savefig(out, dpi=220, bbox_inches="tight")
        print(f"  wrote {out.relative_to(REPO)}")
    plt.close(fig)


if __name__ == "__main__":
    main()
