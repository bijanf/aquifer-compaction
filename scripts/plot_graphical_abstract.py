"""Graphical abstract — single-glance visual summary of the paper.

Composition (2x2 GridSpec):
    Top-left (wide):  World map of irreversibility-breach status per
                      0.5 deg cell.  Already-breached cells (<=2014)
                      are saturated red; 21st-century-deadline cells
                      are coloured by year of first breach (yellow ->
                      dark purple); never-breached cells are
                      transparent.  Multi-SSP median envelope.
    Top-right:        Three stacked big-number callouts:
                          76 percent  (cells already past threshold)
                          18 km^3/yr  (present-day permanent loss)
                          0.05 mm/yr  (irreversible SLR contribution)
    Bottom (wide):    Annual global storage-loss trajectory under
                      SSP3-7.0 BAU vs 2 percent/yr pumping reduction
                      vs immediate halt.  The unavoidable-floor band
                      makes the lock-in geophysical.

Inputs (all pre-computed; no pipeline rerun):
    model_output/physics/tic/tic_multi_ssp.nc
    model_output/physics/pumping_scenarios/avoidable_loss.csv

Output:
    figures/nat_commun/GraphicalAbstract.{png,pdf}

Design constraints honoured:
    - No `set_title` / `suptitle` / in-figure heading.
    - Colorbars and legends never overlap data.
    - Single-page composite, square aspect for journal upload.
"""
from __future__ import annotations

from pathlib import Path

import cartopy.crs as ccrs
import cartopy.feature as cfeature
import matplotlib

matplotlib.use("Agg")
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.gridspec import GridSpec

REPO = Path(__file__).resolve().parents[1]
PHYS_DIR = REPO / "model_output" / "physics"
OUT_DIR = REPO / "figures" / "nat_commun"
OUT_DIR.mkdir(parents=True, exist_ok=True)

TIC_NC = PHYS_DIR / "tic" / "tic_multi_ssp.nc"
AVOIDABLE_CSV = PHYS_DIR / "pumping_scenarios" / "avoidable_loss.csv"

mpl.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "font.size": 9,
        "axes.labelsize": 9,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
    }
)


def panel_map(ax) -> None:
    ds = xr.open_dataset(TIC_NC)
    cat = ds["category"].sel(ssp="median_envelope").values.astype(np.float32)
    fb = ds["first_breach_year"].sel(ssp="median_envelope").values.astype(np.float32)
    lon = ds["lon"].values
    lat = ds["lat"].values
    ds.close()

    ax.add_feature(
        cfeature.OCEAN.with_scale("110m"),
        facecolor="#eaf2fb",
        edgecolor="none",
        zorder=0,
    )
    ax.add_feature(
        cfeature.LAND.with_scale("110m"),
        facecolor="#efeae3",
        edgecolor="none",
        zorder=0,
    )
    ax.add_feature(
        cfeature.COASTLINE.with_scale("110m"),
        linewidth=0.35,
        edgecolor="#444",
        zorder=4,
    )

    lon2d, lat2d = np.meshgrid(lon, lat)

    # Already-breached cells (cat == 0): single saturated red overlay.
    breached = (cat == 0).astype(np.float32)
    breached = np.where(breached > 0, breached, np.nan)
    ax.pcolormesh(
        lon2d,
        lat2d,
        breached,
        transform=ccrs.PlateCarree(),
        cmap=ListedColormap(["#b21f2d"]),
        shading="nearest",
        zorder=2,
    )

    # 21st-century-deadline cells (cat == 1): coloured by year.
    fb_future = np.where(cat == 1, fb, np.nan)
    fb_future = np.where(np.isfinite(fb_future) & (fb_future >= 2015), fb_future, np.nan)
    cmap_future = plt.get_cmap("plasma_r")
    norm_future = mpl.colors.Normalize(vmin=2015, vmax=2100)
    pcm = ax.pcolormesh(
        lon2d,
        lat2d,
        fb_future,
        transform=ccrs.PlateCarree(),
        cmap=cmap_future,
        norm=norm_future,
        shading="nearest",
        zorder=3,
    )

    ax.set_global()
    for spine in ax.spines.values():
        spine.set_visible(False)

    return pcm


def panel_callouts(ax) -> None:
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_facecolor("#fbfaf7")

    # Three stacked callouts: big number, then short caption.
    items = [
        ("76%", "of aquitard-eligible cells\nalready past the irreversibility\nthreshold by 2014", "#b21f2d"),
        ("18 km$^3$ yr$^{-1}$", "present-day permanent\naquifer-storage capacity\nloss (multi-GHM mean)", "#3a3a3a"),
        ("0.05 mm yr$^{-1}$", "irreversible sea-level-rise\ncontribution that cannot be\nreversed by managed recharge", "#4a3a8a"),
    ]
    # Three equal vertical bands.
    band_h = 1.0 / len(items)
    for i, (big, small, colour) in enumerate(items):
        # Reverse so first item is at the top.
        y_top = 1.0 - i * band_h
        y_centre = y_top - band_h / 2.0
        ax.text(
            0.5,
            y_centre + 0.055,
            big,
            ha="center",
            va="center",
            fontsize=22,
            fontweight="bold",
            color=colour,
            transform=ax.transAxes,
        )
        ax.text(
            0.5,
            y_centre - 0.075,
            small,
            ha="center",
            va="center",
            fontsize=8.5,
            color="#222",
            transform=ax.transAxes,
        )
        if i < len(items) - 1:
            ax.axhline(
                y_top - band_h, color="#cccccc", linewidth=0.7, zorder=1,
            )


def panel_trajectory(ax) -> None:
    df = pd.read_csv(AVOIDABLE_CSV)
    # Average across GCMs for each (scenario, year).
    g = (
        df.groupby(["scenario", "year"])["calibrated_loss_km3_yr"].mean().reset_index()
    )
    pivot = g.pivot(index="year", columns="scenario", values="calibrated_loss_km3_yr")

    # Smooth with an 11-yr running mean for readability.
    def _smooth(x: np.ndarray, w: int = 11) -> np.ndarray:
        x = x.astype(np.float64)
        pad = w // 2
        xpad = np.concatenate([np.full(pad, x[0]), x, np.full(pad, x[-1])])
        return np.convolve(xpad, np.ones(w) / w, mode="valid")[: x.size]

    years = pivot.index.values
    bau = _smooth(pivot["BAU"].values)
    fast = _smooth(pivot["fast"].values)
    halt = _smooth(pivot["halt"].values)

    ax.fill_between(
        years,
        0,
        halt,
        color="#7d7d7d",
        alpha=0.32,
        linewidth=0,
        label="Unavoidable floor (immediate-halt residual)",
    )
    ax.plot(years, bau, color="#b21f2d", linewidth=2.0, label="Business-as-usual (SSP3-7.0)")
    ax.plot(years, fast, color="#2ca02c", linewidth=2.0, label="2 %/yr pumping reduction from 2025")
    ax.plot(years, halt, color="#1f77b4", linewidth=1.5, linestyle="--", label="Immediate halt in 2025")

    ax.axvline(2025, color="#666", linewidth=0.6, linestyle=":", alpha=0.7)
    ax.set_xlim(2015, 2100)
    ax.set_ylim(0, max(float(np.nanmax(bau)) * 1.15, 5.0))
    ax.text(
        2025.6,
        ax.get_ylim()[1] * 0.97,
        "policy start (2025)",
        fontsize=7,
        color="#666",
        rotation=90,
        ha="left",
        va="top",
    )

    ax.set_xlabel("Year")
    ax.set_ylabel("Global inelastic storage loss\n(km$^3$ yr$^{-1}$)")
    ax.grid(True, alpha=0.25, linewidth=0.3)
    ax.legend(
        loc="upper right",
        fontsize=7.4,
        frameon=True,
        facecolor="white",
        edgecolor="0.7",
        framealpha=0.92,
        handlelength=2.2,
        bbox_to_anchor=(0.995, 0.995),
    )

    # Inline annotation at right edge: cumulative numbers.
    ax.text(
        0.985,
        0.05,
        "Cumulative 2025$-$2100\nBAU 1 380 km$^3$\n2 %/yr 493 km$^3$\nhalt 195 km$^3$",
        ha="right",
        va="bottom",
        fontsize=7.2,
        color="#222",
        transform=ax.transAxes,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor="0.7", alpha=0.92),
    )


def main() -> None:
    fig = plt.figure(figsize=(8.0, 7.6))
    gs = GridSpec(
        nrows=2,
        ncols=2,
        figure=fig,
        height_ratios=[1.05, 0.95],
        width_ratios=[1.55, 1.0],
        hspace=0.20,
        wspace=0.10,
        left=0.085,
        right=0.97,
        top=0.97,
        bottom=0.085,
    )

    ax_map = fig.add_subplot(gs[0, 0], projection=ccrs.Robinson())
    pcm = panel_map(ax_map)

    ax_callouts = fig.add_subplot(gs[0, 1])
    panel_callouts(ax_callouts)

    ax_traj = fig.add_subplot(gs[1, :])
    panel_trajectory(ax_traj)

    # Map colorbar in its own dedicated axis under the map (does not touch
    # the trajectory panel, which sits in row 2).
    cax = fig.add_axes([0.085, 0.510, 0.385, 0.018])
    cb = fig.colorbar(pcm, cax=cax, orientation="horizontal", extend="neither")
    cb.set_label(
        "Year of first breach (21st-century-deadline cells)",
        fontsize=7.5,
        labelpad=2.0,
    )
    cb.ax.tick_params(labelsize=7, length=2, pad=1.5)
    cb.set_ticks([2020, 2040, 2060, 2080, 2100])

    # Inline legend block to the left of the colorbar explaining the red
    # overlay (already-breached cells), placed in figure coordinates so it
    # does not overlap the colorbar.
    fig.text(
        0.50,
        0.518,
        "  ",
        fontsize=10,
        bbox=dict(facecolor="#b21f2d", edgecolor="#b21f2d", boxstyle="square,pad=0.25"),
    )
    fig.text(
        0.525,
        0.520,
        "Already breached ($\\leq$2014, 76 % of cells)",
        fontsize=7.5,
        color="#222",
        va="center",
    )

    out_png = OUT_DIR / "GraphicalAbstract.png"
    out_pdf = OUT_DIR / "GraphicalAbstract.pdf"
    fig.savefig(out_png, dpi=300, bbox_inches=None)
    fig.savefig(out_pdf, bbox_inches=None)
    plt.close(fig)
    print(f"Wrote {out_png}")
    print(f"Wrote {out_pdf}")


if __name__ == "__main__":
    main()
