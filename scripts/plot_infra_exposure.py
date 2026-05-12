import os
"""ED figure: critical-infrastructure exposure under SSP3-7.0 by 2100.

Two-panel layout (relocated from the previous Policy Triptych panels c, d):

Panel a: Cumulative committed compaction by 2100 under SSP3-7.0 (cividis_r,
    log color, 0.2 deg block-maxpool grid) overlaid with point markers at
    \citet{wri2021gppd} power plants whose 2 km cell carries >=0.5 m
    cumulative committed compaction.  Robinson projection.

Panel b: Top-10 countries by total replacement value of assets sitting on
    cells with >=0.5 m committed compaction.  Stacked horizontal bars
    split power plants (capacity x $1.5 M/MW) from dams / reservoirs
    (midpoint $7.5 M/unit).
"""
from __future__ import annotations

from pathlib import Path

import cartopy.crs as ccrs
import cartopy.feature as cfeature
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
import numpy as np
import pandas as pd
import rasterio

REPO = Path(__file__).resolve().parents[1]
import sys  # noqa: E402
sys.path.insert(0, str(REPO / "scripts"))
from figure_style import apply_nature_rcparams  # noqa: E402

FIG_DIR = REPO / "figures" / "nat_commun"
FIG_DIR.mkdir(parents=True, exist_ok=True)

apply_nature_rcparams()

EXP_TIF = REPO / "model_output" / "exposure" / "exposure_grid.tif"
EXP_CSV = REPO / "model_output" / "exposure" / "exposure_counts_country.csv"


def _base_features(ax):
    ax.add_feature(cfeature.OCEAN, facecolor="#eaf2f8", zorder=0)
    ax.add_feature(cfeature.LAND, facecolor="#f4f1ea", zorder=0)


def _finish_map(ax):
    ax.add_feature(cfeature.COASTLINE, linewidth=0.3, edgecolor="#444")
    ax.add_feature(cfeature.BORDERS, linewidth=0.15, edgecolor="#888")
    ax.set_global()
    ax.spines["geo"].set_edgecolor("#aaa")


def _panel_a(ax, cax):
    with rasterio.open(EXP_TIF) as src:
        comp = src.read(4)
        nd = src.nodata
        transform = src.transform
    comp = np.where(comp == nd, np.nan, comp).astype(np.float32)
    H, W = comp.shape
    Hb = (H // 10) * 10
    Wb = (W // 10) * 10
    comp = comp[:Hb, :Wb]
    comp_ds = np.nanmax(
        comp.reshape(Hb // 10, 10, Wb // 10, 10), axis=(1, 3)
    )
    Hd, Wd = comp_ds.shape
    dx = abs(transform.a)
    dy = abs(transform.e)
    top = transform.f
    left = transform.c
    lat = top - np.arange(Hd + 1) * dy * 10
    lon = left + np.arange(Wd + 1) * dx * 10
    comp_plot = np.where(comp_ds > 0.001, comp_ds, np.nan).astype(np.float32)
    finite = comp_plot[np.isfinite(comp_plot)]
    vmax = float(np.percentile(finite, 99.0)) if finite.size else 1.0
    vmin = 0.01

    _base_features(ax)
    pcm = ax.pcolormesh(
        lon, lat, comp_plot,
        cmap="cividis_r",
        norm=LogNorm(vmin=vmin, vmax=max(vmax, vmin * 10)),
        transform=ccrs.PlateCarree(),
        shading="nearest", zorder=2, rasterized=True,
    )

    gppd_path = Path(os.environ.get("MR_GWASSER_DATA", "./data")) \
        / "infrastructure" / "gppd" / "global_power_plant_database.csv"
    if gppd_path.exists():
        gppd = pd.read_csv(gppd_path, low_memory=False)
        with rasterio.open(EXP_TIF) as src:
            full = src.read(4)
            fnd = src.nodata
            transform = src.transform
        full = np.where(full == fnd, np.nan, full).astype(np.float32)
        inv = ~transform
        cc, rr = inv * (gppd["longitude"].to_numpy(),
                        gppd["latitude"].to_numpy())
        cc = np.floor(cc).astype(int)
        rr = np.floor(rr).astype(int)
        valid = (rr >= 0) & (rr < full.shape[0]) & (cc >= 0) & (cc < full.shape[1])
        comp_val = np.full(len(gppd), np.nan, dtype=np.float32)
        comp_val[valid] = full[rr[valid], cc[valid]]
        exp_mask = np.isfinite(comp_val) & (comp_val >= 0.5)
        ax.scatter(
            gppd["longitude"].to_numpy()[exp_mask],
            gppd["latitude"].to_numpy()[exp_mask],
            c="#1f2d5a", s=8, marker="o", alpha=0.85,
            edgecolors="white", linewidths=0.25,
            transform=ccrs.PlateCarree(), zorder=5,
            label="exposed power plants", rasterized=True,
        )

    _finish_map(ax)

    cbar = plt.colorbar(pcm, cax=cax, orientation="horizontal", extend="both")
    cbar.set_label(
        "Cumulative committed compaction by 2100 (m), SSP3-7.0", fontsize=9
    )
    cbar.ax.tick_params(labelsize=8)


def _panel_b(ax):
    df = pd.read_csv(EXP_CSV)
    df = (
        df.sort_values("total_asset_usd_b_mid", ascending=False)
          .head(10).reset_index(drop=True)
    )
    names = df["country"].astype(str).tolist()

    ypos = np.arange(len(df))
    ax.barh(
        ypos, df["power_plant_usd_b"].values,
        color="#1f77b4",
        label="power plants (capacity x 1.5 M USD/MW)",
        zorder=3,
    )
    ax.barh(
        ypos, df["dams_usd_b_mid"].values,
        left=df["power_plant_usd_b"].values,
        color="#2ca02c",
        label="dams / reservoirs (~7.5 M USD each)",
        zorder=3,
    )
    ax.set_yticks(ypos)
    _ABBR = {
        "United States of America": "United States",
        "United Arab Emirates": "UAE",
    }
    labels = [_ABBR.get(n, n) for n in names]
    labels = [n if len(n) <= 24 else n[:22] + "." for n in labels]
    ax.set_yticklabels(labels, fontsize=8.5)
    ax.invert_yaxis()
    ax.set_xlabel("Replacement value of exposed infrastructure (USD billions)",
                  fontsize=8.5)
    ax.tick_params(axis="x", labelsize=8)
    ax.grid(True, alpha=0.25, axis="x")
    for i, total in enumerate(df["total_asset_usd_b_mid"].values):
        ax.text(total + 1.2, i, f"${total:.0f} B",
                va="center", ha="left", fontsize=7.5)
    for spine in ax.spines.values():
        spine.set_edgecolor("#aaa")


def main() -> None:
    fig = plt.figure(figsize=(9.5, 5.6))
    gs = fig.add_gridspec(
        nrows=3, ncols=2,
        height_ratios=[1.00, 0.28, 0.04],
        width_ratios=[1.0, 1.0],
        left=0.07, right=0.97, top=0.96, bottom=0.06,
        hspace=0.05, wspace=0.28,
    )
    ax_a = fig.add_subplot(gs[0, 0], projection=ccrs.Robinson())
    cax_a = fig.add_subplot(gs[1, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    leg_b_slot = gs[1, 1].get_position(fig)

    pos = cax_a.get_position()
    cax_a.set_position([pos.x0 + 0.02, pos.y0 + pos.height * 0.45,
                        pos.width - 0.04, pos.height * 0.35])

    _panel_a(ax_a, cax_a)
    _panel_b(ax_b)

    handles_b, labels_b = ax_b.get_legend_handles_labels()
    fig.legend(
        handles_b, labels_b,
        loc="lower center",
        bbox_to_anchor=(
            leg_b_slot.x0 + leg_b_slot.width / 2.0,
            leg_b_slot.y0 - 0.008,
        ),
        bbox_transform=fig.transFigure,
        frameon=False, fontsize=7.0, ncol=2, labelspacing=0.35,
    )

    for ext in ("png", "pdf"):
        out = FIG_DIR / f"FigED_infra_exposure.{ext}"
        fig.savefig(out, dpi=220 if ext == "png" else None,
                    bbox_inches="tight")
        print(f"  wrote {out}")
    plt.close(fig)


if __name__ == "__main__":
    main()
