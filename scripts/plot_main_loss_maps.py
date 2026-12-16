"""Figure 2 (Fig2_loss_maps): calibrated rate of storage-capacity loss 2010 to 2014 per half-degree cell for
WaterGAP2-2e (a) and CWatM (b), and regional shares of the global loss (c).
Data: data/analysis/consolidation_cell_fields.npz keys {model}_s1_R0_rate_2010_2014_km3_per_yr (true 2010 to 2014 mean of the
annual model output, calibration factor 9.0145 (WaterGAP2-2e) and 11.585 (CWatM), reference rule R0, scale s=1).
Region boxes: capacity_common.BASINS and capacity_loss_mass_balance.EXTRA_REGIONS (first match wins).
Output: figures/Fig2_loss_maps.{pdf,png}; the summary data are not written.
"""

from __future__ import annotations

import json
import os

for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(k, "4")

import cartopy.crs as ccrs
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LogNorm
from matplotlib.patches import Patch

import figure_style_supplement as fs
import main_figure_helpers as mh

OUT = fs.FIGDIR
W, H = 183.0, 218.0
SIZE = (W, H)
BASINS = {
    "Bengal Delta": (88.0, 21.5, 92.5, 25.5),
    "Mexico Valley": (-100.5, 19.0, -98.0, 20.8),
    "North China Plain": (113.0, 34.0, 120.0, 41.0),
    "Central Valley": (-122.5, 35.0, -119.0, 40.5),
    "Indo-Gangetic": (73.0, 22.0, 90.0, 32.0),
    "Nubian Sandstone": (22.0, 19.0, 34.0, 30.0),
    "Nile Delta": (29.5, 30.0, 32.5, 32.5),
    "Java (Jakarta)": (106.3, -7.0, 107.5, -5.8),
}
EXTRA = {
    "High Plains": (-104.0, 32.0, -97.0, 43.0),
    "Iran Central": (48.0, 29.0, 60.0, 38.0),
    "Arabian Shield": (40.0, 20.0, 55.0, 30.0),
    "Murray-Darling": (140.0, -37.0, 150.0, -29.0),
    "NW Sahara": (1.0, 28.0, 12.0, 35.0),
}
SHOW = [
    ("Bengal Delta", "Bengal delta"),
    ("Central Valley", "Central Valley"),
    ("North China Plain", "North China Plain"),
    ("Iran Central", "Central Iran"),
]
VMIN, VMAX = 1e-2, 1e3


def box_slices(box, res=0.5):
    lon0, lat0, lon1, lat1 = box
    return (
        slice(int(np.floor((90 - lat1) / res)), int(np.ceil((90 - lat0) / res))),
        slice(int(np.floor((lon0 + 180) / res)), int(np.ceil((lon1 + 180) / res))),
    )


def masks():
    taken = np.zeros((360, 720), bool)
    out = {}
    for n, b in {**BASINS, **EXTRA}.items():
        m = np.zeros((360, 720), bool)
        m[box_slices(b)] = True
        out[n] = m & ~taken
        taken |= m
    out["Rest of world"] = ~taken
    return out


def fields():
    z = np.load(fs.DATA / "consolidation_cell_fields.npz")
    return {m: z[f"{m}_s1_R0_rate_2010_2014_km3_per_yr"] for m in ("watergap", "cwatm")}


def draw_map(fig, f, top):
    ax, h = mh.map_axes(fig, SIZE, 14, top, 155)
    mh.base_features(ax, land="#d9d9d9", ocean="#ffffff")
    v = np.where(f > 0, f * 1e3, np.nan)  # 10^6 m3 per yr per cell
    cmap = plt.get_cmap("viridis_r").copy()
    cmap.set_under(cmap(0.0))
    lat = 89.75 - 0.5 * np.arange(360)
    lon = -179.75 + 0.5 * np.arange(720)
    LON, LAT = np.meshgrid(lon, lat)
    k = np.isfinite(v)
    order = np.argsort(v[k])  # largest values drawn last
    im = ax.scatter(
        LON[k][order],
        LAT[k][order],
        c=v[k][order],
        s=2.6,
        marker="s",
        linewidths=0,
        cmap=cmap,
        norm=LogNorm(VMIN, VMAX),
        transform=ccrs.PlateCarree(),
        zorder=2,
        rasterized=True,
    )
    ax.set_extent([-180, 180, mh.LAT_MIN, mh.LAT_MAX], crs=ccrs.PlateCarree())
    return im, h


def main():
    fs.setup()
    F = fields()
    fig = plt.figure(figsize=(W * fs.MM, H * fs.MM))
    im, h = draw_map(fig, F["watergap"], 4)
    fs.fig_label(fig, SIZE, "a", 2, 2)
    t_b = 4 + h + 3
    im, h = draw_map(fig, F["cwatm"], t_b)
    fs.fig_label(fig, SIZE, "b", 2, t_b - 2)
    # model names above each map in the free band: put into legend below instead; names in the title line
    fig.text(9 / W, 1 - 2 / H, "WaterGAP2-2e", fontsize=6.5, ha="left", va="top")
    fig.text(9 / W, 1 - (t_b - 2) / H, "CWatM", fontsize=6.5, ha="left", va="top")
    cb_top = t_b + h + 3
    cax = fs.axmm(fig, SIZE, mh.top_box(H, 36, cb_top, 80, 3.2))
    cb = fig.colorbar(im, cax=cax, orientation="horizontal", extend="min")
    cb.set_label(
        "Calibrated rate of storage-capacity loss, 2010 to 2014 (10$^6$ m$^3$ yr$^{-1}$ per half-degree cell)",
        labelpad=2,
    )
    cb.outline.set_linewidth(0.4)
    hs = [Patch(facecolor="#d9d9d9", edgecolor="#888888", linewidth=0.4)]
    mh.legend_box(fig, SIZE, cb_top - 2.5, 125, 52, 8.0, hs, ["No eligible area or no loss"])
    # panel c
    M = masks()
    tot = {m: np.nansum(F[m]) for m in F}
    shares = {m: {} for m in F}
    for key, lab in SHOW:
        for m in F:
            shares[m][lab] = 100 * np.nansum(F[m][M[key]]) / tot[m]
    for m in F:
        shares[m]["All other eligible cells"] = 100 - sum(shares[m][l] for _, l in SHOW)
    cats = [l for _, l in SHOW] + ["All other eligible cells"]
    c_top = cb_top + 3.2 + 14
    ax = fs.axmm(fig, SIZE, mh.top_box(H, 50, c_top, 120, 36))
    y = np.arange(len(cats))[::-1].astype(float)
    bh = 0.34
    for dy, m, col, hatch in (
        (0.19, "watergap", fs.NAVY, None),
        (-0.19, "cwatm", fs.AMBER, "////"),
    ):
        vals = [shares[m][c] for c in cats]
        ax.barh(
            y + dy,
            vals,
            height=bh,
            color=col,
            edgecolor="black" if hatch else col,
            hatch=hatch,
            lw=0.4,
            zorder=2,
        )
        for yy, v in zip(y + dy, vals):
            ax.text(
                v + 1.5,
                yy,
                ("<0.1" if v < 0.1 else f"{v:.1f}" if v < 10 else f"{v:.0f}"),
                va="center",
                ha="left",
                fontsize=5.8,
            )
    ax.set_yticks(y)
    ax.set_yticklabels(cats)
    ax.set_xlim(0, 112)
    ax.set_ylim(-0.6, len(cats) - 0.4)
    ax.set_xticks(range(0, 101, 20))
    ax.set_xlabel("Share of the calibrated global loss of 2010 to 2014 (%)")
    hs = [
        Patch(facecolor=fs.NAVY, edgecolor=fs.NAVY),
        Patch(facecolor=fs.AMBER, edgecolor="black", hatch="////", linewidth=0.4),
    ]
    mh.legend_box(
        fig,
        SIZE,
        c_top + 36 + 11,
        50,
        120,
        6.5,
        hs,
        ["WaterGAP2-2e, solid bar", "CWatM, hatched bar"],
        ncol=2,
    )
    fs.fig_label(fig, SIZE, "c", 2, c_top - 4)
    OUT.mkdir(parents=True, exist_ok=True)
    fs.save(fig, OUT, "Fig2_loss_maps")
    nb = {m: int(((F[m] > 0) & (F[m] * 1e3 < VMIN)).sum()) for m in F}
    print(
        json.dumps(
            {
                "shares": shares,
                "totals": {m: float(t) for m, t in tot.items()},
                "cells_below_vmin": nb,
                "cells_with_loss": {m: int((F[m] > 0).sum()) for m in F},
                "max_1e6m3": {m: float(np.nanmax(F[m]) * 1e3) for m in F},
            },
            indent=1,
        )
    )


if __name__ == "__main__":
    main()
