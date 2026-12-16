"""FigS_headroom: modelled storage headroom (WaterGAP2-2e, ensemble-mean 2014 state) per half-degree cell (a) and by world region (b).
Recomputes the per-cell field exactly as storage_headroom.py does (V = (h_eff - h_pc) * Sy * cell area over cells that are
responsive, have ensemble-mean inelastic change <= 1e-6 m and h_eff - h_pc > 0) and checks it against data/analysis/storage_headroom.json.
Output: figures/FigS_headroom.{pdf,png}"""

from __future__ import annotations

import json
import os

for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(k, "4")

import cartopy.crs as ccrs
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LogNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

import common as c
import figure_style_supplement as fs
import main_figure_helpers as mh
from storage_headroom import cell_area
from threshold_crossing import REGION_RULES, region_label

OUT = fs.FIGDIR
W, H = 183.0, 172.0
SIZE = (W, H)
SY = (0.05, 0.12, 0.25)


def field():
    st = c.load_states("watergap", ("h_eff", "h_pc", "delta_inel", "delta_elas"))
    mean = {
        k: np.nanmean(np.stack([s[k] for s in st.values()]), axis=0)
        for k in next(iter(st.values()))
    }
    resp = (np.abs(mean["delta_elas"]) > 1e-6) | (np.abs(mean["delta_inel"]) > 1e-6)
    dh = mean["h_eff"] - mean["h_pc"]
    m = resp & ~(mean["delta_inel"] > 1e-6) & (dh > 0)
    area = cell_area()
    lon2, lat2 = np.meshgrid(c.LON, c.LAT)
    return m, dh, area, region_label(lat2, lon2)


def main():
    fs.setup()
    m, dh, area, lab = field()
    chk = json.load(open(fs.DATA / "storage_headroom.json"))["eligible_10857_unbreached"]
    vol = {s: float((dh[m] * s * area[m]).sum() / 1e9) for s in SY}
    assert abs(vol[0.12] - chk["total_km3_by_sy"]["0.12"]) < 1e-6 and int(m.sum()) == chk["n_cells"]
    cell = np.where(m, dh * 0.12 * area / 1e9, np.nan)
    fig = plt.figure(figsize=(W * fs.MM, H * fs.MM))
    ax, h = mh.map_axes(fig, SIZE, 14, 4, 155)
    mh.base_features(ax, land="#d9d9d9", ocean="#ffffff")
    LON, LAT = np.meshgrid(c.LON, c.LAT)
    k = np.isfinite(cell)
    o = np.argsort(cell[k])
    lo, hi = float(np.nanmin(cell)), float(np.nanmax(cell))
    vmin, vmax = 10 ** np.floor(np.log10(lo)), 10 ** np.ceil(np.log10(hi))
    cmap = plt.get_cmap("viridis_r")
    im = ax.scatter(
        LON[k][o],
        LAT[k][o],
        c=cell[k][o],
        s=2.6,
        marker="s",
        linewidths=0,
        cmap=cmap,
        norm=LogNorm(vmin, vmax),
        transform=ccrs.PlateCarree(),
        zorder=2,
        rasterized=True,
    )
    ax.set_extent([-180, 180, mh.LAT_MIN, mh.LAT_MAX], crs=ccrs.PlateCarree())
    fs.fig_label(fig, SIZE, "a", 2, 2)
    cb_top = 4 + h + 3
    cax = fs.axmm(fig, SIZE, mh.top_box(H, 30, cb_top, 90, 3.2))
    cb = fig.colorbar(im, cax=cax, orientation="horizontal")
    cb.set_label(
        "Modelled storage headroom (km$^3$ per half-degree cell, specific yield 0.12)", labelpad=2
    )
    cb.outline.set_linewidth(0.4)
    mh.legend_box(
        fig,
        SIZE,
        cb_top - 2.5,
        130,
        48,
        8.0,
        [Patch(facecolor="#d9d9d9", edgecolor="#888888", linewidth=0.4)],
        ["Land without headroom"],
    )
    # panel b
    names = [n for n, _ in REGION_RULES] + ["Other"]
    reg = {}
    for n in names:
        rm = m & (lab == n)
        if rm.sum() == 0:
            continue
        reg[n] = [float((dh[rm] * s * area[rm]).sum() / 1e9) for s in SY]
    order = sorted(reg, key=lambda n: reg[n][1])  # smallest first -> largest at top of the axis
    b_top = cb_top + 3.2 + 17
    bh = 5.2 * len(order)
    axb = fs.axmm(fig, SIZE, mh.top_box(H, 50, b_top, 122, bh))
    capmax = max(r[2] for r in reg.values())
    col_x = capmax * 1.22
    for i, n in enumerate(order):
        v05, v12, v25 = reg[n]
        axb.barh(i, v12, height=0.5, color=fs.NAVY, edgecolor=fs.NAVY, zorder=2)
        for kw in (
            dict(color="white", lw=1.8, zorder=3, solid_capstyle="butt"),
            dict(color="black", lw=0.9, zorder=4),
        ):
            axb.plot([v05, v25], [i, i], **kw)
            axb.plot([v05, v05], [i - 0.2, i + 0.2], **kw)
            axb.plot([v25, v25], [i - 0.2, i + 0.2], **kw)
        axb.text(col_x, i, f"{v12:,.0f}", va="center", ha="right", fontsize=6)
    axb.set_yticks(range(len(order)))
    axb.set_yticklabels(order)
    axb.set_xlim(0, capmax * 1.24)
    axb.spines["right"].set_visible(False)
    axb.text(
        col_x,
        1.02,
        "Value at specific yield\n0.12 (km$^3$)",
        transform=axb.get_xaxis_transform(),
        ha="right",
        va="bottom",
        fontsize=6,
        linespacing=1.1,
    )
    axb.set_ylim(-0.6, len(order) - 0.4)
    axb.set_xlabel("Modelled storage headroom (km$^3$)")
    hs = [
        Patch(facecolor=fs.NAVY, edgecolor=fs.NAVY),
        Line2D([], [], color="black", lw=0.9, marker="|", ms=4),
    ]
    mh.legend_box(
        fig,
        SIZE,
        b_top + bh + 11,
        50,
        130,
        8.5,
        hs,
        [
            "Value at specific yield 0.12 (km$^3$), printed in the right-hand column",
            "Range from specific yield 0.05 to 0.25",
        ],
    )
    fs.fig_label(fig, SIZE, "b", 2, b_top - 4)
    OUT.mkdir(parents=True, exist_ok=True)
    fs.save(fig, OUT, "FigS_headroom")
    shares = {n: reg[n][1] / vol[0.12] for n in reg}
    print(
        json.dumps(
            dict(
                n=int(m.sum()),
                share_of_10857=m.sum() / 10857,
                vol=vol,
                median_m=float(np.median(dh[m])),
                cell_min=lo,
                cell_max=hi,
                regions=reg,
                shares=shares,
            ),
            indent=1,
        )
    )


if __name__ == "__main__":
    main()
