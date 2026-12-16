"""Supplementary figure: half-degree cells with at least three wells that hold at least ten annual values in 2000 to 2014.
Data: data/analysis/well_trend_comparison_cells.csv (well_trend_comparison.py): n_wells_2000_2014 >= 3 selects the 1,526 cells,
column eligible (aquitard-eligible cell) splits them into 508 eligible and 1,018 other cells.
Output: figures/FigS_wells_map.{pdf,png}
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

import figure_style_supplement as fs  # noqa: E402

FIGOUT = fs.FIGDIR
SIZE = (183.0, 162.0)
C_EL, C_OT, LAND = "#1b3a6b", "#8FB1D9", "#EFEFEF"
EXT = {"North America": (-128, -64, 24, 54), "Europe": (-10, 30, 36, 70)}


def main() -> None:
    import cartopy.crs as ccrs
    import cartopy.feature as cfeature

    fs.setup()
    d = pd.read_csv(fs.DATA / "well_trend_comparison_cells.csv")
    d = d[d.n_wells_2000_2014 >= 3]
    el, ot = d[d.eligible == 1], d[d.eligible == 0]
    print("cells", len(d), "eligible", len(el), "other", len(ot))
    W, H = SIZE
    fig = plt.figure(figsize=(W * fs.MM, H * fs.MM))

    def base(ax, ext):
        ax.set_extent(ext, crs=ccrs.PlateCarree())
        ax.add_feature(cfeature.LAND, facecolor=LAND, edgecolor="none", zorder=0)
        ax.add_feature(cfeature.COASTLINE, linewidth=0.3, edgecolor="#555555", zorder=3)
        ax.add_feature(cfeature.BORDERS, linewidth=0.2, edgecolor="#999999", zorder=3)
        ax.spines["geo"].set_visible(False)

    ax0 = fs.axmm(fig, SIZE, (3, H - 6 - 86, 177, 86), projection=ccrs.Robinson())
    base(ax0, (-180, 180, -60, 85))
    pc = ccrs.PlateCarree()
    # world map: markers of about 1.6 mm so that each cell is visible; enlarged panels draw true 0.5 degree cells
    for sub, col in ((ot, C_OT), (el, C_EL)):
        ax0.scatter(
            sub.lon,
            sub.lat,
            s=4.5,
            marker="s",
            facecolor=col,
            edgecolor="none",
            transform=pc,
            zorder=4,
            rasterized=True,
        )

    # enlarged panels
    boxes = {"North America": (6, H - 99 - 46, 98, 46), "Europe": (116, H - 99 - 46, 56, 46)}
    for name, (l, b, w, h) in boxes.items():
        ax = fs.axmm(fig, SIZE, (l, b, w, h), projection=ccrs.PlateCarree())
        base(ax, EXT[name])
        for sub, col in ((ot, C_OT), (el, C_EL)):
            s = sub[
                (sub.lon > EXT[name][0] - 1)
                & (sub.lon < EXT[name][1] + 1)
                & (sub.lat > EXT[name][2] - 1)
                & (sub.lat < EXT[name][3] + 1)
            ]
            ax.scatter(s.lon, s.lat, s=0, transform=pc)
            for la, lo in zip(s.lat, s.lon):
                ax.fill(
                    [lo - 0.25, lo + 0.25, lo + 0.25, lo - 0.25],
                    [la - 0.25, la - 0.25, la + 0.25, la + 0.25],
                    color=col,
                    lw=0,
                    transform=pc,
                    zorder=4,
                )
    fs.fig_label(fig, SIZE, "a", 1.0, 2.5)
    fs.fig_label(fig, SIZE, "b", 1.0, 92.0)
    fs.fig_label(fig, SIZE, "c", 111.0, 92.0)
    lax = fig.add_axes([20 / W, 4 / H, 143 / W, 11 / H])
    lax.set_xticks([])
    lax.set_yticks([])
    for s in lax.spines.values():
        s.set_visible(True)
        s.set_linewidth(0.5)
        s.set_edgecolor("#BBBBBB")
    h = [
        Line2D(
            [],
            [],
            marker="s",
            ls="none",
            markerfacecolor=C_EL,
            markeredgecolor="none",
            markersize=5,
        ),
        Line2D(
            [],
            [],
            marker="s",
            ls="none",
            markerfacecolor=C_OT,
            markeredgecolor="none",
            markersize=5,
        ),
    ]
    l = [
        f"Cell eligible for the consolidation model (n = {len(el)})",
        f"Other cell (n = {len(ot):,})",
    ]
    lax.legend(
        h,
        l,
        loc="center",
        ncol=2,
        frameon=False,
        fontsize=6,
        columnspacing=2.5,
        title=f"Half-degree cells with at least three wells that hold at least ten annual values in 2000 to 2014 (n = {len(d):,})",
        title_fontsize=6,
    )
    FIGOUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGOUT / "FigS_wells_map.pdf")
    fig.savefig(FIGOUT / "FigS_wells_map.png", dpi=300)


if __name__ == "__main__":
    main()
