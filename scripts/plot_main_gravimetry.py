"""Main Figure 4: (a) modelled storage-capacity loss against the GRACE decline per 1 degree cell; (b) detectability of the
modelled water of compaction (loss of 2010 to 2014, WaterGAP2-2e, reference rule R0) in the 3 degree JPL mascons.
Data: model_output/grace/{grace_trend_1deg,capacity_loss_1deg}.tif (panel a);
grace_detectability.py functions and data/analysis/consolidation_cell_fields.npz (panel b).
Run: python plot_main_gravimetry.py
Output: figures/Fig4_gravimetry.{pdf,png}; data/analysis/main_gravimetry_counts.json
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import rasterio  # noqa: E402
from matplotlib.colors import ListedColormap  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

import capacity_common as cc  # noqa: E402
import figure_style_supplement as fs  # noqa: E402
import grace_detectability as gd  # noqa: E402

FIGOUT = fs.FIGDIR
SIZE = (183.0, 186.0)
BASINS = [
    ("Central Valley", -122.5, 35.0, -119.0, 40.5, "alluvial"),
    ("High Plains", -104.0, 32.0, -97.0, 43.0, "alluvial"),
    ("Indo-Gangetic", 73.0, 22.0, 90.0, 32.0, "alluvial"),
    ("North China Plain", 113.0, 34.0, 120.0, 41.0, "alluvial"),
    ("Iran Central", 48.0, 29.0, 60.0, 38.0, "alluvial"),
    ("Arabian Shield", 40.0, 20.0, 55.0, 30.0, "alluvial"),
    ("Murray-Darling", 140.0, -37.0, 150.0, -29.0, "alluvial"),
    ("Mexico Valley", -100.5, 19.0, -98.0, 20.8, "endorheic"),
    ("Bengal Delta", 88.0, 21.5, 92.5, 25.5, "deltaic"),
    ("Nile Delta", 29.5, 30.0, 32.5, 32.5, "deltaic"),
    ("Java (Jakarta)", 106.3, -7.0, 107.5, -5.8, "deltaic"),
    ("Nubian Sandstone", 22.0, 19.0, 34.0, 30.0, "fossil"),
    ("NW Sahara", 1.0, 28.0, 12.0, 35.0, "fossil"),
]
ARCH = {
    "alluvial": ("o", "#0072B2", "Alluvial-plain irrigation regions"),
    "endorheic": ("s", "#CC79A7", "Endorheic megacity region"),
    "deltaic": ("^", "#009E73", "Deltaic megacity regions"),
    "fossil": ("D", "#D55E00", "Fossil aquifer regions"),
}
CLASS_COL = ["#EBEBEB", "#A6C8E4", "#3F7FBF", "#0B2A5B"]


def rd(name):
    with rasterio.open(cc.GRACE_DIR / name) as s:
        a = s.read(1).astype(float)
        a[a == s.nodata] = np.nan
    return a


def panel_a(ax):
    g, c = rd("grace_trend_1deg.tif"), rd("capacity_loss_1deg.tif")
    m = np.isfinite(g) & np.isfinite(c) & (g < -0.02) & (c > 0)
    arch = np.full(g.shape, "other", dtype=object)
    for _, lo, la, loM, laM, a in BASINS:
        arch[
            int(np.floor(90 - laM)) : int(np.ceil(90 - la)),
            int(np.floor(lo + 180)) : int(np.ceil(loM + 180)),
        ] = a
    gx, cy, aa = -g[m], c[m], arch[m]
    n = {"all": int(m.sum())}
    o = aa == "other"
    ax.scatter(gx[o], cy[o], s=2.5, c="#9A9A9A", marker=".", lw=0, zorder=2)
    n["other"] = int(o.sum())
    for k, (mk, col, _) in ARCH.items():
        s = aa == k
        n[k] = int(s.sum())
        ax.scatter(
            gx[s],
            cy[s],
            s=11,
            marker=mk,
            facecolor=col,
            edgecolor="black",
            linewidths=0.3,
            zorder=3,
        )
    xd = np.array([0.015, 10.0])
    for r, ls in ((1.0, "-"), (0.5, "--"), (0.1, ":")):
        ax.plot(xd, r * xd, ls=ls, color="#333333", lw=0.8, zorder=1)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(0.015, 10)
    ax.set_ylim(5e-5, 15)
    ax.set_xlabel("Decline of total water storage observed by GRACE (cm per year)")
    ax.set_ylabel(
        "Capacity loss associated with the classifier map\n(cm per year, water equivalent)"
    )
    ax.grid(True, which="major", lw=0.3, color="#E6E6E6", zorder=0)
    ax.set_axisbelow(True)
    h = [Line2D([], [], marker=".", ls="none", color="#9A9A9A", markersize=4)]
    l = ["Other cells"]
    for mk, col, lab in ARCH.values():
        h.append(
            Line2D(
                [],
                [],
                marker=mk,
                ls="none",
                markerfacecolor=col,
                markeredgecolor="black",
                markeredgewidth=0.3,
                markersize=3.8,
            )
        )
        l.append(lab)
    for _r, ls, lab in (
        (1.0, "-", "Loss equals decline (ratio 1)"),
        (0.5, "--", "Ratio 0.5"),
        (0.1, ":", "Ratio 0.1"),
    ):
        h.append(Line2D([], [], ls=ls, color="#333333", lw=0.8))
        l.append(lab)
    return h, l, n


def mascon_classes():
    m = gd.load_mascons()
    tr = gd.mascon_trends(m)
    area = cc.cell_area_m2(0.5)
    loss = cc.cell_fields_2010_2014(fs.DATA)["watergap_R0"]
    _, st = gd.signal_distribution(loss, area, m, tr)
    ratio = st["signal"] / (2 * tr["se_inflated"])
    has = st["vol"] > 0
    cls = np.where(~has, 0, np.where(ratio < 1, 1, np.where(ratio <= 3, 2, 3)))
    idx = np.searchsorted(m["ids"], m["mid"].ravel())
    grid = cls[idx].reshape(m["mid"].shape).astype(float)
    grid[(m["land"] != 1) & (grid == 0)] = np.nan
    info = {
        "n_mascons": int(m["ids"].size),
        "n_with_loss": int(has.sum()),
        "n_below_1": int((cls == 1).sum()),
        "n_1_to_3": int((cls == 2).sum()),
        "n_above_3": int((cls == 3).sum()),
        "n_without_loss": int((cls == 0).sum()),
        "total_loss_km3_yr": float(st["vol"].sum()),
        "loss_share_by_class": {
            k: float(st["vol"][cls == k].sum() / st["vol"].sum()) for k in (1, 2, 3)
        },
    }
    top = np.argsort(-np.where(has, ratio, -1))[:8]
    info["top_mascons"] = [
        {
            "id": int(m["ids"][i]),
            "lat": float(m["row"][i]),
            "ratio": float(ratio[i]),
            "signal_cm_yr": float(st["signal"][i]),
            "two_se_cm_yr": float(2 * tr["se_inflated"][i]),
            "row": int(m["row"][i]),
            "col": int(m["col"][i]),
            "lat_deg": float(89.75 - 0.5 * m["row"][i]),
            "lon_deg": float(-179.75 + 0.5 * m["col"][i]),
        }
        for i in top
    ]
    return grid, info


def main() -> None:
    import cartopy.crs as ccrs
    import cartopy.feature as cfeature

    fs.setup()
    fig = plt.figure(figsize=(SIZE[0] * fs.MM, SIZE[1] * fs.MM))
    H = SIZE[1]
    ax_a = fs.axmm(fig, SIZE, (17, H - 6 - 66, 105, 66))
    h, l, n = panel_a(ax_a)
    fig.legend(
        h,
        l,
        loc="center",
        bbox_to_anchor=(154.5 / SIZE[0], (H - 6 - 33) / H),
        frameon=True,
        fontsize=6,
        labelspacing=0.6,
        handlelength=2.2,
        borderpad=0.7,
    )
    grid, info = mascon_classes()
    ax_b = fs.axmm(fig, SIZE, (3, H - 92 - 78, 177, 78), projection=ccrs.Robinson())
    ax_b.set_extent([-180, 180, -60, 85], crs=ccrs.PlateCarree())
    lon = np.linspace(-180, 180, grid.shape[1] + 1)
    lat = np.linspace(90, -90, grid.shape[0] + 1)
    cmap = ListedColormap(CLASS_COL)
    ax_b.pcolormesh(
        lon,
        lat,
        np.ma.masked_invalid(grid),
        cmap=cmap,
        vmin=-0.5,
        vmax=3.5,
        transform=ccrs.PlateCarree(),
        shading="flat",
        rasterized=True,
        zorder=2,
    )
    ax_b.add_feature(cfeature.COASTLINE, linewidth=0.3, edgecolor="#555555", zorder=3)
    ax_b.spines["geo"].set_visible(False)
    hb = [
        Patch(facecolor=CLASS_COL[0], edgecolor="#999999", lw=0.4),
        Patch(facecolor=CLASS_COL[1], edgecolor="#999999", lw=0.4),
        Patch(facecolor=CLASS_COL[2], edgecolor="#999999", lw=0.4),
        Patch(facecolor=CLASS_COL[3], edgecolor="#999999", lw=0.4),
    ]
    lb = ["Mascon without modelled loss", "Ratio below 1", "Ratio 1 to 3", "Ratio above 3"]
    lb2 = fig.add_axes([20 / SIZE[0], 4 / H, 143 / SIZE[0], 10 / H])
    lb2.set_xticks([])
    lb2.set_yticks([])
    for s in lb2.spines.values():
        s.set_visible(True)
        s.set_linewidth(0.5)
        s.set_edgecolor("#BBBBBB")
    lb2.legend(
        hb,
        lb,
        loc="center",
        ncol=4,
        frameon=False,
        fontsize=6,
        columnspacing=1.6,
        handlelength=1.6,
        title="Ratio of the mascon-mean modelled water of compaction (2010 to 2014) to the uncertainty of the GRACE trend (2002 to 2019)",
        title_fontsize=6,
    )
    fs.fig_label(fig, SIZE, "a", 1.0, 2.5)
    fs.fig_label(fig, SIZE, "b", 1.0, 88.0)
    FIGOUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGOUT / "Fig4_gravimetry.pdf")
    fig.savefig(FIGOUT / "Fig4_gravimetry.png", dpi=300)
    info["panel_a_cells"] = n
    (fs.DATA / "main_gravimetry_counts.json").write_text(json.dumps(info, indent=1))
    print(json.dumps(info, indent=1))


if __name__ == "__main__":
    main()
