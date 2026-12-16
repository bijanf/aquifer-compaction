"""Water Hazard Index under Gini and SHAP weights, hotspot agreement, and hotspot
retention under alternative constructions (whi_variants.py). Uses the display
pipeline of plot_shap_whi_compare.py (20-pixel max-pool, neighbour-max dilation,
Robinson projection).
Inputs: UQ/ICWHI_P.tif, UQ/WHI_SHAP.tif, model_output/diagnostics/whi_variants.json
Output: figures/whi_sensitivity.pdf
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("pdf")
import cartopy.crs as ccrs  # noqa: E402
import cartopy.feature as cfeature  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import rasterio  # noqa: E402
from matplotlib.colors import BoundaryNorm, ListedColormap, Normalize  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
from plot_shap_whi_compare import BLOCK, DILATE_ITERS, dilate_valid, maxpool  # noqa: E402

FIGDIR = REPO / "figures"
VAR = json.loads((REPO / "model_output" / "diagnostics" / "whi_variants.json").read_text())

plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
        "font.size": 6,
        "axes.labelsize": 6,
        "xtick.labelsize": 6,
        "ytick.labelsize": 6,
        "legend.fontsize": 6,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "savefig.dpi": 300,
    }
)


def read(tif):
    with rasterio.open(tif) as s:
        a = s.read(1).astype(np.float32)
        nd = s.nodata
        t = s.transform
    if nd is not None:
        a = np.where(a == nd, np.nan, a)
    a = np.where(a < -1, np.nan, a)
    return a, t


gini, t = read(REPO / "model_output/UQ/ICWHI_P.tif")
shap, _ = read(REPO / "model_output/UQ/WHI_SHAP.tif")


def display(arr, clip=True):
    a = np.clip(arr, 0, 1) if clip else arr
    pool = maxpool(np.where(np.isfinite(a), a, np.nan), BLOCK)
    disp = dilate_valid(pool, iters=DILATE_ITERS)
    sh, sw = disp.shape
    lons = t.c + np.arange(sw + 1) * t.a * BLOCK
    lats = t.f + np.arange(sh + 1) * t.e * BLOCK
    return disp, lons, lats


# hotspot agreement classes on the native grid: 0 neither, 1 SHAP only, 2 Gini only, 3 both
both_valid = np.isfinite(gini) & np.isfinite(shap)
cls = np.full(gini.shape, np.nan, dtype=np.float32)
g_hot = gini >= 0.75
s_hot = shap >= 0.75
cls[both_valid] = 0
cls[both_valid & s_hot & ~g_hot] = 1
cls[both_valid & g_hot & ~s_hot] = 2
cls[both_valid & g_hot & s_hot] = 3

gd, lons, lats = display(gini)
sd, _, _ = display(shap)
cd, _, _ = display(cls, clip=False)
del gini, shap, cls

fig = plt.figure(figsize=(7.09, 4.9))
gs = fig.add_gridspec(
    nrows=4,
    ncols=2,
    height_ratios=[1.0, 0.04, 1.0, 0.05],
    width_ratios=[1.0, 1.0],
    left=0.02,
    right=0.98,
    top=0.97,
    bottom=0.04,
    hspace=0.26,
    wspace=0.10,
)


def basemap(ax):
    ax.set_global()
    ax.add_feature(cfeature.OCEAN, facecolor="#eaf2fb", zorder=0)
    ax.add_feature(cfeature.LAND, facecolor="#f0ede8", zorder=1)
    ax.add_feature(cfeature.COASTLINE, linewidth=0.3, color="#3a3a3a", zorder=3)
    ax.add_feature(cfeature.BORDERS, linewidth=0.2, color="#888888", zorder=3)


def label(ax, tag):
    ax.text(
        0.0,
        1.03,
        tag,
        transform=ax.transAxes,
        fontsize=7,
        fontweight="bold",
        va="bottom",
        ha="left",
    )


cmap = plt.get_cmap("YlOrRd").copy()
cmap.set_bad(alpha=0)
norm = Normalize(0, 1)
axa = fig.add_subplot(gs[0, 0], projection=ccrs.Robinson())
axb = fig.add_subplot(gs[0, 1], projection=ccrs.Robinson())
for ax, d, tag in ((axa, gd, "a"), (axb, sd, "b")):
    basemap(ax)
    im = ax.pcolormesh(
        lons,
        lats,
        np.ma.masked_invalid(d),
        transform=ccrs.PlateCarree(),
        cmap=cmap,
        norm=norm,
        shading="flat",
        zorder=2,
        rasterized=True,
    )
    label(ax, tag)
cax = fig.add_subplot(gs[1, :])
pos = cax.get_position()
cax.set_position([pos.x0 + 0.25 * pos.width, pos.y0, 0.5 * pos.width, pos.height])
cb = fig.colorbar(im, cax=cax, orientation="horizontal")
cb.set_ticks([0, 0.25, 0.5, 0.75, 1.0])
cb.set_label("WHI (weighted mean percentile rank of the susceptibility drivers)", fontsize=6)
cb.ax.tick_params(labelsize=6, length=2)

axc = fig.add_subplot(gs[2, 0], projection=ccrs.Robinson())
basemap(axc)
ccols = ["#d9d9d9", "#4a7ab5", "#f6b26b", "#7f1d1d"]
cmap_c = ListedColormap(ccols)
cmap_c.set_bad(alpha=0)
axc.pcolormesh(
    lons,
    lats,
    np.ma.masked_invalid(cd),
    transform=ccrs.PlateCarree(),
    cmap=cmap_c,
    norm=BoundaryNorm([-0.5, 0.5, 1.5, 2.5, 3.5], 4),
    shading="flat",
    zorder=2,
    rasterized=True,
)
label(axc, "c")
lax = fig.add_subplot(gs[3, 0])
lax.axis("off")
handles = [
    Patch(facecolor=ccols[3], label="Hotspot in both"),
    Patch(facecolor=ccols[2], label="Gini only"),
    Patch(facecolor=ccols[1], label="SHAP only"),
    Patch(facecolor=ccols[0], label="Neither"),
]
lax.legend(
    handles=handles,
    loc="upper center",
    ncol=4,
    frameon=False,
    handlelength=1.2,
    columnspacing=1.0,
    fontsize=6,
)

axd = fig.add_subplot(gs[2, 1])
vp = VAR["vs_published"]
rows = [
    ("Equal weights", vp["equal_weights"]),
    ("SHAP weights", vp["shap_top4"]),
    ("River term inverted", vp["river_inverted"]),
]
y = np.arange(len(rows))[::-1]
kept = [100 * r[1]["frac_ref_hot_kept"] for r in rows]
axd.barh(y, kept, color="#8c6d46", height=0.55)
for yi, (_name, r), k in zip(y, rows, kept):
    axd.text(k + 1.5, yi, f"{k:.0f}%  (r = {r['pearson']:.2f})", va="center", fontsize=6)
axd.set_yticks(y)
axd.set_yticklabels([r[0] for r in rows])
axd.set_xlim(0, 100)
axd.set_xlabel("Published hotspot cells (WHI ≥ 0.75) that remain hotspots (%)")
axd.spines[["top", "right"]].set_visible(False)
axd.tick_params(length=2)
label(axd, "d")
pos = axd.get_position()
axd.set_position(
    [pos.x0 + 0.24 * pos.width, pos.y0 + 0.16 * pos.height, 0.72 * pos.width, 0.70 * pos.height]
)

FIGDIR.mkdir(parents=True, exist_ok=True)
fig.savefig(FIGDIR / "whi_sensitivity.pdf", bbox_inches="tight")
print("wrote", FIGDIR / "whi_sensitivity.pdf")
