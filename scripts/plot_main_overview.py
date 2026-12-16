"""Figure 1 (Fig1_overview): classifier map, calibrated loss rate, threshold-crossing range plot, depletion comparison.

Data: RF_probability_greater_1cm.tif (panel a, 5 x 5 max pooling, dilation and smoothing for display),
data/analysis/preconsolidation_reference_sensitivity_annual.csv and .json (b, c), data/analysis/threshold_crossing.json (c).
Output: figures/Fig1_overview.{pdf,png}
"""

from __future__ import annotations

import os
import sys

for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(k, "4")

import cartopy.crs as ccrs
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rasterio
from matplotlib.colors import Normalize
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from scipy.ndimage import gaussian_filter

import figure_style_supplement as fs
import main_figure_helpers as mh

sys.path.insert(0, str(fs.HERE.parent))
from config import OUTPUT_DIR  # noqa: E402

RFP_TIF = OUTPUT_DIR / "UQ" / "RF_probability_greater_1cm.tif"
OUT = fs.FIGDIR
W, H = 183.0, 252.0
SIZE = (W, H)
NAVY = fs.NAVY
LIGHT_NAVY = "#9fb2d3"


def maxpool(arr, block):
    h, w = arr.shape
    nh, nw = h // block, w // block
    a = arr[: nh * block, : nw * block].reshape(nh, block, nw, block)
    with np.errstate(invalid="ignore"), __import__("warnings").catch_warnings():
        __import__("warnings").simplefilter("ignore")
        return np.nanmax(a, axis=(1, 3))


def dilate(arr, iters=2):
    out = arr.copy()
    for _ in range(iters):
        stack = np.stack(
            [
                np.roll(out, 1, axis=0),
                np.roll(out, -1, axis=0),
                np.roll(out, 1, axis=1),
                np.roll(out, -1, axis=1),
            ]
        )
        with np.errstate(invalid="ignore"):
            nbr = np.nanmax(stack, axis=0)
        out = np.where(np.isnan(out) & ~np.isnan(nbr), nbr, out)
    return out


def classifier_display():
    """Display processing for panel a: 5 x 5 max pooling, 10 dilations, Gaussian smoothing."""
    with rasterio.open(RFP_TIF) as src:
        arr = src.read(1).astype(np.float32)
        nd = src.nodata
        b = src.bounds
    if nd is not None:
        arr = np.where(arr == nd, np.nan, arr)
    arr = np.where(arr > 0, arr, np.nan)
    pooled = maxpool(arr, 5)
    del arr
    dil = dilate(pooled, iters=10)
    valid = np.isfinite(dil)
    filled = np.where(valid, dil, 0.0)
    sv = gaussian_filter(filled, sigma=1.5)
    sn = gaussian_filter(valid.astype(np.float32), sigma=1.5)
    with np.errstate(invalid="ignore", divide="ignore"):
        disp = np.where(sn > 1e-3, sv / sn, np.nan)
    disp = np.where(sn > 0.25, disp, np.nan)
    return disp, (b.left, b.right, b.bottom, b.top)


def panel_a(fig):
    ax, h = mh.map_axes(fig, SIZE, 14, 4, 162)
    mh.base_features(ax)
    disp, ext = classifier_display()
    cmap = plt.get_cmap("YlOrRd").copy()
    cmap.set_bad(alpha=0)
    im = ax.imshow(
        disp,
        extent=ext,
        origin="upper",
        transform=ccrs.PlateCarree(),
        cmap=cmap,
        norm=Normalize(0, 1),
        interpolation="nearest",
        zorder=2,
    )
    ax.set_extent([-180, 180, mh.LAT_MIN, mh.LAT_MAX], crs=ccrs.PlateCarree())
    cb_top = 4 + h + 3
    cax = fs.axmm(fig, SIZE, mh.top_box(H, 40, cb_top, 80, 3.2))
    cb = fig.colorbar(im, cax=cax, orientation="horizontal")
    cb.set_label(
        "Probability of subsidence of at least 1 cm per year (fraction, 2 km grid)", labelpad=2
    )
    cb.outline.set_linewidth(0.4)
    cb.set_ticks([0, 0.25, 0.5, 0.75, 1.0])
    # legend box for the background colours, own space to the right of the colour bar
    hs = [Patch(facecolor="#efeae3", edgecolor="#888888", linewidth=0.4)]
    mh.legend_box(fig, SIZE, cb_top - 1.2, 126, 50, 6.6, hs, ["Land without classifier output"])
    fs.fig_label(fig, SIZE, "a", 2, 2)
    return cb_top + 3.2 + 10.5


def load_series():
    d = pd.read_csv(fs.DATA / "preconsolidation_reference_sensitivity_annual.csv")
    js = fs.load("preconsolidation_reference_sensitivity.json")["watergap"]["s_1"]
    out = {}
    for rule in ("R0", "R1"):
        x = d[(d.hydrological_model == "watergap") & (d.s == 1.0) & (d.rule == rule)]
        h = x[x.period == "hindcast"].sort_values("year")
        c = x[x.period == "bau_continuation"].sort_values("year")
        a_h = js[rule]["alpha"]
        a_p = js[rule]["continuation"]["alpha_pathway"]
        out[rule] = dict(
            year=h.year.values,
            mean=h.calibrated_mean_km3_yr.values,
            lo=h.calibrated_min_km3_yr.values,
            hi=h.calibrated_max_km3_yr.values,
            cyear=c.year.values,
            cont=c.raw_mean_km3_yr.values * a_p,
            cont_hind_alpha=c.calibrated_mean_km3_yr.values,
            a_h=a_h,
            a_p=a_p,
        )
    return out


def panel_b(fig, top):
    S = load_series()
    ax = fs.axmm(fig, SIZE, mh.top_box(H, 14, top, 56, 40))
    axp = fs.axmm(fig, SIZE, mh.top_box(H, 73, top, 12, 40), sharey=ax)
    ax.axvspan(2010, 2015, color="#e6e6e6", zorder=0, lw=0)
    for rule, ls, lw in (("R0", "-", 1.6), ("R1", "--", 1.2)):
        s = S[rule]
        if rule == "R0":
            ax.fill_between(
                s["year"], s["lo"], s["hi"], color=LIGHT_NAVY, alpha=0.6, lw=0, zorder=1
            )
        ax.plot(s["year"], s["mean"], color=NAVY, ls=ls, lw=lw, zorder=3)
        ax.plot(s["cyear"], s["cont"], color=NAVY, ls=ls, lw=lw, zorder=3)
    ax.axvline(2014.5, color="#555555", ls=":", lw=0.7, zorder=2)
    axp.errorbar(
        [0],
        [17],
        yerr=[[17 - 11.5], [22 - 17]],
        fmt="s",
        color="black",
        ms=2.6,
        elinewidth=0.8,
        capsize=2.0,
        capthick=0.8,
        zorder=5,
    )
    axp.set_xlim(-1, 1)
    axp.set_xticks([0])
    axp.set_xticklabels(["2010 to\n2014"])
    axp.tick_params(axis="y", labelleft=False)
    axp.set_xlabel("Published\nestimate")
    ax.set_xlim(1900, 2100)
    ax.set_ylim(0, 46)
    ax.set_xlabel("Year")
    ax.set_ylabel("Rate of storage-capacity loss (km$^3$ yr$^{-1}$)")
    ax.set_xticks(range(1900, 2101, 50))
    ax.set_xticks(range(1900, 2101, 10), minor=True)
    hs = [
        Line2D([], [], color=NAVY, lw=1.6),
        Patch(facecolor=LIGHT_NAVY, alpha=0.6, linewidth=0),
        Line2D([], [], color=NAVY, lw=1.2, ls="--"),
        Patch(facecolor="#e6e6e6", edgecolor="#aaaaaa", linewidth=0.4),
        Line2D([], [], color="black", marker="s", ms=2.6, lw=0.8),
        Line2D([], [], color="#555555", ls=":", lw=0.7),
    ]
    ls_ = [
        "Median rule (reference configuration), mean of five climate models",
        "Range across the five climate models",
        "Own-minimum rule 1901 to 1920, mean of five climate models",
        "Calibration period 2010 to 2014",
        "Published rate 17 km$^3$ yr$^{-1}$, bounds 11.5 and 22",
        "End of history (2014); continuation to 2100, SSP3-7.0",
    ]
    mh.legend_box(fig, SIZE, top + 40 + 16, 8, 82, 25, hs, ls_)
    fs.fig_label(fig, SIZE, "b", 2, top - 3)
    return top + 40 + 16 + 25 + 4


def panel_d(fig, top):
    est = [
        ("Döll et al. (2014)", 113),
        ("Konikow (2011)", 145),
        ("Wada et al. (2012)", 204),
        ("Wada et al. (2010)", 283),
    ]
    ax = fs.axmm(fig, SIZE, mh.top_box(H, 33, top, 53, 25))
    ys = np.arange(len(est))[::-1]
    for (_nm, v), y in zip(est, ys):
        ax.barh(
            y, v, height=0.46, color="white", edgecolor="#555555", hatch="////", lw=0.4, zorder=1
        )
        ax.barh(y, 17, height=0.46, color=NAVY, edgecolor=NAVY, lw=0.4, zorder=2)
        ax.errorbar(
            [17],
            [y + 0.42],
            xerr=[[17 - 11.5], [22 - 17]],
            fmt="none",
            ecolor="black",
            elinewidth=0.8,
            capsize=1.6,
            capthick=0.8,
            zorder=4,
        )
        ax.text(v + 6, y, f"{v}", va="center", ha="left", fontsize=6)
    ax.set_yticks(ys)
    ax.set_yticklabels([n for n, _ in est])
    ax.set_xlim(0, 340)
    ax.set_ylim(-0.55, 3.75)
    ax.set_xlabel("Groundwater depletion (km$^3$ yr$^{-1}$)")
    sec = ax.secondary_xaxis("top", functions=(lambda x: x / 362.5, lambda x: x * 362.5))
    sec.set_xlabel("Sea-level equivalent (mm yr$^{-1}$)")
    sec.set_xticks([0, 0.2, 0.4, 0.6, 0.8])
    sec.spines["top"].set_visible(True)
    sec.spines["top"].set_linewidth(0.5)
    hs = [
        Patch(facecolor=NAVY, edgecolor=NAVY),
        Patch(facecolor="white", edgecolor="#555555", hatch="////", linewidth=0.4),
        Line2D([], [], color="black", lw=0.8, marker="|", ms=4),
    ]
    ls_ = [
        "Water released by inelastic compaction,\ncalibrated rate 17 km$^3$ yr$^{-1}$",
        "Remainder of the published depletion estimate",
        "Range of the calibrated rate, 11.5 to 22 km$^3$ yr$^{-1}$",
    ]
    mh.legend_box(fig, SIZE, top + 25 + 10, 8, 82, 19, hs, ls_)
    fs.fig_label(fig, SIZE, "d", 2, top - 11)
    return top + 25 + 11.5 + 19


def stagger(vals, thr=3.0, d=0.17):
    """Vertical offsets (row units) so that dots closer than thr (in %) never overlap."""
    order = np.argsort(vals)
    off = [0.0] * len(vals)
    grp = []

    def flush():
        if len(grp) > 1:
            for k, idx in enumerate(grp):
                off[idx] = d if k % 2 == 0 else -d

    prev = None
    for idx in order:
        if prev is not None and vals[idx] - vals[prev] < thr:
            grp.append(idx)
        else:
            flush()
            grp[:] = [idx]
        prev = idx
    flush()
    return off


def panel_c(fig, top, axh):
    t = fs.load("threshold_crossing.json")
    p = fs.load("preconsolidation_reference_sensitivity.json")
    wg_t = t["watergap"]["thresholds_mm_calibrated"]
    thr = [(k, 100 * wg_t[k]["count_fraction"]) for k in ("9.0", "4.5", "2.0", "0.9", "0.45")]
    ag = t["watergap"]["agreement_at_0.9mm_calibrated"]
    k_models = [100 * ag[">=2_of_5"]["count_fraction"], 100 * ag[">=1_of_5"]["count_fraction"]]

    def cross(m, s, r, key):
        return p[m][s][r]["crossing_by_2014"]["0.9mm"][key]

    r1 = [cross("watergap", "s_1", "R1", k) for k in ("all", "at_least_3", "at_least_1")]
    r2 = [cross("watergap", "s_1", "R2", k) for k in ("all", "at_least_3", "at_least_1")]
    hydro = [
        100 * t["cwatm"]["thresholds_mm_calibrated"]["0.9"]["count_fraction"],
        100 * wg_t["0.9"]["count_fraction"],
    ]
    cw = [cross("watergap", s, "R0", "at_least_1") for s in ("s_100", "s_10", "s_1")]
    cc = [cross("cwatm", s, "R0", "at_least_1") for s in ("s_100", "s_10", "s_1")]
    ref = 100 * wg_t["0.9"]["count_fraction"]
    rows = [
        ("Calibrated threshold (mm)", "9, 4.5, 2, 0.9, 0.45", [v for _, v in thr], 3),
        ("Climate models that must cross", "two of five, one of five", k_models, 1),
        ("Own-minimum rule 1901 to 1920", "five, three, one of five", r1, None),
        ("Own-minimum rule 1901 to 1950", "five, three, one of five", r2, None),
        ("Hydrological model", "CWatM, WaterGAP2-2e", hydro, 1),
        ("Conductivity, WaterGAP2-2e (m s$^{-1}$)", "10$^{-11}$, 10$^{-10}$, 10$^{-9}$", cw, 2),
        ("Conductivity, CWatM (m s$^{-1}$)", "10$^{-11}$, 10$^{-10}$, 10$^{-9}$", cc, None),
    ]
    ax = fs.axmm(fig, SIZE, mh.top_box(H, 138, top, 42, axh))
    n = len(rows)
    for i, (nm, lev, vals, _refidx) in enumerate(rows):
        y = n - 1 - i
        ax.plot(
            [min(vals), max(vals)], [y, y], color="#8aa0c8", lw=3.2, solid_capstyle="butt", zorder=2
        )
        off = stagger(vals)
        for j, v in enumerate(vals):
            ax.plot(
                v,
                y + off[j],
                marker="o",
                ms=3.0,
                mfc=NAVY,
                mec="white",
                mew=0.3,
                ls="none",
                zorder=4,
            )
        ax.text(
            -0.03,
            (y + 0.22),
            nm,
            transform=ax.get_yaxis_transform(),
            ha="right",
            va="center",
            fontsize=6,
        )
        ax.text(
            -0.03,
            (y - 0.22),
            lev,
            transform=ax.get_yaxis_transform(),
            ha="right",
            va="center",
            fontsize=6,
            color="#444444",
        )
    ax.axvline(ref, color="black", ls="--", lw=0.8, zorder=1)
    ax.set_xlim(0, 90)
    ax.set_ylim(-0.6, n - 0.4)
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("Eligible cells past the threshold by 2014 (%)")
    sec = ax.secondary_xaxis("top")
    sec.set_xticks([ref])
    sec.set_xticklabels([f"{ref:.1f}"])
    sec.tick_params(length=2.5)
    sec.spines["top"].set_visible(False)
    hs = [
        Line2D([], [], color="#8aa0c8", lw=3.2),
        Line2D([], [], marker="o", ms=3.0, mfc=NAVY, mec=NAVY, ls="none"),
        Line2D([], [], color="black", ls="--", lw=0.8),
    ]
    ls_ = [
        "Range from the smallest to the largest value of the row",
        "One value of the factor varied",
        f"Reference configuration, {ref:.1f} % (8,260 of 10,857 cells)",
    ]
    mh.legend_box(fig, SIZE, top + axh + 10, 94, 84, 16, hs, ls_)
    note = (
        "Second line of each label: levels of the factor, in the order\n"
        "of the markers from left to right. WaterGAP2-2e unless stated."
    )
    fig.text(
        94 / W,
        1 - (top + axh + 10 + 16 + 3) / H,
        note,
        fontsize=6,
        va="top",
        ha="left",
        color="#333333",
    )
    fs.fig_label(fig, SIZE, "c", 92, top - 8)
    return top + axh


def main():
    fs.setup()
    fig = plt.figure(figsize=(W * fs.MM, H * fs.MM))
    nxt = panel_a(fig)
    top_b = nxt + 5
    nb = panel_b(fig, top_b)
    top_d = nb + 12
    panel_d(fig, top_d)
    # right column: panel c from the top of b to the bottom of the axis of d
    panel_c(fig, top_b + 5, top_d + 25 - (top_b + 5))
    OUT.mkdir(parents=True, exist_ok=True)
    fs.save(fig, OUT, "Fig1_overview")


if __name__ == "__main__":
    main()
