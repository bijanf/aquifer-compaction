"""Workflow schematic (FigS_workflow): two separate chains, classifier (left) and consolidation model (right).
No data are plotted. Output: figures/FigS_workflow.{pdf,png}
"""

from __future__ import annotations

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

import figure_style_supplement as fs

OUT = fs.FIGDIR
W, H = 183.0, 165.0
BLUE_F, BLUE_E = "#cfe5f5", "#0072B2"
ORG_F, ORG_E = "#fbe0cc", "#D55E00"
FS = 6.8


def box(ax, cx, top, w, h, text, fc, ec):
    ax.add_patch(
        FancyBboxPatch((cx - w / 2, top - h), w, h, boxstyle="square,pad=0", fc=fc, ec=ec, lw=0.9)
    )
    ax.text(cx, top - h / 2, text, ha="center", va="center", fontsize=FS, linespacing=1.3)
    return top - h


def arrow(ax, x, y0, y1, ec):
    ax.annotate(
        "",
        xy=(x, y1),
        xytext=(x, y0),
        arrowprops=dict(arrowstyle="-|>", color=ec, lw=1.0, shrinkA=0, shrinkB=0),
    )


def chain(ax, cx, w, title, items, fc, ec, top=161.0, gap=7.0):
    top = box(ax, cx, top, w, 8, title, ec, ec) if False else top
    # chain title as a filled header box (text white on dark colour would break the single text style: keep black on tint)
    y = box(ax, cx, top, w, 8, title, "white", ec)
    for text, h in items:
        arrow(ax, cx, y, y - gap, ec)
        y = box(ax, cx, y - gap, w, h, text, fc, ec)
    return y


def main():
    fs.setup()
    plt.rcParams["font.size"] = FS
    fig = plt.figure(figsize=(W * fs.MM, (H - 15) * fs.MM))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(15, H)
    ax.axis("off")
    wl, wr = 68, 82
    cl, cr = 40, 138
    # left chain: two input boxes merge into the random forest
    ax.add_patch(
        FancyBboxPatch(
            (cl - wl / 2, 161 - 8), wl, 8, boxstyle="square,pad=0", fc="white", ec=BLUE_E, lw=0.9
        )
    )
    ax.text(cl, 157, "Classifier", ha="center", va="center", fontsize=FS)
    y_in_top = 161 - 8 - 7
    bw = 32.5
    for x, t in (
        (
            cl - wl / 2 + bw / 2,
            "InSAR classes of vertical\nland motion (three classes;\n44,114 samples)",
        ),
        (cl + wl / 2 - bw / 2, "21 predictors\non a 2 km grid"),
    ):
        box(ax, x, y_in_top, bw, 17, t, BLUE_F, BLUE_E)
        arrow(ax, x, 161 - 8, y_in_top, BLUE_E)
    y = y_in_top - 17
    # arrows from both inputs to the random forest
    y_rf = y - 8
    for x in (cl - wl / 2 + bw / 2, cl + wl / 2 - bw / 2):
        arrow(ax, x, y, y_rf, BLUE_E)
    y = box(ax, cl, y_rf, wl, 10, "Random forest", BLUE_F, BLUE_E)
    arrow(ax, cl, y, y - 7, BLUE_E)
    y = box(
        ax,
        cl,
        y - 7,
        wl,
        16,
        "Map of the probability of subsidence\nof at least 1 cm per year\n(2 km grid)",
        BLUE_F,
        BLUE_E,
    )
    arrow(ax, cl, y, y - 7, BLUE_E)
    y = box(
        ax,
        cl,
        y - 7,
        wl,
        18,
        "Used for\nspatial pattern of susceptibility (Fig. 1a)\nvolume of the map (supplement)",
        BLUE_F,
        BLUE_E,
    )
    y_left_end = y
    # right chain
    items = [
        (
            "Groundwater storage of two global hydrological\nmodels (WaterGAP2-2e, CWatM) driven by five\nclimate models; half-degree grid, 1901 to 2100",
            14,
        ),
        ("Head-equivalent forcing", 8),
        (
            "10,857 eligible cells\n(clay mass fraction above 0.15 and\nconfined likelihood above 0.5)",
            14,
        ),
        ("One-dimensional consolidation model\nwith a preconsolidation head", 12),
        (
            "One global calibration factor so that the loss\nof 2010 to 2014 equals the published\n17 km$^3$ yr$^{-1}$",
            14,
        ),
        (
            "Results\nshare of cells past the threshold\nloss history and projections\npathways of reduced drawdown\nexposure",
            24,
        ),
    ]
    y_right_end = chain(ax, cr, wr, "Consolidation model", items, ORG_F, ORG_E, gap=6.0)
    ax.text(
        W / 2,
        min(y_left_end, y_right_end) - 8,
        "The classifier supplies no input to the consolidation model.",
        ha="center",
        va="center",
        fontsize=FS,
    )
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / "FigS_workflow.pdf")
    fig.savefig(OUT / "FigS_workflow.png", dpi=300)
    print(y_left_end, y_right_end)


if __name__ == "__main__":
    main()
