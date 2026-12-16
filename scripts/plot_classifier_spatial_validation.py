"""Figure: classifier skill under three validation schemes, calibration, and skill by region.

Reads classifier_spatial_validation.json and writes classifier_spatial_validation.pdf and .png.
"""

from __future__ import annotations

import argparse
import textwrap
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

import figure_style_supplement as fs

POOLED = [0.0]
SCHEMES = [
    ("a_random_split_70_30", "Random split 70/30", fs.LIGHT, ""),
    ("b_random_10fold", "Random ten-fold", fs.BLUE, "////"),
    ("c_region_grouped_10fold", "Regions held out, ten-fold", fs.ORANGE, ""),
]


def metrics(s: dict) -> list:
    pc = s["per_class"]
    return [s["balanced_accuracy"], s["f1_macro"], pc["5"]["recall"], pc["10"]["recall"]]


def panel_bars(ax, d: dict) -> None:
    labels = ["Balanced\naccuracy", "Macro\nF1", "Recall\n1 to 5\ncm/yr", "Recall\nabove 5\ncm/yr"]
    x = np.arange(4)
    w = 0.26
    for i, (key, name, col, hatch) in enumerate(SCHEMES):
        ax.bar(
            x + (i - 1) * w,
            metrics(d["schemes"][key]),
            w,
            color=col,
            edgecolor="black",
            linewidth=0.4,
            hatch=hatch,
            label=name,
        )
    ax.set_xticks(x, labels)
    ax.set_ylim(0, 1.0)
    ax.set_yticks(np.arange(0, 1.01, 0.2))
    ax.set_ylabel("Score")


def reliability(s: dict):
    r = [b for b in s["binary_event_ge_1cm"]["reliability"] if b["count"] > 0]
    return (
        np.array([b["mean_forecast"] for b in r]),
        np.array([b["observed_frequency"] for b in r]),
        np.array([b["count"] for b in r]),
        np.array([(b["bin_low"] + b["bin_high"]) / 2 for b in r]),
    )


def panel_reliability(ax, axh, d: dict) -> None:
    raw = reliability(d["schemes"]["c_region_grouped_10fold"])
    iso = reliability(d["schemes"]["c_region_grouped_10fold_isotonic"])
    ax.plot([0, 1], [0, 1], color=fs.GREY, lw=0.6, ls="-", label="Perfect calibration")
    ax.plot(raw[0], raw[1], color=fs.ORANGE, marker="o", ls="-", label="Raw probability")
    ax.plot(
        iso[0],
        iso[1],
        color=fs.BLUE,
        marker="s",
        ls="--",
        mfc="white",
        label="After isotonic recalibration",
    )
    ax.set_xlim(0, 1)
    ax.set_ylim(-0.03, 1.05)
    ax.set_yticks(np.arange(0, 1.01, 0.2))
    ax.set_ylabel("Observed frequency")
    ax.tick_params(labelbottom=False)
    axh.bar(raw[3] - 0.021, raw[2], 0.04, color=fs.ORANGE, edgecolor="black", linewidth=0.3)
    axh.bar(
        iso[3] + 0.021, iso[2], 0.04, color="white", edgecolor=fs.BLUE, hatch="////", linewidth=0.9
    )
    axh.set_yscale("log")
    axh.set_ylim(1, 5e4)
    axh.set_yticks([10, 1e3])
    axh.set_yticklabels(["10", "10$^3$"])
    axh.set_xlabel("Mean predicted probability of subsidence\nof at least 1 cm/yr")
    axh.set_ylabel("Number of samples", fontsize=5.8)


def panel_regions(ax, axn, d: dict) -> None:
    rows = [
        (r["name"], r["binary_event_ge_1cm"]["roc_auc"], r["n"])
        for r in d["leave_one_region_out"]
        if r["binary_event_ge_1cm"]["roc_auc"] is not None and r["n"] >= 500
    ]
    rows.sort(key=lambda t: t[1])
    y = np.arange(len(rows))
    pooled = d["schemes"]["c_region_grouped_10fold"]["binary_event_ge_1cm"]["roc_auc"]
    POOLED[0] = pooled
    ax.axvline(0.5, color=fs.GREY, ls="--", lw=0.7)
    ax.axvline(pooled, color=fs.BLACK, ls="-", lw=0.7)
    ax.plot(
        [r[1] for r in rows],
        y,
        ls="none",
        marker="o",
        color=fs.ORANGE,
        mec="black",
        mew=0.4,
        ms=4.5,
    )
    ax.set_yticks(y, ["\n".join(textwrap.wrap(r[0], 22)) for r in rows])
    ax.set_xlim(0.3, 0.9)
    ax.set_ylim(-0.6, len(rows) - 0.4)
    ax.set_xlabel("Area under the ROC curve")
    axn.set_ylim(ax.get_ylim())
    axn.axis("off")
    axn.text(0.0, len(rows) - 0.3, "Samples", ha="left", va="bottom", fontsize=6)
    for yi, r in zip(y, rows):
        axn.text(0.0, yi, f"{r[2]:,}", ha="left", va="center", fontsize=6)


def legends(fig, size, ax_b) -> None:
    """Legends sit directly under the panel they belong to."""

    def put(handles, labels, x_mm, y_mm):
        fig.legend(
            handles,
            labels,
            loc="upper left",
            bbox_to_anchor=(x_mm / size[0], y_mm / size[1]),
            borderaxespad=0,
        )

    put(
        [Patch(facecolor=c, edgecolor="black", linewidth=0.4, hatch=h) for _, _, c, h in SCHEMES],
        [n for _, n, _, _ in SCHEMES],
        11,
        25,
    )
    hb, lb = ax_b.get_legend_handles_labels()
    hb += [
        Patch(facecolor=fs.ORANGE, edgecolor="black", linewidth=0.4),
        Patch(facecolor="white", edgecolor=fs.BLUE, hatch="////", linewidth=0.9),
    ]
    lb += ["Samples per bin, raw", "Samples per bin, recalibrated"]
    put(hb, lb, 61, 22)
    put(
        [Line2D([], [], color=fs.GREY, ls="--", lw=0.7), Line2D([], [], color="black", lw=0.7)],
        ["No skill (0.5)", f"All regions held out ({POOLED[0]:.2f})"],
        125,
        28,
    )


def build() -> plt.Figure:
    fs.setup()
    d = fs.load("classifier_spatial_validation.json")
    size = (183, 90)
    top, ht = 84, 44  # top edge and height shared by the three plot areas
    a = fs.axmm(
        fig_ := plt.figure(figsize=(size[0] * fs.MM, size[1] * fs.MM)), size, (12, top - ht, 36, ht)
    )
    fig = fig_
    b = fs.axmm(fig, size, (62, top - 26, 36, 26))
    bh = fs.axmm(fig, size, (62, top - ht, 36, 16), sharex=b)
    c = fs.axmm(fig, size, (135, top - ht, 30, ht))
    cn = fs.axmm(fig, size, (167, top - ht, 14, ht), sharey=c)
    panel_bars(a, d)
    panel_reliability(b, bh, d)
    panel_regions(c, cn, d)
    legends(fig, size, b)
    for letter, x in (("a", 1), ("b", 51), ("c", 103)):
        fs.fig_label(fig, size, letter, x, 1)
    return fig


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=fs.FIGDIR)
    args = ap.parse_args()
    fs.save(build(), args.out, "classifier_spatial_validation")


if __name__ == "__main__":
    main()
