"""Figure: share of eligible cells past the compaction threshold by 2014 and the calibrated loss rate.

Reads preconsolidation_reference_sensitivity.json (+ _annual.csv) and threshold_crossing.json.
Writes threshold_crossing_sensitivity.pdf and .png.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

import figure_style_supplement as fs

RULES = ("R0", "R1", "R2")
THR_KEY = {0.9: "0.9mm", 9.0: "9mm", 90.0: "90mm"}


# Horizontal dodge in points (series are drawn with a fixed sideways offset so that no marker hides another).
THR_POS = {0.45: 0, 0.9: 1, 2.0: 2, 4.5: 3, 9.0: 4, 90.0: 5}
DX3 = {("R0", 1): -5.0, ("R1", 1): 0.0, ("R2", 1): 5.0}  # conductivity panels
DX5 = {
    ("R0", 1): -6.4,
    ("R1", 1): -3.2,
    ("R1", 3): 0.0,
    ("R2", 1): 3.2,
    ("R2", 3): 6.4,
}  # threshold panels


def style(ax, m: str, r: str, dx: float = 0.0, **kw) -> dict:
    ls, mk = fs.RULE_STYLE[r]
    return dict(
        color=fs.MODEL_COLOUR[m],
        ls=ls,
        marker=mk,
        lw=fs.MODEL_LW[m],
        ms=2.6,
        transform=fs.shifted(ax, dx),
        **kw,
    )


def panel_conductivity(ax, p: dict, m: str) -> None:
    x = [1e-9, 1e-10, 1e-11]
    for r in RULES:
        y = [
            p[m][s][r]["crossing_by_2014"]["0.9mm"]["at_least_1"] for s in ("s_1", "s_10", "s_100")
        ]
        ax.plot(x, y, **style(ax, m, r, DX3[(r, 1)]))
    ax.set_xscale("log")
    ax.set_xlim(2e-9, 5e-12)
    ax.set_xticks(x, [fs.SCALE_LABEL[s] for s in ("s_1", "s_10", "s_100")])
    ax.minorticks_off()
    ax.set_ylim(0, 100)
    ax.set_ylabel("Eligible cells past\nthreshold by 2014 (%)")


def threshold_series(p: dict, t: dict, m: str, r: str, k: int):
    """Return thresholds in mm and shares in per cent for the criterion at least k of five (k = 1 or 3)."""
    pts = {
        thr: p[m]["s_1"][r]["crossing_by_2014"][key][f"at_least_{k}"]
        for thr, key in THR_KEY.items()
    }
    if r == "R0" and k == 1:
        for thr, v in t[m]["thresholds_mm_calibrated"].items():
            pts[float(thr)] = 100 * v["count_fraction"]
    xs = sorted(pts)
    return xs, [pts[v] for v in xs]


def panel_threshold(ax, p: dict, t: dict, m: str) -> None:
    for r in RULES:
        xs, ys = threshold_series(p, t, m, r, 1)
        xs = [THR_POS[v] for v in xs]
        ax.plot(xs, ys, **style(ax, m, r, DX5[(r, 1)]))
        if r != "R0":
            xs, ys = threshold_series(p, t, m, r, 3)
            xs = [THR_POS[v] for v in xs]
            ax.plot(xs, ys, **{**style(ax, m, r, DX5[(r, 3)]), "mfc": "white", "mew": 0.9})
    ax.set_xlim(-0.7, 5.7)
    ax.set_ylim(0, 100)  # categorical axis: six equally spaced thresholds
    ax.set_xticks(range(6), ["0.45", "0.9", "2", "4.5", "9", "90"])
    ax.minorticks_off()
    ax.set_ylabel("Eligible cells past\nthreshold by 2014 (%)")


def read_rates() -> dict:
    out = {}
    with open(fs.DATA / "preconsolidation_reference_sensitivity_annual.csv") as fh:
        for row in csv.DictReader(fh):
            if row["s"] == "1.0" and row["rule"] in ("R0", "R1") and row["period"] == "hindcast":
                out.setdefault((row["hydrological_model"], row["rule"]), []).append(
                    (int(row["year"]), float(row["calibrated_mean_km3_yr"]))
                )
    return out


def panel_rates(ax, m: str, rates: dict, top: float) -> None:
    ax.axvspan(2010, 2014, color=fs.LIGHT, alpha=0.9, lw=0)
    ax.axhline(17.0, color=fs.GREY, lw=0.7)
    for r in ("R0", "R1"):
        v = [t for t in rates[(m, r)] if t[0] >= 1960]
        ax.plot(
            [a for a, _ in v],
            [b for _, b in v],
            color=fs.MODEL_COLOUR[m],
            ls=fs.RULE_STYLE[r][0],
            lw=fs.MODEL_LW[m],
        )
    ax.set_xlim(1960, 2016)
    ax.set_ylim(0, top)
    ax.set_xticks([1960, 1980, 2000])
    ax.set_ylabel("Calibrated loss rate\n(km$^3$ per year)")


def legends(fig, size) -> None:
    def put(h, l, x, title):
        fig.legend(
            h,
            l,
            title=title,
            loc="upper left",
            bbox_to_anchor=(x / size[0], 24 / size[1]),
            borderaxespad=0,
            alignment="left",
        )

    put(
        [fs.model_handle(m) for m in fs.MODEL_NAMES],
        [fs.model_label(m) for m in fs.MODEL_NAMES],
        1,
        "Hydrological model",
    )
    rl = [
        Line2D([], [], color="black", ls=fs.RULE_STYLE[r][0], marker=fs.RULE_STYLE[r][1], ms=3.2)
        for r in RULES
    ]
    put(
        rl,
        [
            "Median rule",
            "Own-minimum rule 1901 to 1920",
            "Own-minimum rule 1901 to 1950\n(not in the loss-rate panels)",
        ],
        40,
        "Initial preconsolidation head",
    )
    cr = [
        Line2D([], [], color="black", marker="s", ms=3.2, ls="none"),
        Line2D([], [], color="black", marker="s", ms=3.2, mfc="white", mew=0.9, ls="none"),
    ]
    put(
        cr,
        [
            "Filled marker: at least one of\nfive climate models",
            "Open marker: at least three of five\nclimate models (own-minimum rules)",
        ],
        94,
        "Climate models that must cross",
    )
    put(
        [
            Line2D([], [], color="black", ls="-", lw=1.0),
            Line2D([], [], color="black", ls="--", lw=1.0),
            Patch(facecolor=fs.LIGHT),
            Line2D([], [], color=fs.GREY, lw=0.8),
        ],
        [
            "Solid: median rule",
            "Dashed: own-minimum rule\n1901 to 1920",
            "Anchor period 2010 to 2014",
            "Anchor value 17 km$^3$ per year",
        ],
        142,
        "Loss-rate panels",
    )


def build() -> plt.Figure:
    fs.setup()
    p = fs.load("preconsolidation_reference_sensitivity.json")
    t = fs.load("threshold_crossing.json")
    rates = read_rates()
    top = 5 * np.ceil(
        1.04
        * max(b for k, v in rates.items() if k[1] in ("R0", "R1") for a, b in v if a >= 1960)
        / 5
    )
    size = (183, 116)
    fig = plt.figure(figsize=(size[0] * fs.MM, size[1] * fs.MM))
    lefts, widths, ph = (24, 80, 144), (38, 48, 36), 32
    bottoms = {"watergap": 79, "cwatm": 37}
    for m, b0 in bottoms.items():
        axes = [fs.axmm(fig, size, (lefts[c], b0, widths[c], ph)) for c in range(3)]
        panel_conductivity(axes[0], p, m)
        panel_threshold(axes[1], p, t, m)
        panel_rates(axes[2], m, rates, top)
        fig.text(
            2 / size[0],
            (b0 + ph / 2) / size[1],
            fs.MODEL_NAMES[m],
            rotation=90,
            ha="left",
            va="center",
            fontsize=7,
            fontweight="normal",
        )
        for c, ax in enumerate(axes):
            fs.fig_label(
                fig,
                size,
                "abcdef"[c + (3 if m == "cwatm" else 0)],
                lefts[c] - 14,
                size[1] - b0 - ph - 3.5,
            )
            ax.set_xlabel(
                [
                    "Aquitard conductivity (m s$^{-1}$)",
                    "Calibrated compaction threshold (mm)",
                    "Year",
                ][c],
                labelpad=2,
            )
    legends(fig, size)
    return fig


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=fs.FIGDIR)
    args = ap.parse_args()
    fs.save(build(), args.out, "threshold_crossing_sensitivity")


if __name__ == "__main__":
    main()
