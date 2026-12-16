"""Figure: sensitivity of the benefit of reduced drawdown to response time, conductivity and start year.

Reads pathway_volumes.json, response_time_sensitivity.json (+ _summary.json) and pathway_start_year.json.
Writes pathway_sensitivity.pdf and .png.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

import figure_style_supplement as fs

SCALES = ("s_1", "s_10", "s_100")
SCALE_STYLE = {"s_1": ("-", "o"), "s_10": ("--", "s"), "s_100": (":", "^")}
FACTORS = [
    ("s", "Aquitard\nconductivity", "#009E73", ""),
    ("tau_response_yr", "Response time\nof heads", "#56B4E9", "////"),
    ("hydrological_model", "Hydrological\nmodel", "#CC79A7", "\\\\\\\\"),
    ("climate_model", "Climate\nmodel", "#999999", "xxxx"),
    ("interactions_and_residual", "Interactions", fs.LIGHT, ""),
]


def pathway_series(r: dict, v: dict, m: str, s: str, kind: str):
    """Return tau, mean, low, high (per cent) for kind 'avoided' (2 per cent per year) or 'remaining' (halt)."""
    path, key = ("reduce_2pct", "avoided") if kind == "avoided" else ("halt", "remaining")
    taus, mean, lo, hi = [], [], [], []
    for name, blk in r[m][s]["pathways"].items():
        if name.startswith("tau_response_"):
            q = blk[path]
            taus.append(float(name.split("_")[-1]))
            mean.append(q[key + "_percent"])
            lo.append(q[key + "_percent_min"])
            hi.append(q[key + "_percent_max"])
    if s == "s_1":
        tab = v[m]["tables"]["fast_2pct" if kind == "avoided" else "halt"]["100"]
        taus.append(100.0)
        mean.append(tab["avoided_share_pct" if kind == "avoided" else "remaining_share_pct"])
        a, b = tab["per_gcm_avoided_min"], tab["per_gcm_avoided_max"]
        lo.append(a if kind == "avoided" else 100 - b)
        hi.append(b if kind == "avoided" else 100 - a)
    o = np.argsort(taus)
    return [np.array(x)[o] for x in (taus, mean, lo, hi)]


def panel_tau(ax, r: dict, v: dict, kind: str) -> None:
    k = 0
    for m in fs.MODEL_NAMES:
        for s in SCALES:
            t, mean, lo, hi = pathway_series(r, v, m, s, kind)
            ls, mk = SCALE_STYLE[s]
            dx = (
                k - 2.5
            ) * 2.7  # fixed sideways dodge in points: six series, no marker hides another
            k += 1
            ax.plot(
                t,
                mean,
                color=fs.MODEL_COLOUR[m],
                ls=ls,
                marker=mk,
                ms=3.0,
                lw=fs.MODEL_LW[m],
                transform=fs.shifted(ax, dx),
                clip_on=True,
            )
            if s == "s_1":
                ax.fill_between(t, lo, hi, color=fs.MODEL_COLOUR[m], alpha=0.25, lw=0)
    ax.set_xscale("log")
    ax.set_xlim(0.8, 125)
    ax.set_ylim(0, 100)
    ax.set_xticks([1, 5, 10, 20, 50, 100], ["1", "5", "10", "20", "50", "100"])
    ax.minorticks_off()
    ax.set_xlabel("Response time of heads (years)")
    ax.set_ylabel(
        "Share of 2025 to 2100\nloss avoided (%)"
        if kind == "avoided"
        else "Share of loss remaining after\nimmediate halt (%)"
    )


def panel_start(ax, sy: dict) -> None:
    ys = sy["settings"]["start_years"]
    k = 0
    for m in fs.MODEL_NAMES:
        for s in ("s_1", "s_100"):
            ls, mk = SCALE_STYLE[s]
            for rule, mfc in (("R0", None), ("R1", "white")):
                b = sy[m][s][rule]["pathways"]["reduce_2pct_tau20"]["by_start"]
                dx = (
                    k - 3.5
                ) * 3.0  # fixed sideways dodge in points: eight series, no marker hides another
                k += 1
                ax.plot(
                    ys,
                    [b[str(y)]["avoided_percent"] for y in ys],
                    color=fs.MODEL_COLOUR[m],
                    ls=ls,
                    marker=mk,
                    mfc=mfc or fs.MODEL_COLOUR[m],
                    ms=3.0,
                    mew=0.7,
                    lw=fs.MODEL_LW[m],
                    transform=fs.shifted(ax, dx),
                )
    ax.set_xlim(2022, 2058)
    ax.set_ylim(0, 100)
    ax.set_xticks(ys)
    ax.set_xlabel("Start year of the reduction")
    ax.set_ylabel("Share of 2025 to 2100\nloss avoided (%)")


def panel_variance(ax, summ: dict) -> None:
    rows = [("avoided_percent_2pct_per_yr", 2.8), ("remaining_percent_halt", 0.9)]
    for key, yc in rows:
        vf = summ[key]["variance_fraction_main_effects"]
        left = 0.0
        last_x, tier = -99.0, 0
        for k, _name, col, hatch in FACTORS:
            w = 100 * vf[k]
            ax.barh(yc, w, 0.5, left=left, color=col, edgecolor="black", linewidth=0.4, hatch=hatch)
            cx = left + w / 2
            if (
                cx - last_x < 5.0
            ):  # neighbouring small segments: second number one line lower, with a leader line
                tier = 1 - tier
            else:
                tier = 0
            ty = yc - 0.36 - 0.42 * tier
            tx = cx + 4.0 if tier else cx
            if tier:
                ax.plot(
                    [cx, tx], [yc - 0.25, ty + 0.12], color="black", lw=0.4, zorder=1, clip_on=False
                )
            ax.text(tx, ty, f"{w:.0f}", ha="center", va="top", fontsize=6)
            last_x = cx
            left += w
    ax.set_xlim(0, 100)
    ax.set_ylim(-0.4, 3.15)
    ax.set_yticks([0.9, 2.8], ["Remaining share\nafter immediate halt", "Avoided share"])
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel("Share of variance explained (%)")


def legends(fig, size) -> None:
    def put(h, l, x, title, **kw):
        fig.legend(
            h,
            l,
            title=title,
            loc="upper left",
            bbox_to_anchor=(x / size[0], 23 / size[1]),
            borderaxespad=0,
            alignment="left",
            **kw,
        )

    put(
        [fs.model_handle(m) for m in fs.MODEL_NAMES],
        [fs.model_label(m) for m in fs.MODEL_NAMES],
        1,
        "Panels a to c:\nhydrological model",
    )
    sl = [
        Line2D([], [], color="black", ls=SCALE_STYLE[s][0], marker=SCALE_STYLE[s][1], ms=3)
        for s in SCALES
    ] + [Patch(facecolor="#B0B0B0", alpha=0.6)]
    put(
        sl,
        [f"{fs.SCALE_LABEL[s]} m s$^{{-1}}$" for s in SCALES]
        + [
            "Range over five climate models\n(shaded in the colour of the model),\nconductivity 10$^{-9}$ m s$^{-1}$ (a, b)"
        ],
        38,
        "Panels a to c: aquitard conductivity",
    )
    put(
        [
            Line2D([], [], color="black", ls="none", marker="o", ms=3),
            Line2D([], [], color="black", ls="none", marker="o", mfc="white", mew=0.8, ms=3),
        ],
        ["Filled: median rule", "Open: own-minimum rule\n1901 to 1920"],
        91,
        "Panel c: rule",
    )
    fig.legend(
        [Patch(facecolor=c, edgecolor="black", linewidth=0.4, hatch=h) for _, _, c, h in FACTORS],
        [n.replace("\n", " ") for _, n, _, _ in FACTORS],
        title="Panel d: explanatory factor",
        loc="upper left",
        bbox_to_anchor=(130 / size[0], 23 / size[1]),
        borderaxespad=0,
        alignment="left",
        ncol=1,
    )


def build() -> plt.Figure:
    fs.setup()
    r = fs.load("response_time_sensitivity.json")
    v = fs.load("pathway_volumes.json")
    summ = fs.load("response_time_sensitivity_summary.json")
    sy = fs.load("pathway_start_year.json")
    size = (183, 127)
    fig = plt.figure(figsize=(size[0] * fs.MM, size[1] * fs.MM))
    a = fs.axmm(fig, size, (17, 87, 75, 34))
    b = fs.axmm(fig, size, (112, 87, 70, 34))
    c = fs.axmm(fig, size, (17, 35, 75, 36))
    d = fs.axmm(fig, size, (107, 35, 72, 36))
    panel_tau(a, r, v, "avoided")
    panel_tau(b, r, v, "remaining")
    panel_start(c, sy)
    panel_variance(d, summ)
    legends(fig, size)
    for letter, x, top in (("a", 1, 1), ("b", 96, 1), ("c", 1, 49), ("d", 96, 49)):
        fs.fig_label(fig, size, letter, x, top)
    return fig


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=fs.FIGDIR)
    args = ap.parse_args()
    fs.save(build(), args.out, "pathway_sensitivity")


if __name__ == "__main__":
    main()
