"""ED figure: top-N groundwater-breach-attributable virtual-water flows.

Two-panel layout.

Panel a: bilateral-flow ribbon plot. Left column lists the major
exporters (sized by total outgoing flow); right column lists the major
importers (sized by total incoming flow); ribbons connect each
exporter-importer pair with thickness proportional to the attributable
flow (km3 cumulative 1901-2014, water-equivalent).

Panel b: horizontal grouped bar chart of the top-15 attributable flows.

Output: figures/nat_commun/FigED_virtual_water.{pdf,png}
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.path import Path as MplPath
from matplotlib.patches import PathPatch
import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
FLOWS_CSV = REPO / "model_output" / "virtual_water" / "breach_attributable_flows.csv"
OUT_DIR = REPO / "figures" / "nat_commun"
OUT_DIR.mkdir(parents=True, exist_ok=True)

try:
    from scripts.figure_style import apply_nature_rcparams
    apply_nature_rcparams()
except Exception:
    pass


def _ribbon(ax, x0, y0a, y0b, x1, y1a, y1b, color, alpha):
    """Bezier-ribbon from x0 column to x1 column, between (y0a,y0b) and (y1a,y1b)."""
    cx = 0.5 * (x0 + x1)
    verts = [
        (x0, y0a),
        (cx, y0a), (cx, y1a), (x1, y1a),
        (x1, y1b),
        (cx, y1b), (cx, y0b), (x0, y0b),
        (x0, y0a),
    ]
    codes = [MplPath.MOVETO,
             MplPath.CURVE4, MplPath.CURVE4, MplPath.CURVE4,
             MplPath.LINETO,
             MplPath.CURVE4, MplPath.CURVE4, MplPath.CURVE4,
             MplPath.CLOSEPOLY]
    p = MplPath(verts, codes)
    ax.add_patch(PathPatch(p, facecolor=color, alpha=alpha,
                           edgecolor="none", linewidth=0))


def main() -> None:
    flows = pd.read_csv(FLOWS_CSV).sort_values("flow_km3", ascending=False)

    # Top-10 exporters and importers by total flow.
    exp_tot = (flows.groupby("exporter")["flow_km3"].sum()
               .sort_values(ascending=False))
    imp_tot = (flows.groupby("importer")["flow_km3"].sum()
               .sort_values(ascending=False))
    top_exporters = exp_tot.head(8).index.tolist()
    top_importers = imp_tot.head(8).index.tolist()
    sub = flows[flows["exporter"].isin(top_exporters)
                & flows["importer"].isin(top_importers)].copy()

    # Recompute totals on the subset for layout sizing.
    exp_tot_sub = sub.groupby("exporter")["flow_km3"].sum().reindex(top_exporters)
    imp_tot_sub = sub.groupby("importer")["flow_km3"].sum().reindex(top_importers)
    exp_tot_sub = exp_tot_sub[exp_tot_sub.notna()].sort_values(ascending=False)
    imp_tot_sub = imp_tot_sub[imp_tot_sub.notna()].sort_values(ascending=False)

    fig = plt.figure(figsize=(8.8, 9.2))
    gs = fig.add_gridspec(
        2, 1, height_ratios=[1.05, 1.0], hspace=0.30,
        left=0.08, right=0.96, top=0.97, bottom=0.06,
    )

    # Panel a: ribbon plot.
    ax = fig.add_subplot(gs[0, 0])
    GAP = 0.06
    total_flow = float(sub["flow_km3"].sum())
    n_exp = len(exp_tot_sub)
    n_imp = len(imp_tot_sub)

    def _layout(totals: pd.Series, total_flow: float,
                gap: float, n: int) -> tuple[dict, dict]:
        """Stack `n` blocks vertically inside [0, 1], leaving fractional
        gap `gap` distributed across `n-1` inter-block slots.  Blocks are
        sized proportional to their flow share."""
        usable = 1.0 - gap
        gap_each = gap / max(n - 1, 1)
        y_top, y_bot = {}, {}
        cur = 1.0
        for c in totals.index:
            h = (totals[c] / total_flow) * usable
            y_top[c] = cur
            y_bot[c] = cur - h
            cur -= h + gap_each
        return y_top, y_bot

    exp_y_top, exp_y_bot = _layout(exp_tot_sub, total_flow, GAP, n_exp)
    imp_y_top, imp_y_bot = _layout(imp_tot_sub, total_flow, GAP, n_imp)

    EXP_X0, EXP_X1 = 0.04, 0.10
    IMP_X0, IMP_X1 = 0.90, 0.96
    EXP_COLOR = "#a86a3e"
    IMP_COLOR = "#1b7c83"

    for c, y_top in exp_y_top.items():
        y_bot = exp_y_bot[c]
        ax.add_patch(plt.Rectangle((EXP_X0, y_bot), EXP_X1 - EXP_X0,
                                    y_top - y_bot, color=EXP_COLOR,
                                    edgecolor="none"))
        ax.text(EXP_X0 - 0.005, 0.5 * (y_top + y_bot), c,
                fontsize=8, ha="right", va="center")
    for c, y_top in imp_y_top.items():
        y_bot = imp_y_bot[c]
        ax.add_patch(plt.Rectangle((IMP_X0, y_bot), IMP_X1 - IMP_X0,
                                    y_top - y_bot, color=IMP_COLOR,
                                    edgecolor="none"))
        ax.text(IMP_X1 + 0.005, 0.5 * (y_top + y_bot), c,
                fontsize=8, ha="left", va="center")

    # Stack ribbons within each block in descending flow order.
    sub_sorted = sub.sort_values("flow_km3", ascending=False)
    e_used = {c: 0.0 for c in exp_y_top}
    i_used = {c: 0.0 for c in imp_y_top}
    for _, r in sub_sorted.iterrows():
        e, i, f = r["exporter"], r["importer"], r["flow_km3"]
        h = f / total_flow
        e_top = exp_y_top[e] - e_used[e]
        e_bot = e_top - h
        i_top = imp_y_top[i] - i_used[i]
        i_bot = i_top - h
        e_used[e] += h
        i_used[i] += h
        _ribbon(ax, EXP_X1, e_top, e_bot, IMP_X0, i_top, i_bot,
                color="#7d6a5f", alpha=0.50)

    ax.set_xlim(0, 1)
    ax.set_ylim(-0.02, 1.04)
    ax.set_aspect("auto")
    ax.axis("off")
    ax.text(-0.005, 1.005, "a", transform=ax.transAxes,
            va="bottom", ha="left", fontsize=11, fontweight="bold")

    # Panel b: top-15 bilateral flows.
    ax2 = fig.add_subplot(gs[1, 0])
    top15 = flows.head(15).iloc[::-1]
    labels = [f"{r.exporter} → {r.importer}"
              for r in top15.itertuples()]
    y = np.arange(len(top15))
    ax2.barh(y, top15["flow_km3"].values, color="#7d6a5f",
             edgecolor="none")
    ax2.set_yticks(y)
    ax2.set_yticklabels(labels, fontsize=8)
    ax2.set_xlabel(r"breach-attributable virtual water export "
                   r"(km$^3$ cumulative 1901--2014)", fontsize=9)
    ax2.tick_params(axis="x", labelsize=8)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.text(-0.18, 1.02, "b", transform=ax2.transAxes,
             va="bottom", ha="left", fontsize=11, fontweight="bold")

    for ext in ("pdf", "png"):
        out = OUT_DIR / f"FigED_virtual_water.{ext}"
        fig.savefig(out, dpi=260 if ext == "png" else None,
                    bbox_inches="tight")
        print(f"  wrote {out.relative_to(REPO)}")
    plt.close(fig)


if __name__ == "__main__":
    main()
