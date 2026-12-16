"""Distribution of the per-cell irreversibility fraction and the concentration of
capacity loss, on the 1,608 cells with GRACE decline for the global-alpha baseline.
Inputs: model_output/diagnostics/irreversibility_fraction_statistics{.json,_arrays.npz}
Output: figures/irreversibility_fraction_distribution.pdf
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("pdf")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
DIAG = REPO / "model_output" / "diagnostics"
st = json.loads((DIAG / "irreversibility_fraction_statistics.json").read_text())["global_alpha9"]
arr = np.load(DIAG / "irreversibility_fraction_arrays.npz")
ir, loss = arr["ir"], arr["loss_sorted_declining"]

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
        "axes.linewidth": 0.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.09, 2.5), gridspec_kw=dict(wspace=0.32))

bins = np.logspace(-5, 1.5, 53)
ax1.hist(np.clip(ir, 1e-5, None), bins=bins, color="#9e9e9e", edgecolor="white", linewidth=0.3)
ax1.set_xscale("log")
med, agg = st["median"], st["aggregate"]
ymax = ax1.get_ylim()[1]
ax1.axvline(med, color="#1b4f8a", lw=1.0, ls="-")
ax1.axvline(agg, color="#a83232", lw=1.0, ls="--")
ax1.axvline(1.0, color="#555555", lw=0.6, ls=":")
ax1.text(med * 0.6, ymax * 0.93, f"median {100 * med:.1f}%", color="#1b4f8a", ha="right", va="top")
ax1.text(
    agg * 1.3, ymax * 0.93, f"aggregate {100 * agg:.1f}%", color="#a83232", ha="left", va="top"
)
ax1.text(1.25, ymax * 0.60, "IR$_{\\mathrm{frac}}$ = 1", color="#555555", ha="left", va="top")
ax1.set_xlabel(
    "Per-cell irreversibility fraction IR$_{\\mathrm{frac}}$ (1$^\\circ$ cells with GRACE decline)"
)
ax1.set_ylabel("Number of cells")
ax1.text(-0.16, 1.02, "a", transform=ax1.transAxes, fontsize=7, fontweight="bold")

n = loss.size
x = np.arange(1, n + 1) / n * 100
y = np.cumsum(loss) / loss.sum() * 100
ax2.plot(x, y, color="#1b4f8a", lw=1.2)
ax2.plot([0, 100], [0, 100], color="#9e9e9e", lw=0.6, ls=":")
for q, key in ((1, "declining_top1"), (5, "declining_top5"), (10, "declining_top10")):
    s = 100 * st[key]
    ax2.plot([q], [s], "o", ms=3, color="#a83232")
    ax2.annotate(
        f"top {q}% of cells: {s:.0f}%",
        (q, s),
        xytext=(q + 6, s - 7),
        fontsize=6,
        arrowprops=dict(arrowstyle="-", lw=0.4, color="#555555"),
    )
ax2.set_xlim(0, 100)
ax2.set_ylim(0, 102)
ax2.set_xlabel(f"Cells ranked by capacity loss (% of the {n:,} cells)")
ax2.set_ylabel("Cumulative share of their capacity loss (%)")
ax2.text(-0.16, 1.02, "b", transform=ax2.transAxes, fontsize=7, fontweight="bold")

out = REPO / "figures" / "irreversibility_fraction_distribution.pdf"
out.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(out, bbox_inches="tight")
print("wrote", out, "median", med, "aggregate", agg, "n", n)
