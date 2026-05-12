"""
Global-total bar chart: ensemble mean with inter-model 5-95% range per SSP.
"""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO = Path(__file__).resolve().parent.parent
FIG_DIR = REPO / "figures"
FIG_DIR.mkdir(exist_ok=True)

SUMMARY = REPO / "scripts" / "cmip6_ssp_projection_summary.json"

SSP_ORDER = ["ssp119", "ssp126", "ssp245", "ssp370", "ssp585"]
SSP_LABELS = ["SSP1-1.9", "SSP1-2.6", "SSP2-4.5", "SSP3-7.0", "SSP5-8.5"]
SSP_COLORS = ["#1a9850", "#91cf60", "#fee08b", "#fc8d59", "#d73027"]


def main():
    with open(SUMMARY) as f:
        data = json.load(f)

    means = [data[s]["ensemble_mean_km3_yr"] for s in SSP_ORDER]
    q05 = [data[s]["ensemble_q05_km3_yr"] for s in SSP_ORDER]
    q95 = [data[s]["ensemble_q95_km3_yr"] for s in SSP_ORDER]
    n_models = [data[s]["n_models"] for s in SSP_ORDER]

    lo_err = [m - q for m, q in zip(means, q05)]
    hi_err = [q - m for m, q in zip(means, q95)]

    fig, ax = plt.subplots(figsize=(8, 5))
    x = np.arange(len(SSP_ORDER))
    bars = ax.bar(x, means, color=SSP_COLORS, edgecolor="black", linewidth=0.5, width=0.6)
    ax.errorbar(x, means, yerr=[lo_err, hi_err], fmt="none", ecolor="black",
                capsize=5, capthick=1.5, linewidth=1.5)

    for i, (m, n) in enumerate(zip(means, n_models)):
        ax.text(i, m + hi_err[i] + 0.01, f"n={n}", ha="center", va="bottom", fontsize=9)

    ax.set_xticks(x)
    ax.set_xticklabels(SSP_LABELS, fontsize=11)
    ax.set_ylabel("Permanent storage-capacity loss (km\u00b3 yr\u207b\u00b9)", fontsize=11)
    ax.set_title("CMIP6 Multi-Model Projections: 2041\u20132060\n"
                 "Global Permanent Aquifer Storage-Capacity Loss",
                 fontsize=13, fontweight="bold")

    ymin = min(q05) - 0.1
    ymax = max(q95) + 0.15
    ax.set_ylim(ymin, ymax)
    ax.axhline(y=0, color="grey", linewidth=0.5)

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.tight_layout()
    for ext in ["png", "pdf"]:
        fig.savefig(FIG_DIR / f"cmip6_ssp_bars.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("Saved cmip6_ssp_bars.png/pdf")


if __name__ == "__main__":
    main()
