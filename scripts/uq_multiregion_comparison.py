"""Cross-region UQ comparison figure (CA / Iran / Coachella Valley)."""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
import numpy as np

FIG_DIR = Path(__file__).resolve().parent.parent / "figures"

REGIONS = [
    {
        "key": "CA",
        "label": "California",
        "json": FIG_DIR / "uq_CA_continuous_summary.json",
        "calib_img": FIG_DIR / "uq_CA_continuous_calibration.png",
        "color": "#1f77b4",
    },
    {
        "key": "IR",
        "label": "Iran",
        "json": FIG_DIR / "uq_IR_continuous_summary.json",
        "calib_img": FIG_DIR / "uq_IR_continuous_calibration.png",
        "color": "#d62728",
    },
    {
        "key": "CV",
        "label": "Coachella Valley",
        "json": FIG_DIR / "uq_coachella_continuous_summary.json",
        "calib_img": FIG_DIR / "uq_coachella_continuous_calibration.png",
        "color": "#2ca02c",
    },
]


def load_data():
    data = []
    for r in REGIONS:
        with open(r["json"]) as f:
            j = json.load(f)
        j["_meta"] = r
        data.append(j)
    return data


def build_figure(data):
    fig = plt.figure(figsize=(16, 10))

    gs = fig.add_gridspec(2, 3, height_ratios=[3, 2],
                          hspace=0.32, wspace=0.28,
                          left=0.06, right=0.97, top=0.91, bottom=0.07)

    # --- Row 1: calibration scatter images ---
    for col, d in enumerate(data):
        ax = fig.add_subplot(gs[0, col])
        img = mpimg.imread(str(d["_meta"]["calib_img"]))
        ax.imshow(img)
        ax.set_axis_off()
        cov = d["coverage_5_95"]
        ax.set_title(
            f"{d['_meta']['label']}  —  coverage = {cov:.1%} / 90%",
            fontsize=11, fontweight="bold", pad=6,
        )

    # --- Row 2 left: coverage bar chart ---
    ax_cov = fig.add_subplot(gs[1, 0])
    labels = [d["_meta"]["label"] for d in data]
    covs = [d["coverage_5_95"] * 100 for d in data]
    colors = [d["_meta"]["color"] for d in data]
    y_pos = np.arange(len(labels))

    ax_cov.barh(y_pos, covs, color=colors, edgecolor="0.3", height=0.55)
    ax_cov.axvline(90, color="k", ls="--", lw=1.2, label="nominal 90%")
    ax_cov.set_yticks(y_pos)
    ax_cov.set_yticklabels(labels, fontsize=10)
    ax_cov.set_xlabel("Empirical coverage [%]", fontsize=10)
    ax_cov.set_xlim(0, 105)
    ax_cov.legend(fontsize=9, loc="lower right")
    ax_cov.set_title("Prediction-interval coverage", fontsize=11, fontweight="bold")
    for i, v in enumerate(covs):
        ax_cov.text(v + 1.0, i, f"{v:.1f}%", va="center", fontsize=9)

    # --- Row 2 right (spans 2 cols): top-3 aquifer hotspot bars ---
    ax_hot = fig.add_subplot(gs[1, 1:])

    bars = []
    for d in data:
        region = d["_meta"]
        for aq in d["hotspots"][:3]:
            bars.append({
                "name": f"{aq['aquifer']}  [{region['key']}]",
                "q50": aq["q50_km3"],
                "q05": aq["q05_km3"],
                "q95": aq["q95_km3"],
                "color": region["color"],
            })

    bars.sort(key=lambda b: b["q50"])
    names = [b["name"] for b in bars]
    medians = [b["q50"] for b in bars]
    lo_err = [b["q50"] - b["q05"] for b in bars]
    hi_err = [b["q95"] - b["q50"] for b in bars]
    bcolors = [b["color"] for b in bars]

    y_pos = np.arange(len(bars))
    ax_hot.barh(y_pos, medians, xerr=[lo_err, hi_err],
                color=bcolors, edgecolor="0.3", height=0.6,
                error_kw=dict(lw=1.2, capsize=3, capthick=1, color="0.3"))
    ax_hot.set_yticks(y_pos)
    ax_hot.set_yticklabels(names, fontsize=9)
    ax_hot.set_xlabel("Permanent aquifer storage-capacity loss [km³]", fontsize=10)
    ax_hot.set_title("Top-3 aquifer hotspots per region (median + 5–95% interval)",
                     fontsize=11, fontweight="bold")
    ax_hot.ticklabel_format(axis="x", style="sci", scilimits=(-3, -3))

    fig.suptitle(
        "Uncertainty quantification validated across three hydroclimates "
        "(California / Iran / Coachella Valley)",
        fontsize=13, fontweight="bold", y=0.97,
    )

    out = FIG_DIR / "uq_multiregion_comparison"
    fig.savefig(f"{out}.png", dpi=250)
    fig.savefig(f"{out}.pdf")
    plt.close(fig)
    print(f"Saved {out}.png and {out}.pdf")


if __name__ == "__main__":
    data = load_data()
    build_figure(data)
