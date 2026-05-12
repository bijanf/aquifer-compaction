"""ED figure: per-basin regional-alpha at the 5 calibration anchors.

Replaces the GP-interpolated alpha-field map with a direct view of
the calibration evidence: alpha_reg with a 95% CI bracket per anchor
basin.  No spatial interpolation is shown - the figure displays only
what the per-basin volumetric anchors support.

Output: figures/nat_commun/FigED_alpha_anchors.{pdf,png}
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
ANCHORS_CSV = REPO / "data" / "basin_alpha_anchors.csv"
OUT_DIR = REPO / "figures" / "nat_commun"
OUT_DIR.mkdir(parents=True, exist_ok=True)

ALPHA_GLOBAL = 9.0
SIGMA_TO_95 = 1.96

CANONICAL = [
    "Central Valley",
    "Iran Central Plateau",
    "North China Plain",
    "Indo-Gangetic Plain",
    "Nile Delta (Nubian)",
]

try:
    from scripts.figure_style import apply_nature_rcparams
    apply_nature_rcparams()
except Exception:
    pass


def main() -> None:
    df = pd.read_csv(ANCHORS_CSV)
    df = df[df["basin"].isin(CANONICAL)].copy()
    df = df.set_index("basin").loc[CANONICAL].reset_index()

    k = df["konikow_factor_applied"].values
    V = df["V_anchor_km3_yr"].values
    sigV = df["V_anchor_uncertainty_km3_yr"].values
    Vmod = df["V_modelled_WGHM_km3_yr"].values

    # Use the recomputed central alpha so the CI is symmetric in V-space.
    # The CSV's alpha_reg column is rounded to 2 sig figs and would otherwise
    # produce asymmetric error bars centred on the rounded value (e.g. Iran
    # plotted at 1.5 with CI centred on 1.43).
    alpha = ALPHA_GLOBAL * k * V / Vmod
    alpha_lo = ALPHA_GLOBAL * k * np.clip(V - SIGMA_TO_95 * sigV, 1e-6, None) / Vmod
    alpha_hi = ALPHA_GLOBAL * k * (V + SIGMA_TO_95 * sigV) / Vmod
    err_lo = alpha - alpha_lo
    err_hi = alpha_hi - alpha

    short = {
        "Central Valley": "Central Valley",
        "Iran Central Plateau": "Iran Central",
        "North China Plain": "North China Plain",
        "Indo-Gangetic Plain": "Indo-Gangetic Plain",
        "Nile Delta (Nubian)": "Nile Delta (Nubian)",
    }
    labels = [short[b] for b in df["basin"]]
    y = np.arange(len(df))[::-1]

    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    ax.errorbar(
        alpha, y,
        xerr=np.vstack([err_lo, err_hi]),
        fmt="o", color="#1b3b6f", ecolor="#5a7fa3",
        elinewidth=1.0, capsize=3.0, markersize=5,
        markerfacecolor="#1b3b6f",
    )
    ax.axvline(ALPHA_GLOBAL, color="#a86a3e", lw=0.9, ls="--", alpha=0.8,
               label=r"global $\alpha=9.0$")
    ax.set_xscale("log")
    ax.set_xlim(0.3, 80)
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=9)
    ax.set_xlabel(r"$\alpha_{\mathrm{reg}}$ (log scale, 95% CI from anchor uncertainty)",
                  fontsize=9)
    ax.tick_params(axis="x", labelsize=8)
    ax.legend(loc="upper right", frameon=False, fontsize=8,
              bbox_to_anchor=(0.98, 1.05))
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.subplots_adjust(left=0.32, right=0.97, top=0.95, bottom=0.16)

    for ext in ("pdf", "png"):
        out = OUT_DIR / f"FigED_alpha_anchors.{ext}"
        fig.savefig(out, dpi=260 if ext == "png" else None,
                    bbox_inches="tight")
        print(f"  wrote {out.relative_to(REPO)}")
    plt.close(fig)


if __name__ == "__main__":
    main()
