"""Supplementary Figure: 3-GHM structural-uncertainty bracket.

Main text Figure 5 (``Fig4_physics_vs_rf.pdf``) reports the 2-GHM
(WaterGAP2-2e + CWatM) ensemble because the two GHMs calibrate to
alpha within a factor 1.3 and both fall inside the "alpha absorbs the
0.5 deg pumping-cone smoothing + 45 m aquitard cap" defensibility
narrative.  A third ISIMIP3b GHM, H08, is available and its Terzaghi
trajectory matches the Hasan-2023 present-day anchor under alpha =
108, about 12x larger than WaterGAP's alpha = 9.0.  The larger alpha
is the direct numerical signature of H08's systematically smaller
groundwater-reservoir design, documented in the ISIMIP terrestrial-
water-storage intercomparison (Pokhrel et al. 2021, Scanlon et al.
2018): H08's global 1901-2014 groundwater-storage change is -738 km^3,
about an order of magnitude smaller than WaterGAP2-2e's -6187 km^3
and CWatM's -8011 km^3 on the same forcing.

We present the full 3-GHM ensemble here to show that the end-of-
century structural-uncertainty bracket across the three ISIMIP3b GHMs
with an explicit groundwater reservoir is wider than the main-text
figure suggests; the main-text 2-GHM conclusion — that historical
committed compaction dominates the 21st-century signal under the
WaterGAP2-2e forcing but is significantly scenario-sensitive under
CWatM — is robust to adding H08 as a third model, though H08's own
21st-century rate sits much closer to zero than either of the main-
text GHMs.

Outputs
-------
- figures/nat_commun/FigS_3ghm_bracket.{pdf,png,svg}
"""
from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

REPO = Path(__file__).resolve().parent.parent
GHM_PATHS = {
    "WaterGAP2-2e": {
        "hindcast_csv": REPO / "model_output" / "physics" / "hindcast" / "hindcast_annual_loss_km3.csv",
        "ssp_csv":      REPO / "model_output" / "physics" / "ssp" / "ssp_annual_loss_km3.csv",
        "ssp_json":     REPO / "model_output" / "physics" / "ssp" / "ssp_ensemble_summary.json",
    },
    "CWatM": {
        "hindcast_csv": REPO / "model_output" / "physics" / "hindcast_cwatm" / "hindcast_annual_loss_km3.csv",
        "ssp_csv":      REPO / "model_output" / "physics" / "ssp_cwatm" / "ssp_annual_loss_km3.csv",
        "ssp_json":     REPO / "model_output" / "physics" / "ssp_cwatm" / "ssp_ensemble_summary.json",
    },
    "H08": {
        "hindcast_csv": REPO / "model_output" / "physics" / "hindcast_h08" / "hindcast_annual_loss_km3.csv",
        "ssp_csv":      REPO / "model_output" / "physics" / "ssp_h08" / "ssp_annual_loss_km3.csv",
        "ssp_json":     REPO / "model_output" / "physics" / "ssp_h08" / "ssp_ensemble_summary.json",
    },
}
FIG_DIR = REPO / "figures" / "nat_commun"
FIG_DIR.mkdir(parents=True, exist_ok=True)

SSPS = ["ssp126", "ssp370", "ssp585"]
SSP_LABELS = {"ssp126": "SSP1-2.6", "ssp370": "SSP3-7.0", "ssp585": "SSP5-8.5"}
SSP_COLORS = {"ssp126": "#2166ac", "ssp370": "#b2ac24", "ssp585": "#b2182b"}
GHM_LINESTYLES = {
    "WaterGAP2-2e": "solid",
    "CWatM": "dashed",
    "H08": (0, (2, 1.5)),
}
GHMS_ORDERED = ("WaterGAP2-2e", "CWatM", "H08")


def _running_mean(x: np.ndarray, window: int) -> np.ndarray:
    if window <= 1:
        return x
    x = x.astype(np.float64)
    pad = window // 2
    xpad = np.concatenate([np.full(pad, x[0]), x, np.full(pad, x[-1])])
    kernel = np.ones(window) / window
    return np.convolve(xpad, kernel, mode="valid")[: x.size]


def _load_hindcast(ghm: str):
    path = GHM_PATHS[ghm]["hindcast_csv"]
    rows = list(csv.DictReader(open(path)))
    per_gcm: dict[str, dict[int, float]] = defaultdict(dict)
    for r in rows:
        per_gcm[r["gcm"]][int(r["year"])] = float(r["calibrated_loss_km3_yr"])
    gcms = sorted(per_gcm)
    years = sorted(next(iter(per_gcm.values())).keys())
    arr = np.array([[per_gcm[g][y] for y in years] for g in gcms])
    return np.array(years), arr


def _load_ssp(ghm: str):
    path = GHM_PATHS[ghm]["ssp_csv"]
    rows = list(csv.DictReader(open(path)))
    per_ssp_gcm: dict[str, dict[str, dict[int, float]]] = defaultdict(lambda: defaultdict(dict))
    for r in rows:
        per_ssp_gcm[r["ssp"]][r["gcm"]][int(r["year"])] = float(r["calibrated_loss_km3_yr"])
    any_ssp = next(iter(per_ssp_gcm))
    years = sorted(next(iter(per_ssp_gcm[any_ssp].values())).keys())
    out = {}
    for ssp in SSPS:
        if ssp not in per_ssp_gcm:
            continue
        gcms = sorted(per_ssp_gcm[ssp])
        out[ssp] = np.array(
            [[per_ssp_gcm[ssp][g][y] for y in years] for g in gcms]
        )
    return np.array(years), out


def panel_trajectory(ax):
    for ghm in GHMS_ORDERED:
        ls = GHM_LINESTYLES[ghm]
        hist_years, hist_arr = _load_hindcast(ghm)
        ssp_years, ssp_arrs = _load_ssp(ghm)
        hist_mean = np.nanmean(hist_arr, axis=0)
        ax.plot(hist_years, _running_mean(hist_mean, 11),
                color="0.25", lw=1.4, ls=ls,
                label=f"Hindcast ({ghm})")
        for ssp, arr in ssp_arrs.items():
            ax.plot(ssp_years, _running_mean(np.nanmean(arr, axis=0), 11),
                    color=SSP_COLORS[ssp], lw=1.5, ls=ls)
    ax.set_xlabel("Year", fontsize=10)
    ax.set_ylabel("Global inelastic storage loss (km$^3$ yr$^{-1}$)", fontsize=10)
    ax.set_xlim(1901, 2100)
    ax.set_ylim(0, 75)
    ax.grid(alpha=0.3, lw=0.5)

    legend_handles = [
        Line2D([], [], color="0.2", lw=1.5, ls="solid",  label="WaterGAP2-2e"),
        Line2D([], [], color=SSP_COLORS["ssp126"], lw=1.8, label="SSP1-2.6"),
        Line2D([], [], color="0.2", lw=1.5, ls="dashed", label="CWatM"),
        Line2D([], [], color=SSP_COLORS["ssp370"], lw=1.8, label="SSP3-7.0"),
        Line2D([], [], color="0.2", lw=1.5, ls=GHM_LINESTYLES["H08"],
               label="H08"),
        Line2D([], [], color=SSP_COLORS["ssp585"], lw=1.8, label="SSP5-8.5"),
    ]
    ax.legend(
        handles=legend_handles, loc="upper left", fontsize=9,
        frameon=True, facecolor="white", edgecolor="0.7", framealpha=0.95,
        ncol=2, columnspacing=1.4, handlelength=2.2,
    )


def panel_alpha_and_ratios(ax):
    """Side panel: alpha per GHM, cumulative 1901-2014 per GHM, SSP ratio per GHM."""
    summary_rows = []
    for ghm in GHMS_ORDERED:
        hindcast_json = REPO / "model_output" / "physics" / {
            "WaterGAP2-2e": "hindcast",
            "CWatM": "hindcast_cwatm",
            "H08": "hindcast_h08",
        }[ghm] / "hindcast_ensemble_summary.json"
        hc = json.loads(hindcast_json.read_text())
        ssp = json.loads(GHM_PATHS[ghm]["ssp_json"].read_text())
        ps = ssp["per_ssp"]
        r585 = ps.get("ssp585", {}).get("mean_rate_2081_2100_km3_yr", np.nan)
        r126 = ps.get("ssp126", {}).get("mean_rate_2081_2100_km3_yr", np.nan)
        ratio = r585 / r126 if (np.isfinite(r126) and r126 != 0) else np.nan
        summary_rows.append(dict(
            ghm=ghm,
            alpha=float(hc["calibration_alpha"]),
            cum_hind=float(hc["calibrated_cumulative_ensemble_mean_km3"]),
            ratio=ratio,
            r585=r585,
            r126=r126,
        ))

    ax.axis("off")
    # Two-line headers so long labels don't collide; columns evenly-spaced.
    header = (
        "GHM",
        r"$\alpha$",
        "Cum.\n1901–2014\n(km$^3$)",
        "SSP1-2.6\nrate\n(km$^3$ yr$^{-1}$)",
        "SSP5-8.5\nrate\n(km$^3$ yr$^{-1}$)",
        "SSP585 /\nSSP126",
    )
    col_x = [0.00, 0.32, 0.50, 0.69, 0.87, 1.04]
    header_y = 0.95
    ax.text(col_x[0], header_y, header[0], fontweight="bold", fontsize=9,
            transform=ax.transAxes, ha="left", va="top")
    for i, h in enumerate(header[1:], start=1):
        ax.text(col_x[i], header_y, h, fontweight="bold", fontsize=8.5,
                transform=ax.transAxes, ha="right", va="top",
                linespacing=1.15)
    ax.plot([0.0, 1.0], [0.70, 0.70], color="0.6", lw=0.8,
            transform=ax.transAxes)
    for k, r in enumerate(summary_rows):
        y = 0.60 - k * 0.13
        ax.text(col_x[0], y, r["ghm"], fontsize=9.5, fontweight="bold",
                transform=ax.transAxes, ha="left", color="0.1")
        ax.text(col_x[1], y, f"{r['alpha']:.1f}", fontsize=9.5,
                transform=ax.transAxes, ha="right")
        ax.text(col_x[2], y, f"{r['cum_hind']:.0f}", fontsize=9.5,
                transform=ax.transAxes, ha="right")
        ax.text(col_x[3], y, f"{r['r126']:.2f}", fontsize=9.5,
                transform=ax.transAxes, ha="right")
        ax.text(col_x[4], y, f"{r['r585']:.2f}", fontsize=9.5,
                transform=ax.transAxes, ha="right")
        ax.text(col_x[5], y, f"{r['ratio']:.2f}", fontsize=9.5,
                transform=ax.transAxes, ha="right", fontweight="bold")

    ax.text(0.5, 0.10,
            "H08's $\\alpha$ is an order of magnitude larger than the two other\n"
            "GHMs because its groundwater compartment carries ~10$\\times$ less\n"
            "1901–2014 storage change (Pokhrel et al. 2021). The 3-GHM\n"
            "SSP585/SSP126 ratio spans 1.0 (committed-dominated) to 7.1\n"
            "(scenario-sensitive).",
            transform=ax.transAxes, ha="center", va="top",
            fontsize=8, color="0.2", style="italic", linespacing=1.4)


def main() -> None:
    fig = plt.figure(figsize=(13.0, 6.0), constrained_layout=True)
    gs = fig.add_gridspec(1, 2, width_ratios=[1.6, 1.0], wspace=0.08)
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    panel_trajectory(ax_a)
    panel_alpha_and_ratios(ax_b)
    for ext in ("pdf", "png", "svg"):
        out = FIG_DIR / f"FigS_3ghm_bracket.{ext}"
        fig.savefig(out, dpi=220 if ext == "png" else None,
                    bbox_inches="tight")
        print(f"wrote {out}")
    plt.close(fig)


if __name__ == "__main__":
    main()
