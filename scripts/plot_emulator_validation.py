"""ED figure for the XGBoost emulator validation.

Panel a: emulator-vs-physics scatter of cumulative inelastic compaction
at 2100, log-log, with the 1:1 line and the spatial-CV R-squared as
panel-text annotation (caption, not in-figure).

Panel b: residual map (emulator - physics) at 0.5 deg, Robinson
projection, diverging colour scale.

Output: figures/nat_commun/FigED_emulator_validation.{pdf,png}
"""
from __future__ import annotations

import json
from pathlib import Path

import cartopy.crs as ccrs
import cartopy.feature as cfeature
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
PRED_PARQUET = REPO / "model_output" / "emulator" / "emulator_predictions.parquet"
METRICS_JSON = REPO / "model_output" / "emulator" / "cv_metrics.json"
OUT_DIR = REPO / "figures" / "nat_commun"
OUT_DIR.mkdir(parents=True, exist_ok=True)

try:
    from scripts.figure_style import apply_nature_rcparams
    apply_nature_rcparams()
except Exception:
    pass


def main() -> None:
    df = pd.read_parquet(PRED_PARQUET)
    metrics = json.loads(METRICS_JSON.read_text())
    spatial_R2 = metrics["spatial_cv"]["mean_R2"]
    gcm_R2 = metrics["gcm_holdout"]["mean_R2"]

    fig = plt.figure(figsize=(8.6, 4.6))
    gs = fig.add_gridspec(
        1, 3, width_ratios=[1.0, 1.4, 0.04], wspace=0.25,
        left=0.07, right=0.95, top=0.94, bottom=0.10,
    )

    # Panel a: scatter
    ax_a = fig.add_subplot(gs[0, 0])
    obs = df["delta_inel_2100"].values
    pred = df["delta_inel_2100_pred"].values
    keep = (obs > 1e-4) & (pred > 1e-6)
    ax_a.scatter(obs[keep], pred[keep], s=1.2, color="#1b7c83",
                 alpha=0.18, edgecolors="none", rasterized=True)
    lim = (1e-3, max(np.nanmax(obs[keep]), np.nanmax(pred[keep])))
    ax_a.plot(lim, lim, color="#3a3a3a", lw=0.8)
    ax_a.set_xscale("log")
    ax_a.set_yscale("log")
    ax_a.set_xlim(lim)
    ax_a.set_ylim(lim)
    ax_a.set_xlabel(r"physics $\Delta b_{\mathrm{inel}}(2100)$ (m)",
                    fontsize=9)
    ax_a.set_ylabel(r"emulator $\Delta b_{\mathrm{inel}}(2100)$ (m)",
                    fontsize=9)
    ax_a.tick_params(labelsize=8)
    ax_a.text(-0.18, 1.02, "a", transform=ax_a.transAxes,
              va="bottom", ha="left", fontsize=11, fontweight="bold")

    # Panel b: residual map (mean residual per cell across all GCM x SSP runs).
    sub = df.copy()
    sub["resid"] = sub["delta_inel_2100_pred"] - sub["delta_inel_2100"]
    cell_resid = (sub.groupby(["lat", "lon"])["resid"].mean()
                  .reset_index())

    ax_b = fig.add_subplot(gs[0, 1], projection=ccrs.Robinson())
    ax_b.set_global()
    ax_b.add_feature(cfeature.OCEAN, facecolor="#cfe1f4", zorder=0)
    ax_b.add_feature(cfeature.LAND, facecolor="#f5f3ef", zorder=1)
    ax_b.add_feature(cfeature.COASTLINE, linewidth=0.3,
                     edgecolor="#3a3a3a", zorder=2)
    # 75th percentile of |residual| for vlim so most cells contrast clearly.
    abs_resid = np.abs(cell_resid["resid"].values)
    vlim = max(float(np.percentile(abs_resid, 75)), 0.02)
    norm = TwoSlopeNorm(vmin=-vlim, vcenter=0, vmax=vlim)
    sc = ax_b.scatter(
        cell_resid["lon"].values, cell_resid["lat"].values,
        c=cell_resid["resid"].values, cmap="RdBu_r", norm=norm,
        s=8, marker="s", linewidths=0,
        transform=ccrs.PlateCarree(), zorder=3,
    )
    pc = sc
    ax_b.text(-0.005, 1.02, "b", transform=ax_b.transAxes,
              va="bottom", ha="left", fontsize=11, fontweight="bold")
    cax = fig.add_subplot(gs[0, 2])
    cb = fig.colorbar(pc, cax=cax)
    cb.set_label(r"emulator $-$ physics (m)", fontsize=9, rotation=90,
                 labelpad=4)
    cb.ax.tick_params(labelsize=8, length=3, width=0.5,
                      direction="out", pad=2)
    cb.outline.set_linewidth(0.5)

    for ext in ("pdf", "png"):
        out = OUT_DIR / f"FigED_emulator_validation.{ext}"
        fig.savefig(out, dpi=260 if ext == "png" else None,
                    bbox_inches="tight")
        print(f"  wrote {out.relative_to(REPO)}")
    plt.close(fig)
    print(f"spatial-CV R2 = {spatial_R2:.3f}; GCM-holdout R2 = {gcm_R2:.3f}")


if __name__ == "__main__":
    main()
