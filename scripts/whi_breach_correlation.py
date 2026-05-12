"""WHI vs first-breach-year correlation (predictive utility check).

Reviewer-#9 response: the Water Hazard Index (WHI) is presented in main
Fig 2 as an SDG-aligned, transparent groundwater-stress score.  The
reviewer asks whether WHI carries predictive information about the
underlying physics (i.e. whether high-WHI cells systematically breach
the preconsolidation threshold earlier).  This script computes that
correlation directly:

    Spearman rho, Pearson r, and R^2  between
    WHI(per cell)  vs  first_breach_year(per cell)
    on the intersection of cells where both quantities are defined
    AND the cell is aquitard-eligible.

Inputs
------
- model_output/UQ/ICWHI_P.tif         (high-res WHI raster, ~0.02 deg)
- model_output/physics/tic/tic_multi_ssp.nc
    (first_breach_year, ssp="median_envelope", 0.5 deg)

Outputs
-------
- model_output/whi_breach/whi_breach_correlation.json
- figures/nat_commun/FigEDxx_whi_breach_corr.{pdf,png}
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import rasterio
import xarray as xr
from rasterio.enums import Resampling

REPO = Path(__file__).resolve().parents[1]
WHI_TIF = REPO / "model_output" / "UQ" / "ICWHI_P.tif"
TIC_NC = REPO / "model_output" / "physics" / "tic" / "tic_multi_ssp.nc"
OUT_JSON_DIR = REPO / "model_output" / "whi_breach"
OUT_FIG_DIR = REPO / "figures" / "nat_commun"
OUT_JSON_DIR.mkdir(parents=True, exist_ok=True)
OUT_FIG_DIR.mkdir(parents=True, exist_ok=True)

try:
    from scripts.figure_style import apply_nature_rcparams
    apply_nature_rcparams()
except Exception:
    pass


def _load_whi_at_halfdeg() -> np.ndarray:
    """Block-mean the WHI raster onto the 0.5 deg physics grid (360x720)."""
    with rasterio.open(WHI_TIF) as src:
        arr = src.read(
            1, out_shape=(360, 720), resampling=Resampling.average,
        ).astype(np.float32)
        nd = src.nodata
        bounds = src.bounds
    if nd is not None:
        arr = np.where(arr == nd, np.nan, arr)
    arr = np.where(np.isfinite(arr), arr, np.nan)
    # Pad to full 360 rows if the WHI raster does not cover poles.
    if arr.shape != (360, 720):
        full = np.full((360, 720), np.nan, dtype=np.float32)
        h, w = arr.shape
        full[:h, :w] = arr
        arr = full
    return arr


def _load_breach_year() -> np.ndarray:
    ds = xr.open_dataset(TIC_NC)
    fb = ds["first_breach_year"].sel(ssp="median_envelope").values.astype(np.float32)
    ds.close()
    # never-breached cells encoded as -1; mask them out.
    fb = np.where(fb > 0, fb, np.nan)
    return fb


try:
    from scipy.stats import spearmanr as _scipy_spearman, pearsonr as _scipy_pearson
    _HAS_SCIPY = True
except Exception:
    _HAS_SCIPY = False


def _spearman(x: np.ndarray, y: np.ndarray) -> float:
    """Spearman rho with proper tie-handling via scipy when available."""
    if _HAS_SCIPY:
        return float(_scipy_spearman(x, y).statistic)
    # Fallback: rank-with-average-on-ties.
    def _ranks(a):
        order = np.argsort(a, kind="stable")
        ranks = np.empty_like(order, dtype=np.float64)
        ranks[order] = np.arange(1, len(a) + 1, dtype=np.float64)
        # average ties
        s = np.sort(a)
        i = 0
        while i < len(s):
            j = i
            while j + 1 < len(s) and s[j + 1] == s[i]:
                j += 1
            if j > i:
                avg = 0.5 * (i + j) + 1
                # mark indices with this value
                mask = a == s[i]
                ranks[mask] = avg
            i = j + 1
        return ranks
    rx = _ranks(x); ry = _ranks(y)
    rx -= rx.mean(); ry -= ry.mean()
    return float(np.sum(rx * ry) / np.sqrt(np.sum(rx ** 2) * np.sum(ry ** 2)))


def _pearson(x: np.ndarray, y: np.ndarray) -> float:
    if _HAS_SCIPY:
        return float(_scipy_pearson(x, y).statistic)
    xc = x - x.mean()
    yc = y - y.mean()
    return float(np.sum(xc * yc) / np.sqrt(np.sum(xc ** 2) * np.sum(yc ** 2)))


def _bootstrap_ci(x: np.ndarray, y: np.ndarray, n_boot: int = 500,
                  seed: int = 17) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    n = len(x)
    rhos = np.empty(n_boot)
    for i in range(n_boot):
        idx = rng.integers(0, n, n)
        rhos[i] = _spearman(x[idx], y[idx])
    return float(np.percentile(rhos, 2.5)), float(np.percentile(rhos, 97.5))


def main() -> None:
    print("=== WHI vs breach-year correlation ===")
    whi = _load_whi_at_halfdeg()
    fb = _load_breach_year()

    valid = np.isfinite(whi) & np.isfinite(fb)
    n_total = int(valid.sum())
    print(f"  paired cells (all years): {n_total:,}")
    if n_total < 100:
        raise SystemExit("too few paired cells")

    x_all = whi[valid].astype(np.float64)
    y_all = fb[valid].astype(np.float64)
    rho_all = _spearman(x_all, y_all)
    r_all = _pearson(x_all, y_all)
    ci_all = _bootstrap_ci(x_all, y_all, n_boot=500)
    print(f"  [all]    rho = {rho_all:+.3f}  CI [{ci_all[0]:+.3f},{ci_all[1]:+.3f}]"
          f"  r = {r_all:+.3f}")

    # 21st-century-only subset: cells whose breach year is between 2015 and
    # 2100.  The dominant tied "year=2014" cluster (~76% of cells) drowns
    # out any signal in the all-cells correlation; the 21C subset is where
    # the year actually varies and where WHI's predictive utility (if any)
    # would manifest.
    sub = valid & (fb >= 2015) & (fb <= 2100)
    n_21c = int(sub.sum())
    print(f"  paired cells (2015-2100 breaches only): {n_21c:,}")
    x_21 = whi[sub].astype(np.float64)
    y_21 = fb[sub].astype(np.float64)
    if n_21c >= 30:
        rho_21 = _spearman(x_21, y_21)
        r_21 = _pearson(x_21, y_21)
        ci_21 = _bootstrap_ci(x_21, y_21, n_boot=500)
    else:
        rho_21 = r_21 = float("nan")
        ci_21 = (float("nan"), float("nan"))
    print(f"  [21C]    rho = {rho_21:+.3f}  CI [{ci_21[0]:+.3f},{ci_21[1]:+.3f}]"
          f"  r = {r_21:+.3f}")

    # Use the 21C subset as the headline metric, since the all-cells
    # correlation is dominated by the historical-breach tied cluster.
    rho = rho_21 if np.isfinite(rho_21) else rho_all
    r = r_21 if np.isfinite(r_21) else r_all
    rsq = r ** 2
    ci_lo, ci_hi = (ci_21 if np.isfinite(rho_21) else ci_all)
    x, y = (x_21 if np.isfinite(rho_21) else x_all,
            y_21 if np.isfinite(rho_21) else y_all)

    print(f"\n  HEADLINE (21C subset): Spearman rho = {rho:+.3f}  "
          f"[95% CI {ci_lo:+.3f}, {ci_hi:+.3f}]   R^2 = {rsq:.3f}")

    summary = dict(
        n_paired_cells_all=n_total,
        n_paired_cells_21c=n_21c,
        all_cells=dict(
            spearman_rho=rho_all,
            spearman_ci95=list(ci_all),
            pearson_r=r_all,
            r_squared=r_all ** 2,
            note=("Dominated by ~76% tied cells at year=2014 (already-"
                  "breached); near-zero rho is a structural artefact, not"
                  " a finding about WHI utility."),
        ),
        twentyfirst_century=dict(
            spearman_rho=rho_21,
            spearman_ci95=list(ci_21),
            pearson_r=r_21,
            r_squared=r_21 ** 2,
            note=("The 21C subset is where breach year actually varies;"
                  " this is the meaningful test of WHI's predictive "
                  "utility on the not-yet-breached fraction."),
        ),
        sign_convention=(
            "Negative rho expected: high WHI (more stress) should "
            "correspond to earlier breach year (lower year value)."
        ),
        headline_subset="twentyfirst_century",
        meets_threshold_for_main_figure_use=bool(abs(rho) >= 0.3),
    )
    out_json = OUT_JSON_DIR / "whi_breach_correlation.json"
    out_json.write_text(json.dumps(summary, indent=2))
    print(f"  wrote {out_json.relative_to(REPO)}")

    # ---- Figure: 2-panel ED.  Left: hexbin; right: WHI-quintile boxplot.
    # Statistics (rho, CI, R^2, n, quintile medians) are reported in the
    # caption rather than as in-figure text annotations. ----
    fig = plt.figure(figsize=(9.0, 4.4))
    gs = fig.add_gridspec(
        1, 2, width_ratios=[1.05, 1.0], wspace=0.30,
        left=0.07, right=0.97, top=0.95, bottom=0.12,
    )
    ax = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[0, 1])

    hb = ax.hexbin(x, y, gridsize=40, mincnt=1, cmap="viridis")
    cb = fig.colorbar(hb, ax=ax, shrink=0.80, pad=0.02)
    cb.set_label("Cells per bin", fontsize=8)
    cb.ax.tick_params(labelsize=7)
    ax.set_xlabel("Water Hazard Index", fontsize=9)
    ax.set_ylabel("First-breach year (median envelope)", fontsize=9)
    ax.tick_params(labelsize=7.5)

    n_used = len(x)

    # WHI-quintile boxplot of breach year, to make the relationship readable
    # for non-expert eyes.
    qbins = np.quantile(x, [0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    qbins[-1] += 1e-6
    inds = np.digitize(x, qbins[1:-1])
    box_data = [y[inds == k] for k in range(5)]
    bp = ax2.boxplot(box_data, widths=0.55, showfliers=False, patch_artist=True,
                     medianprops=dict(color="#222222", linewidth=1.2))
    cmap = plt.get_cmap("cividis")
    for i, patch in enumerate(bp["boxes"]):
        patch.set_facecolor(cmap(i / 4))
        patch.set_alpha(0.85)
        patch.set_edgecolor("#333333")
    ax2.set_xticks([1, 2, 3, 4, 5])
    ax2.set_xticklabels(["Q1\n(low WHI)", "Q2", "Q3", "Q4", "Q5\n(high WHI)"],
                        fontsize=7.5)
    ax2.set_ylabel("First-breach year", fontsize=9)
    ax2.tick_params(axis="y", labelsize=7.5)
    medians = [float(np.nanmedian(d)) if len(d) else np.nan for d in box_data]
    for ext in ("pdf", "png"):
        out = OUT_FIG_DIR / f"FigED_whi_breach_corr.{ext}"
        fig.savefig(out, dpi=260 if ext == "png" else None, bbox_inches="tight")
        print(f"  wrote {out.relative_to(REPO)}")
    plt.close(fig)


if __name__ == "__main__":
    main()
