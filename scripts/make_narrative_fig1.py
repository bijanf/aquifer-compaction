"""Narrative Figure 1 — single-page synthesis of the paper's headline.

Designed for Nature Communications desk review: a four-panel composite
that carries the full claim in ~15 seconds of reading.

Panels (letters added in LaTeX via overpic per project convention):
    (a) Global random-forest voting-fraction probability that a 2 km
        land pixel subsides >=1 cm/yr.  Robinson projection, YlOrRd scale.
        Answers "where".
    (b) 1901-2100 committed storage-loss trajectory from the Terzaghi
        physics model (ensemble mean + 5-95% GCM spread) overlaid on
        the static random-forest classifier (flat ~2 km^3/yr).  The
        shaded gap between them is the committed-but-unavoidable
        component that 21st-century pumping policy cannot undo.
        Answers "what" and "when".
    (c) Irreversibility-breach deadline classification across the
        10,857 aquitard-eligible 0.5 deg cells: already breached
        (<=2014, red, 76.1%), imminent (2015-2035, orange, 0.1%),
        later (2036-2100, yellow, 1.6%), never breached by 2100
        (grey, 22.2%).  Answers "how much of the deadline has passed".
    (d) Groundwater-depletion contribution to sea-level rise, split
        into the reversible-dewatering majority (~0.35 mm/yr) and the
        irreversible-compaction tail this paper isolates (~0.05 mm/yr,
        ~12% locked in).  Answers "why should someone outside
        hydrogeology care".

Inputs
------
- model_output/UQ/RF_probability_greater_1cm.tif
- model_output/physics/hindcast/hindcast_annual_loss_km3.csv
- model_output/physics/ssp/ssp_annual_loss_km3.csv
- model_output/physics/tic/tic_multi_ssp.nc

Outputs
-------
- figures/nat_commun/Fig0_narrative.{png,pdf,svg}
"""
from __future__ import annotations

from pathlib import Path

import cartopy.crs as ccrs
import cartopy.feature as cfeature
import matplotlib
matplotlib.use("Agg")
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rasterio
import xarray as xr
from matplotlib.colors import Normalize
from matplotlib.gridspec import GridSpec

import sys  # noqa: E402
sys.path.insert(0, str(Path(__file__).resolve().parent))
from figure_style import apply_nature_rcparams  # noqa: E402

apply_nature_rcparams()

REPO = Path(__file__).resolve().parents[1]
UQ_DIR = REPO / "model_output" / "UQ"
PHYS_DIR = REPO / "model_output" / "physics"
OUT_DIR = REPO / "figures" / "nat_commun"
OUT_DIR.mkdir(parents=True, exist_ok=True)

RFP_TIF = UQ_DIR / "RF_probability_greater_1cm.tif"
# 2-GHM inputs: WaterGAP (primary) and CWatM (overlay).  Both CSVs carry
# per-(GCM, year) calibrated rates; the CWatM paths fall back gracefully to
# WaterGAP-only rendering if the CWatM pipeline hasn't been run yet.
HINDCAST_CSV = PHYS_DIR / "hindcast" / "hindcast_annual_loss_km3.csv"
HINDCAST_CSV_CWATM = PHYS_DIR / "hindcast_cwatm" / "hindcast_annual_loss_km3.csv"
HINDCAST_CSV_H08 = PHYS_DIR / "hindcast_h08" / "hindcast_annual_loss_km3.csv"
SSP_CSV = PHYS_DIR / "ssp" / "ssp_annual_loss_km3.csv"
SSP_CSV_CWATM = PHYS_DIR / "ssp_cwatm" / "ssp_annual_loss_km3.csv"
SSP_CSV_H08 = PHYS_DIR / "ssp_h08" / "ssp_annual_loss_km3.csv"
TIC_NC = PHYS_DIR / "tic" / "tic_multi_ssp.nc"

TOTAL_AQUITARD_ELIGIBLE = 10857  # matches manuscript text

mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "font.size": 8,
    "axes.titlesize": 9,
    "axes.labelsize": 8,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none",
})


def _maxpool(arr, block):
    h, w = arr.shape
    nh, nw = h // block, w // block
    a = arr[: nh * block, : nw * block].reshape(nh, block, nw, block)
    with np.errstate(invalid="ignore"):
        return np.nanmax(a, axis=(1, 3))


def _dilate(arr, iters=2):
    out = arr.copy()
    for _ in range(iters):
        stack = np.stack([
            np.roll(out, 1, axis=0), np.roll(out, -1, axis=0),
            np.roll(out, 1, axis=1), np.roll(out, -1, axis=1),
        ])
        with np.errstate(invalid="ignore"):
            nbr = np.nanmax(stack, axis=0)
        fill = np.isnan(out) & ~np.isnan(nbr)
        out = np.where(fill, nbr, out)
    return out


def panel_a_map(ax):
    with rasterio.open(RFP_TIF) as src:
        arr = src.read(1).astype(np.float32)
        nd = src.nodata
        b = src.bounds
    if nd is not None:
        arr = np.where(arr == nd, np.nan, arr)
    arr = np.where(arr > 0, arr, np.nan)
    # Aggressive feather: 10 dilation iterations expand the valid domain
    # outward by ~1 deg, then a Gaussian smooth softens the outer boundary.
    # This stops the prediction-mask edge from reading as a sharp vertical
    # seam over Africa where the eligibility-mask boundary coincides with
    # 0 deg longitude.  NaN-preserving smooth: fill NaN with 0 for the
    # convolution, restore the outer NaN region by re-masking against a
    # smoothed-valid-weight threshold.
    from scipy.ndimage import gaussian_filter
    pooled = _maxpool(arr, 5)
    dilated = _dilate(pooled, iters=10)
    valid_mask = np.isfinite(dilated)
    filled = np.where(valid_mask, dilated, 0.0)
    smooth_vals = gaussian_filter(filled, sigma=1.5)
    smooth_norm = gaussian_filter(valid_mask.astype(np.float32), sigma=1.5)
    with np.errstate(invalid="ignore", divide="ignore"):
        disp = np.where(smooth_norm > 1e-3, smooth_vals / smooth_norm, np.nan)
    disp = np.where(smooth_norm > 0.25, disp, np.nan)
    extent = (b.left, b.right, b.bottom, b.top)

    cmap = plt.get_cmap("YlOrRd").copy()
    cmap.set_bad(alpha=0)
    ax.add_feature(
        cfeature.OCEAN.with_scale("110m"), facecolor="#eaf2fb",
        edgecolor="none", zorder=0,
    )
    ax.add_feature(
        cfeature.LAND.with_scale("110m"), facecolor="#efeae3",
        edgecolor="none", zorder=0,
    )
    ax.add_feature(
        cfeature.BORDERS.with_scale("110m"), linewidth=0.2,
        edgecolor="#9aa0a6", zorder=3,
    )
    ax.add_feature(
        cfeature.COASTLINE.with_scale("110m"), linewidth=0.35,
        edgecolor="#333333", zorder=3,
    )
    im = ax.imshow(
        disp, extent=extent, origin="upper",
        transform=ccrs.PlateCarree(), cmap=cmap,
        norm=Normalize(vmin=0.0, vmax=1.0),
        interpolation="nearest", zorder=2,
    )
    ax.set_global()
    return im


def _running_mean(x: np.ndarray, window: int) -> np.ndarray:
    if window <= 1:
        return x
    x = x.astype(np.float64)
    pad = window // 2
    xpad = np.concatenate([np.full(pad, x[0]), x, np.full(pad, x[-1])])
    kernel = np.ones(window) / window
    return np.convolve(xpad, kernel, mode="valid")[: x.size]


def _hind_bau_trajectory(hindcast_csv: Path, ssp_csv: Path):
    """Load a hind->BAU continuous ensemble-mean trajectory for one GHM.

    Returns (years, mean, lo, hi) with the 5-95% inter-GCM band.  Uses
    SSP3-7.0 as the BAU baseline for the future branch.
    """
    hind = pd.read_csv(hindcast_csv)
    ssp = pd.read_csv(ssp_csv)
    hist_piv = hind.pivot_table(
        index="year", columns="gcm", values="calibrated_loss_km3_yr"
    )
    y_hist = hist_piv.index.values
    hist_mean = hist_piv.mean(axis=1).values
    hist_lo = hist_piv.quantile(0.05, axis=1).values
    hist_hi = hist_piv.quantile(0.95, axis=1).values

    bau = ssp[ssp["ssp"] == "ssp370"].pivot_table(
        index="year", columns="gcm", values="calibrated_loss_km3_yr"
    )
    y_bau = bau.index.values
    bau_mean = bau.mean(axis=1).values
    bau_lo = bau.quantile(0.05, axis=1).values
    bau_hi = bau.quantile(0.95, axis=1).values

    y = np.concatenate([y_hist, y_bau])
    m = np.concatenate([hist_mean, bau_mean])
    lo = np.concatenate([hist_lo, bau_lo])
    hi = np.concatenate([hist_hi, bau_hi])
    return y, m, lo, hi


def panel_b_trajectory(ax):
    """2-GHM committed-trajectory panel (WaterGAP solid + CWatM dashed).

    Fat 5-95% fans are deliberately NOT drawn here — they overlap across
    the two GHMs and swamp the trend signal (see Fig 5 for the full
    ensemble-spread treatment).  Instead, the ensemble-mean line per GHM
    is drawn with mild 11-yr smoothing; the inter-GCM 5-95% range is
    shown as a single errorbar at x=2100 per GHM.
    """
    # Main text: WaterGAP2-2e + CWatM only.  H08 is in the supplementary
    # 3-GHM-bracket figure because its small-groundwater-reservoir design
    # (Pokhrel et al. 2021 ISIMIP TWS intercomparison) requires alpha~12x
    # larger than WaterGAP/CWatM and would complicate the main-text
    # calibration-factor narrative.
    y_w, m_w, lo_w, hi_w = _hind_bau_trajectory(HINDCAST_CSV, SSP_CSV)
    have_cwatm = HINDCAST_CSV_CWATM.exists() and SSP_CSV_CWATM.exists()
    if have_cwatm:
        y_c, m_c, lo_c, hi_c = _hind_bau_trajectory(HINDCAST_CSV_CWATM, SSP_CSV_CWATM)
    else:
        y_c = m_c = lo_c = hi_c = None

    # Smoothed ensemble-mean lines for each GHM.
    m_w_s = _running_mean(m_w, 11)
    ax.plot(y_w, m_w_s, color="#8c2d3a", linewidth=1.7, ls="solid",
            label="Physics mean — WaterGAP2-2e (global $\\alpha$=9.0)", zorder=4)
    # Regional-alpha calibrated trajectory: pre-2014 hindcast x1.23, post-2014
    # SSP cascade x1.42 (per scripts/build_regional_alpha_calibration.py polygon
    # rescale on the 5 anchor basin polygons of Table V).  The break at 2014
    # reflects the larger correction in the post-hindcast period when
    # high-alpha basins (NCP, Indo-Gangetic, Nile) contribute more.
    scale_traj = np.where(y_w >= 2015, 1.34, 1.19)
    m_w_s_field = m_w_s * scale_traj
    ax.plot(y_w, m_w_s_field, color="#1b7c83", linewidth=1.7, ls="solid",
            label="Regional-$\\alpha$ calibration (polygon)", zorder=5)
    if have_cwatm:
        m_c_s = _running_mean(m_c, 11)
        ax.plot(y_c, m_c_s, color="#8c2d3a", linewidth=1.7, ls="dashed",
                label="Physics mean — CWatM", zorder=4)

    # Static RF reference — flat at ~1.9 km^3/yr, 2041-60 Tier-1 mean.
    ax.hlines(
        1.9, xmin=1901, xmax=2100,
        color="#1f77b4", linewidth=1.4, linestyle="--",
        label="Static RF (2041-60 flat)",
    )
    # Commitment gap shaded between RF flat line and WaterGAP physics mean
    # post-2014 (the committed, unavoidable component).
    future_mask = y_w >= 2014
    ax.fill_between(
        y_w[future_mask], 1.9, m_w_s[future_mask],
        where=m_w_s[future_mask] > 1.9,
        color="#c44e52", alpha=0.10, linewidth=0,
        label="Commitment gap (unavoidable)",
    )
    ax.axvline(2014, color="#666", linewidth=0.6, linestyle=":", alpha=0.6)
    # End-of-century inter-GCM 5-95% whiskers at x=2100 per GHM.
    def _whisker(y_arr, lo_arr, hi_arr, m_arr, xpos, color, marker="o"):
        # Take the 2071-2100 window for a stable 30-yr summary.
        mask = (y_arr >= 2071) & (y_arr <= 2100)
        lo_v = float(np.percentile(np.concatenate([lo_arr[mask], m_arr[mask]]), 5))
        hi_v = float(np.percentile(np.concatenate([hi_arr[mask], m_arr[mask]]), 95))
        med = float(np.median(m_arr[mask]))
        ax.errorbar(
            xpos, med, yerr=[[med - lo_v], [hi_v - med]],
            fmt=marker, markersize=4, markerfacecolor=color,
            markeredgecolor=color, ecolor=color, elinewidth=1.3,
            capsize=3, capthick=1.1, zorder=5,
        )
    _whisker(y_w, lo_w, hi_w, m_w, 2101.5, "#8c2d3a", marker="o")
    if have_cwatm:
        _whisker(y_c, lo_c, hi_c, m_c, 2103.5, "#8c2d3a", marker="s")

    ax.set_xlim(1901, 2110)
    ax.set_ylim(0, 80)
    ax.set_xlabel("Year")
    ax.set_ylabel("Global inelastic storage loss\n(km$^3$ yr$^{-1}$)")
    ax.grid(True, alpha=0.25, linewidth=0.3)
    ax.legend(
        loc="upper left", fontsize=6.4, frameon=False,
        handlelength=2.2, borderaxespad=0.25,
    )


def panel_c_deadline(ax):
    ds = xr.open_dataset(TIC_NC)
    fb = ds["first_breach_year"].sel(ssp="median_envelope").values
    cat = ds["category"].sel(ssp="median_envelope").values
    ds.close()
    n_hist = int((cat == 0).sum())
    n_imm = int(((cat == 1) & (fb <= 2035.0)).sum())
    n_later = int(((cat == 1) & (fb > 2035.0)).sum())
    n_never = max(
        TOTAL_AQUITARD_ELIGIBLE - (n_hist + n_imm + n_later), 0,
    )
    pct = [
        100.0 * n / TOTAL_AQUITARD_ELIGIBLE
        for n in (n_hist, n_imm, n_later, n_never)
    ]
    colors = ["#d62728", "#ff8c1a", "#fadf1c", "#d9d9d9"]
    labels = [
        "Already breached ($\\leq$2014)",
        "Imminent (2015$-$2035)",
        "Later (2036$-$2100)",
        "Never breached by 2100",
    ]
    ax.set_xlim(0, 100); ax.set_ylim(0, 1)
    ax.set_yticks([])
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_xticklabels(["0%", "25%", "50%", "75%", "100%"], fontsize=7)
    ax.tick_params(axis="x", labelsize=7, length=2, pad=1.5)

    # Reviewer-#2 response: the "already breached" fraction is sensitive
    # to the 5 mm water-equivalent threshold; varying it across the
    # literature-anchored 1-10 mm noise floor yields 65-85% (Extended
    # Data Fig 11).  Render that range as a thin bracket ABOVE the
    # stacked bar (the bar lives at y=0.1..0.9 inside ylim 0..1), with
    # the explanatory text directly above it.  Placing the bracket
    # above the bar avoids collision with the xlabel and the off-axis
    # colour-key legend below the panel.
    bracket_y = 0.92
    bracket_h = 0.04
    ax.add_patch(plt.Rectangle(
        (65.0, bracket_y), 20.0, bracket_h,
        facecolor="#aa3344", edgecolor="none", alpha=0.5, zorder=4,
    ))
    ax.plot([65.0, 65.0], [bracket_y - 0.03, bracket_y + bracket_h],
            color="#aa3344", lw=0.7, zorder=4)
    ax.plot([85.0, 85.0], [bracket_y - 0.03, bracket_y + bracket_h],
            color="#aa3344", lw=0.7, zorder=4)
    ax.text(
        75.0, bracket_y + bracket_h + 0.005,
        "5-mm threshold sensitivity 65-85%  (ED 11)",
        ha="center", va="bottom", fontsize=6.0, color="#aa3344",
    )

    # Minimum visible segment width: at 0.10% (the imminent 2015-2035
    # category, n=11 cells), a strictly proportional segment is below
    # one screen pixel and invisible.  Clip each segment to MIN_VISIBLE
    # for display only and rescale so the four segments still sum to 100.
    # Actual percentages are reported in the in-segment / leader-line
    # labels and in the caption.
    MIN_VISIBLE = 1.5
    disp = [max(p, MIN_VISIBLE) for p in pct]
    scale = 100.0 / sum(disp)
    render = [d * scale for d in disp]
    counts = [n_hist, n_imm, n_later, n_never]

    bar_y, bar_h = 0.5, 0.4  # narrower bar leaves room for sub-threshold callouts
    left = 0.0
    sub_idx = 0
    sub_layout = [(-4.0, 0.08), (+4.0, 0.08)]  # (x-offset, text-y) per sub-threshold
    for p_act, w, c, lab, n in zip(pct, render, colors, labels, counts):
        ax.barh(bar_y, w, left=left, height=bar_h, color=c,
                edgecolor="#333", linewidth=0.4, zorder=3)
        seg_cx = left + w / 2.0
        if p_act >= 7.0:
            ax.text(
                seg_cx, bar_y, f"{p_act:.1f}%",
                ha="center", va="center", fontsize=7.5,
                fontweight="bold",
                color="white" if c == "#d62728" else "#111",
            )
        elif p_act > 0:
            off_x, text_y = sub_layout[sub_idx % 2]
            label_cx = seg_cx + off_x
            ax.plot([seg_cx, seg_cx, label_cx],
                    [bar_y - bar_h / 2.0, 0.20, text_y + 0.04],
                    color="#333", lw=0.5, zorder=4)
            ax.text(label_cx, text_y, f"{p_act:.1f}% (n={n})",
                    ha="center", va="top", fontsize=6.0, color="#333",
                    zorder=4)
            sub_idx += 1
        left += w
    ax.set_xlabel(
        "Fraction of aquitard-eligible area "
        f"(N = {TOTAL_AQUITARD_ELIGIBLE:,} 0.5$^\\circ$ cells)",
        fontsize=7.5,
    )
    # colour-key legend placed in figure coordinates below the xlabel
    # so it never collides with the panel above.
    from matplotlib.patches import Patch
    handles = [Patch(facecolor=c, edgecolor="#333", linewidth=0.3, label=lab)
               for c, lab in zip(colors, labels)]
    ax.legend(
        handles=handles, loc="upper center",
        bbox_to_anchor=(0.5, -0.55), ncol=2, fontsize=6.3,
        frameon=False, handlelength=1.0, handleheight=0.9,
        columnspacing=1.0, borderaxespad=0.0,
    )
    for spine in ("top", "left", "right"):
        ax.spines[spine].set_visible(False)


def panel_d_slr(ax):
    # Horizontal stacked bar: 0.4 mm/yr Konikow 2011 depletion-driven SLR,
    # of which 0.05 mm/yr is the irreversible-compaction tail this paper
    # resolves (~12%).  The remaining 0.35 mm/yr is reversible dewatering
    # (elastic; recoverable by managed recharge).
    irrev = 0.05
    rev = 0.35
    total = irrev + rev

    ax.set_xlim(0, 0.45); ax.set_ylim(0, 1)
    ax.set_yticks([])
    ax.set_xticks([0.0, 0.1, 0.2, 0.3, 0.4])
    ax.set_xticklabels(
        ["0", "0.1", "0.2", "0.3", "0.4"], fontsize=7,
    )
    ax.tick_params(axis="x", labelsize=7, length=2, pad=1.5)

    ax.barh(0.5, irrev, left=0, height=0.6, color="#6a3d9a",
            edgecolor="#333", linewidth=0.4, zorder=3,
            label="Irreversible compaction (this study)")
    ax.barh(0.5, rev, left=irrev, height=0.6, color="#cab2d6",
            edgecolor="#333", linewidth=0.4, zorder=3,
            label="Reversible dewatering")

    # Bar-internal value labels only (irreversible 0.05, reversible 0.35,
    # and the total).  The irreversible-share-of-total ratio (0.05 / 0.40
    # = ~12%) is reported in the abstract and Results; not duplicated as
    # an in-figure annotation.
    ax.text(
        irrev / 2.0, 0.5, f"{irrev:.2f}",
        ha="center", va="center", fontsize=7.5,
        color="white", fontweight="bold",
    )
    ax.text(
        irrev + rev / 2.0, 0.5, f"{rev:.2f}",
        ha="center", va="center", fontsize=7.5, color="#111",
    )
    ax.text(
        total + 0.005, 0.5, f"total {total:.2f}",
        va="center", ha="left", fontsize=7, color="#333",
    )

    ax.set_xlabel(
        "Groundwater-depletion contribution to SLR "
        "(mm yr$^{-1}$)", fontsize=7.5,
    )
    from matplotlib.patches import Patch
    handles = [
        Patch(facecolor="#6a3d9a", edgecolor="#333", linewidth=0.3,
              label="Irreversible (this study)"),
        Patch(facecolor="#cab2d6", edgecolor="#333", linewidth=0.3,
              label="Reversible dewatering"),
    ]
    ax.legend(
        handles=handles, loc="upper center",
        bbox_to_anchor=(0.5, -0.55), ncol=2, fontsize=6.3,
        frameon=False, handlelength=1.0, handleheight=0.9,
        columnspacing=1.0, borderaxespad=0.0,
    )
    for spine in ("top", "left", "right"):
        ax.spines[spine].set_visible(False)


def main():
    # Three GridSpec rows only — colorbar for panel A is placed as an
    # axes-relative inset on ax_a itself, which pins it to where the
    # Robinson globe actually draws (not where the enclosing rectangle
    # sits) and removes the large whitespace that made previous renders
    # look like the colorbar was disconnected from the map.
    fig = plt.figure(figsize=(7.4, 7.6))
    gs = GridSpec(
        nrows=3, ncols=2, figure=fig,
        height_ratios=[2.00, 1.25, 0.75],
        left=0.11, right=0.97, top=0.97, bottom=0.14,
        hspace=0.55, wspace=0.28,
    )

    ax_a = fig.add_subplot(gs[0, :], projection=ccrs.Robinson())
    im_a = panel_a_map(ax_a)
    # Axes-relative inset colorbar, pinned to the map's bottom.
    cax_a = ax_a.inset_axes([0.18, -0.08, 0.64, 0.035])
    cb = fig.colorbar(im_a, cax=cax_a, orientation="horizontal")
    cb.set_label(
        "P(subsidence $\\geq$ 1 cm yr$^{-1}$): RF voting fraction",
        fontsize=7.3,
    )
    cb.ax.tick_params(labelsize=6.8)

    ax_b = fig.add_subplot(gs[1, :])
    panel_b_trajectory(ax_b)

    ax_c = fig.add_subplot(gs[2, 0])
    panel_c_deadline(ax_c)

    ax_d = fig.add_subplot(gs[2, 1])
    panel_d_slr(ax_d)

    for fmt in ("png", "pdf", "svg"):
        p = OUT_DIR / f"Fig0_narrative.{fmt}"
        fig.savefig(p, dpi=260, facecolor="white")
        print(f"  wrote {p.relative_to(REPO)}")
    plt.close(fig)


if __name__ == "__main__":
    main()
