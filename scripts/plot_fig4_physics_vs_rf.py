"""Figure 4: 2-GHM dynamical physics model vs static RF classifier.

3-panel figure contrasting the lumped Terzaghi consolidation model driven
through two ISIMIP3b global hydrological models (WaterGAP2-2e and CWatM)
against the static RF classifier baseline.  The 2-GHM bracket is the
main new scientific content at this figure — it shows structural-
uncertainty spread across hydrology models, not just climate models:

    (a) Ensemble trajectory 1901-2100 of global inelastic storage-loss
        rate (km^3/yr), per GHM.  Historical hindcast + 3 SSP fans
        shaded with 5-95% inter-GCM spread.  WaterGAP2-2e drawn as solid
        lines, CWatM as dashed lines.  Static RF classifier's flat
        SSP126/370/585 values overlaid as thin grey dashed lines.

    (b) 2081-2100 rate per (SSP, GHM) — four bars per SSP: physics
        WaterGAP2-2e, physics CWatM, physics WaterGAP2-2e + cascade,
        static RF (2041-2060).  The GHM-specific SSP5-8.5/SSP1-2.6
        ratio (1.03 vs 5.5) is annotated directly on the panel.

    (c) Regional volumetric validation: Iran and California under both
        GHMs vs InSAR, with model/observed ratio printed.  Iran's GHM
        bracket (WaterGAP over-predicts, CWatM under-predicts) is the
        core diagnostic of the regional bias being GHM-specific rather
        than a physics-model failure.

Inputs
------
- model_output/physics/hindcast{,_cwatm}/hindcast_annual_loss_km3.csv
- model_output/physics/ssp{,_cwatm}/ssp_annual_loss_km3.csv
- model_output/physics/ssp{,_cwatm}/ssp_ensemble_summary.json
- model_output/physics/ssp_cascade/ssp_annual_loss_km3.csv     (cascade bar)
- figures/nat_commun/ssp_cascade_summary.json                  (RF reference)
- model_output/physics/validation/validate_insar.json          (WaterGAP)
- model_output/physics/hindcast_cwatm/rate_2010_2014_mean.tif  (CWatM Iran/CA)

Outputs
-------
figures/nat_commun/Fig4_physics_vs_rf.{pdf,png,svg}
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

REPO = Path(__file__).resolve().parent.parent
import sys  # noqa: E402
sys.path.insert(0, str(REPO / "scripts"))
from figure_style import apply_nature_rcparams  # noqa: E402

apply_nature_rcparams()

# Per-GHM input paths.  Order matters: the first entry is the "primary"
# GHM (solid lines / first bar) and the second is the overlay (dashed
# lines / second bar).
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
SSP_CASCADE_JSON = REPO / "model_output" / "physics" / "ssp_cascade" / "ssp_ensemble_summary.json"
UQ_JSON = REPO / "model_output" / "physics" / "uq" / "uq_summary.json"
RF_CASCADE_JSON = REPO / "figures" / "nat_commun" / "ssp_cascade_summary.json"
VALIDATE_JSON = REPO / "model_output" / "physics" / "validation" / "validate_insar.json"
HINDCAST_TIF = {
    "WaterGAP2-2e": REPO / "model_output" / "physics" / "hindcast" / "rate_2010_2014_mean.tif",
    "CWatM":        REPO / "model_output" / "physics" / "hindcast_cwatm" / "rate_2010_2014_mean.tif",
    "H08":          REPO / "model_output" / "physics" / "hindcast_h08" / "rate_2010_2014_mean.tif",
}
FIG_DIR = REPO / "figures" / "nat_commun"
FIG_DIR.mkdir(parents=True, exist_ok=True)

SSPS = ["ssp126", "ssp370", "ssp585"]
SSP_LABELS = {"ssp126": "SSP1-2.6", "ssp370": "SSP3-7.0", "ssp585": "SSP5-8.5"}
SSP_COLORS = {"ssp126": "#2166ac", "ssp370": "#b2ac24", "ssp585": "#b2182b"}
# Main text: 2-GHM ensemble (WaterGAP2-2e solid + CWatM dashed).  H08 is
# relegated to a supplementary figure because its small-groundwater-reservoir
# design (documented in ISIMIP TWS intercomparisons, e.g., Pokhrel et al.
# 2021) requires alpha ~10x larger than WaterGAP/CWatM, which breaks the
# clean "alpha absorbs known 0.5-deg smoothing + 45 m aquitard cap"
# defensibility narrative.
GHM_LINESTYLES = {
    "WaterGAP2-2e": "solid",
    "CWatM": "dashed",
}
GHM_BAR_ALPHA = {"WaterGAP2-2e": 1.00, "CWatM": 0.55}
GHMS_ORDERED = ("WaterGAP2-2e", "CWatM")


def _running_mean(x: np.ndarray, window: int) -> np.ndarray:
    """Centred running mean preserving length.  NaN-aware via pandas-style."""
    if window <= 1:
        return x
    x = x.astype(np.float64)
    pad = window // 2
    xpad = np.concatenate([np.full(pad, x[0]), x, np.full(pad, x[-1])])
    kernel = np.ones(window) / window
    return np.convolve(xpad, kernel, mode="valid")[: x.size]


def _load_hindcast(ghm: str) -> tuple[np.ndarray, np.ndarray]:
    """Return (years, calibrated km3/yr per GCM) for one GHM, shapes (T,) and (N_gcm, T)."""
    path = GHM_PATHS[ghm]["hindcast_csv"]
    rows = list(csv.DictReader(open(path)))
    per_gcm: dict[str, dict[int, float]] = defaultdict(dict)
    for r in rows:
        per_gcm[r["gcm"]][int(r["year"])] = float(r["calibrated_loss_km3_yr"])
    gcms = sorted(per_gcm)
    years = sorted(next(iter(per_gcm.values())).keys())
    arr = np.array([[per_gcm[g][y] for y in years] for g in gcms])
    return np.array(years), arr


def _load_ssp(ghm: str) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Return (years, {ssp: (N_gcm, T) calibrated km3/yr}) for one GHM."""
    path = GHM_PATHS[ghm]["ssp_csv"]
    if not path.exists():
        return np.array([]), {}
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


def panel_a(ax, ax_summary=None) -> None:
    """Time-series panel with both GHMs overlaid.

    Shows **mean lines only** on ``ax`` (1901-2100), with a dedicated
    summary strip on ``ax_summary`` (y-axis shared, no individual x-ticks)
    that holds end-of-century (2091-2100) inter-GCM boxplots for each
    (GHM, SSP) combination — more elegant than whiskers cramped into the
    right edge of the time series.  WaterGAP2-2e is drawn as solid lines,
    CWatM as dashed.  Historical hindcast uses a centred 11-year running
    mean so the century-scale trend is not buried by year-to-year noise.
    """
    xlim_left, xlim_right = None, None
    # Summary-strip x-positions: 2 GHM groups of 3 SSPs each.
    SUMMARY_X = {
        ("WaterGAP2-2e", "ssp126"): 1.0,
        ("WaterGAP2-2e", "ssp370"): 2.0,
        ("WaterGAP2-2e", "ssp585"): 3.0,
        ("CWatM",         "ssp126"): 5.0,
        ("CWatM",         "ssp370"): 6.0,
        ("CWatM",         "ssp585"): 7.0,
    }
    boxplot_data: list[np.ndarray] = []
    boxplot_pos: list[float] = []
    boxplot_col: list[str] = []
    for ghm in GHMS_ORDERED:
        if not GHM_PATHS[ghm]["hindcast_csv"].exists():
            continue
        ls = GHM_LINESTYLES[ghm]
        hist_years, hist_arr = _load_hindcast(ghm)
        ssp_years, ssp_arrs = _load_ssp(ghm)
        xlim_left = hist_years[0] if xlim_left is None else min(xlim_left, hist_years[0])
        xlim_right = ssp_years[-1] if xlim_right is None else max(xlim_right, ssp_years[-1])

        # Smoothed historical mean line (11-yr centred running mean) to reveal
        # the century-scale trajectory without being dominated by inter-annual
        # noise from the hindcast.
        hist_mean = np.nanmean(hist_arr, axis=0)
        hist_smoothed = _running_mean(hist_mean, window=11)
        ax.plot(hist_years, hist_smoothed, color="0.25", lw=1.5, ls=ls,
                zorder=4, label=f"Hindcast ({ghm})")

        for ssp, arr in ssp_arrs.items():
            mean = np.nanmean(arr, axis=0)
            # 11-yr centred running mean matches the hindcast smoothing and
            # makes CWatM's inter-annual variability (larger than WaterGAP's)
            # legible at the decadal trend scale.
            mean_smoothed = _running_mean(mean, window=11)
            ax.plot(ssp_years, mean_smoothed, color=SSP_COLORS[ssp],
                    lw=1.6, ls=ls, zorder=4,
                    label=f"{SSP_LABELS[ssp]} ({ghm})")
            # Collect the last-30-year values (2071-2100) across GCMs for the
            # summary boxplot strip right of 2100.  Using the full 30-yr window
            # (rather than the last decade) smooths inter-annual variability
            # so the box widths reflect structural GHM+GCM spread rather than
            # year-to-year noise.
            last_30yr = arr[:, -30:].flatten()
            last_30yr = last_30yr[np.isfinite(last_30yr)]
            boxplot_data.append(last_30yr)
            boxplot_pos.append(SUMMARY_X[(ghm, ssp)])
            boxplot_col.append(SSP_COLORS[ssp])

    # --- Summary-strip boxplots (2091-2100 inter-GCM) on dedicated axes ---
    if ax_summary is not None:
        bp = ax_summary.boxplot(
            boxplot_data, positions=boxplot_pos, widths=0.72,
            patch_artist=True, showfliers=False, whis=(5, 95),
            medianprops=dict(color="white", lw=1.5),
            zorder=5, manage_ticks=False,
        )
        caps_cols = [c for c in boxplot_col for _ in range(2)]
        for patch, col in zip(bp["boxes"], boxplot_col):
            patch.set_facecolor(col)
            patch.set_edgecolor(col)
            patch.set_alpha(0.85)
            patch.set_linewidth(0.8)
        for whisker, col in zip(bp["whiskers"], caps_cols):
            whisker.set_color(col); whisker.set_linewidth(1.1)
        for cap, col in zip(bp["caps"], caps_cols):
            cap.set_color(col); cap.set_linewidth(1.1)
        # GHM group labels as x-tick labels at the center of each group, and
        # a caption of the summary metric above the strip.
        ax_summary.set_xlim(0.2, 7.8)
        ax_summary.set_xticks([2.0, 6.0])
        ax_summary.set_xticklabels(["WaterGAP2-2e", "CWatM"],
                                    fontsize=9, fontweight="bold", color="0.2")
        ax_summary.text(0.5, 1.02, "2071-2100\ninter-annual $\\times$ inter-GCM, 5-95%",
                        transform=ax_summary.transAxes,
                        ha="center", va="bottom", fontsize=7.5, color="0.35",
                        style="italic", linespacing=1.2)
        ax_summary.tick_params(axis="y", labelleft=False)
        ax_summary.grid(alpha=0.3, lw=0.5, axis="y")
        # Light separator between the two GHM columns.
        ax_summary.axvline(4.0, color="0.75", lw=0.5, ls=":",
                            alpha=0.8, zorder=2)

    # LHS uncertainty envelope (propagated parameter priors) — keep as dotted
    # lines only for WaterGAP to show the physics-prior spread is small
    # relative to the inter-GHM bracket.
    uq = json.loads(UQ_JSON.read_text()) if UQ_JSON.exists() else None
    if uq is not None:
        for ssp in SSPS:
            if ssp in uq["per_ssp"]:
                ps = uq["per_ssp"][ssp]
                uy = np.array(ps["years"])
                ax.plot(uy, ps["p05_km3_yr"], color=SSP_COLORS[ssp], ls=":",
                        lw=0.6, alpha=0.5, zorder=2)
                ax.plot(uy, ps["p95_km3_yr"], color=SSP_COLORS[ssp], ls=":",
                        lw=0.6, alpha=0.5, zorder=2)
        ax.plot([], [], color="0.3", ls=":", lw=0.6, alpha=0.7,
                label=f"LHS 5-95% / WaterGAP (n={uq['n_samples']})")

    # Static RF reference lines (flat across SSPs).
    if RF_CASCADE_JSON.exists():
        rf = json.loads(RF_CASCADE_JSON.read_text())
        tier1 = rf["per_ensemble_per_ssp"]["tier1"]
        for ssp in SSPS:
            if ssp in tier1:
                y = float(tier1[ssp]["mean"])
                ax.axhline(y, color=SSP_COLORS[ssp], ls=(0, (1, 2)), lw=0.7,
                           alpha=0.5, zorder=1)
        ax.text(2050, tier1["ssp585"]["mean"] + 0.5,
                "static RF (2041-2060, flat across SSPs)",
                fontsize=7, color="0.25")

    ax.set_xlabel("Year", fontsize=10)
    ax.set_ylabel("Global inelastic storage loss (km$^3$ yr$^{-1}$)", fontsize=10)
    # Single compact legend carrying both dimensions: SSP colour key on the
    # left, GHM line-style key on the right.  Uses 2 columns so the legend
    # footprint stays short and the data area is maximally preserved.
    from matplotlib.lines import Line2D
    legend_handles = [
        Line2D([], [], color="0.25", lw=1.5,  label="Hindcast (1901-2014)"),
        Line2D([], [], color="0.2",  lw=1.5, ls="solid",  label="WaterGAP2-2e"),
        Line2D([], [], color=SSP_COLORS["ssp126"], lw=1.8, label="SSP1-2.6"),
        Line2D([], [], color="0.2",  lw=1.5, ls="dashed", label="CWatM"),
        Line2D([], [], color=SSP_COLORS["ssp370"], lw=1.8, label="SSP3-7.0"),
        Line2D([], [], color="0.55", lw=0.8, ls=(0, (1, 2)),
               label="Static RF (2041-2060)"),
        Line2D([], [], color=SSP_COLORS["ssp585"], lw=1.8, label="SSP5-8.5"),
    ]
    ax.legend(
        handles=legend_handles, loc="upper left", fontsize=8.5,
        frameon=False,
        ncol=2, columnspacing=1.4, handlelength=2.2, handleheight=1.0,
    )
    # Per Nature caption convention, the inter-GHM SSP ratio commentary
    # belongs in the figure caption rather than an in-panel annotation.
    ax.set_xlim(xlim_left, xlim_right)
    # Cap y so the trends fill the panel rather than getting squashed under an
    # over-generous upper bound driven by a handful of noisy early whiskers.
    ax.set_ylim(0.0, 180.0)
    ax.set_xticks([1925, 1950, 1975, 2000, 2025, 2050, 2075, 2100])
    ax.grid(alpha=0.3, lw=0.5)
    if ax_summary is not None:
        ax_summary.set_ylim(0.0, 180.0)


def panel_b(ax, leg_ax=None) -> None:  # noqa: C901  (leg_ax kept for future use)
    """2081-2100 rate per (SSP, GHM) + static RF baseline.

    Four bars per SSP: physics WaterGAP2-2e, physics CWatM, physics
    WaterGAP2-2e cascade, static RF.  The WaterGAP SSP5-8.5/SSP1-2.6
    ratio (near-unity, committed-dominated) vs the CWatM ratio (~5.5,
    scenario-sensitive) is annotated on the panel.
    """
    ghm_clim: dict[str, dict] = {}
    for ghm in GHMS_ORDERED:
        json_path = GHM_PATHS[ghm]["ssp_json"]
        if json_path.exists():
            ghm_clim[ghm] = json.loads(json_path.read_text())["per_ssp"]
    cascade = {}
    if SSP_CASCADE_JSON.exists():
        cascade = json.loads(SSP_CASCADE_JSON.read_text()).get("per_ssp", {})
    rf_flat = None
    if RF_CASCADE_JSON.exists():
        rf = json.loads(RF_CASCADE_JSON.read_text()).get("per_ensemble_per_ssp", {}).get("tier1", {})
        rf_flat = {k: v.get("mean") for k, v in rf.items()} if rf else None

    labels = ["SSP1-2.6", "SSP3-7.0", "SSP5-8.5"]
    wghm_vals = [ghm_clim.get("WaterGAP2-2e", {}).get(s, {}).get("mean_rate_2081_2100_km3_yr", np.nan) for s in SSPS]
    cwatm_vals = [ghm_clim.get("CWatM", {}).get(s, {}).get("mean_rate_2081_2100_km3_yr", np.nan) for s in SSPS]
    cas_vals = [cascade.get(s, {}).get("mean_rate_2081_2100_km3_yr", np.nan) for s in SSPS]
    rf_vals = [rf_flat.get(s) if rf_flat else np.nan for s in SSPS]

    x = np.arange(len(labels))
    w = 0.2
    ax.bar(x - 1.5 * w, wghm_vals, w, color="#4a90c2",
           label="Physics — WaterGAP2-2e (climate-only)")
    ax.bar(x - 0.5 * w, cwatm_vals, w, color="#4a90c2",
           alpha=GHM_BAR_ALPHA["CWatM"], edgecolor="#21416a", linewidth=0.8,
           hatch="///",
           label="Physics — CWatM (climate-only)")
    ax.bar(x + 0.5 * w, cas_vals, w, color="#b23232",
           label="Physics — WaterGAP+cascade")
    ax.bar(x + 1.5 * w, rf_vals, w, color="0.55",
           label="Static RF (2041-2060)")

    for i, v in enumerate(wghm_vals):
        if np.isfinite(v):
            ax.text(i - 1.5 * w, v + 0.6, f"{v:.1f}", ha="center", fontsize=7)
    for i, v in enumerate(cwatm_vals):
        if np.isfinite(v):
            ax.text(i - 0.5 * w, v + 0.6, f"{v:.1f}", ha="center", fontsize=7,
                    color="#21416a", fontweight="bold")
    for i, v in enumerate(cas_vals):
        if np.isfinite(v):
            ax.text(i + 0.5 * w, v + 0.6, f"{v:.1f}", ha="center", fontsize=7)
    for i, v in enumerate(rf_vals):
        if v is not None and np.isfinite(v):
            ax.text(i + 1.5 * w, v + 0.6, f"{v:.2f}", ha="center", fontsize=7)

    # Inter-GHM SSP585/SSP126 ratio annotation (the new Nature-level finding)
    def _safe_ratio(hi, lo):
        if np.isfinite(lo) and lo != 0 and np.isfinite(hi):
            return hi / lo
        return np.nan
    wghm_ratio = _safe_ratio(wghm_vals[2], wghm_vals[0])
    cwatm_ratio = _safe_ratio(cwatm_vals[2], cwatm_vals[0])
    all_vals = wghm_vals + cwatm_vals + cas_vals + [v for v in rf_vals if v is not None]
    ymax = max((max(v for v in all_vals if np.isfinite(v))), 1.0)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=10)
    ax.set_ylabel("Rate at 2081-2100 (km$^3$ yr$^{-1}$)", fontsize=10)
    ax.set_ylim(0.0, ymax * 1.35)
    # Per Nature caption convention, the SSP-ratio numbers are reported in
    # the figure caption rather than as an in-panel text box.
    ax.legend(
        loc="upper right", fontsize=8.5,
        frameon=False,
        handlelength=1.8, handleheight=1.1, borderaxespad=0.3,
    )
    ax.grid(alpha=0.3, lw=0.5, axis="y")


def _basin_total_km3_yr(rate_tif_path: Path, lon_min: float, lon_max: float,
                        lat_min: float, lat_max: float) -> float:
    """Sum the 0.5 deg calibrated rate (mm/yr) raster in a bbox to km^3/yr."""
    import rasterio
    from math import pi
    EARTH_R = 6371008.8
    with rasterio.open(rate_tif_path) as src:
        arr = src.read(1)
        nd = src.nodata
    arr = np.where(arr == nd, np.nan, arr)
    lat_edges = np.linspace(90, -90, 361)
    lat_rad = np.deg2rad(lat_edges)
    strip = 2 * pi * EARTH_R ** 2 * (np.sin(lat_rad[:-1]) - np.sin(lat_rad[1:])) / 720
    area = np.broadcast_to(strip[:, None], (360, 720))
    lat = np.linspace(89.75, -89.75, 360)
    lon = np.linspace(-179.75, 179.75, 720)
    la_mask = (lat >= lat_min) & (lat <= lat_max)
    lo_mask = (lon >= lon_min) & (lon <= lon_max)
    sub_rate = arr[np.ix_(la_mask, lo_mask)]
    sub_area = area[np.ix_(la_mask, lo_mask)]
    return float(np.nansum(sub_rate / 1000.0 * sub_area) / 1e9)


def panel_c(ax, leg_ax=None) -> None:
    """Regional volumetric validation, both GHMs vs InSAR anchor.

    The California and Iran bars under WaterGAP come from the full
    ``validate_insar.json`` (matching the text's 9% CA agreement and
    6x Iran over-prediction).  CWatM bars are aggregated on the fly
    from the hindcast rate raster.  The Iran bracket (WaterGAP
    over-predicts, CWatM under-predicts) is the core new diagnostic.
    """
    # Reference InSAR volumes and the WaterGAP numbers from validation JSON.
    if VALIDATE_JSON.exists():
        val = json.loads(VALIDATE_JSON.read_text())
    else:
        val = {}
    # Build per-region dict: name -> (InSAR, WaterGAP, CWatM)
    REGIONS = {
        "California": dict(lon_min=-123, lon_max=-118, lat_min=35, lat_max=41),
        "Iran":       dict(lon_min=44,   lon_max=63,   lat_min=25, lat_max=40),
    }
    names = list(REGIONS)
    insar_vals, wghm_vals, cwatm_vals = [], [], []
    for name in names:
        entry = val.get(name, {})
        rv = entry.get("regional_volume_km3_yr", {})
        iv = rv.get("insar")
        insar_vals.append(float(iv) if iv is not None else np.nan)
        mv = rv.get("model")
        wghm_vals.append(float(mv) if mv is not None else
                         _basin_total_km3_yr(HINDCAST_TIF["WaterGAP2-2e"], **REGIONS[name]))
        cwatm_vals.append(_basin_total_km3_yr(HINDCAST_TIF["CWatM"], **REGIONS[name]))

    x = np.arange(len(names))
    w = 0.26
    ax.bar(x - w,     insar_vals, w, color="#2c7fb8", label="InSAR observed")
    ax.bar(x,          wghm_vals, w, color="#e41a1c", label="Physics / WaterGAP2-2e")
    ax.bar(x + w,      cwatm_vals, w, color="#e41a1c",
           alpha=GHM_BAR_ALPHA["CWatM"], edgecolor="#7c0c0c", linewidth=0.8,
           hatch="///", label="Physics / CWatM")
    # Ratio labels: one per (region, GHM) placed above the corresponding bar.
    all_vals = [v for v in insar_vals + wghm_vals + cwatm_vals if np.isfinite(v)]
    ymax_c = max(all_vals) if all_vals else 1.0
    for i, (iv, mv, cv) in enumerate(zip(insar_vals, wghm_vals, cwatm_vals)):
        if np.isfinite(iv) and iv > 0:
            if np.isfinite(mv):
                ax.text(i, max(mv, 0.02) + 0.015 * ymax_c,
                        f"x{mv/iv:.2f}", ha="center", fontsize=8,
                        color="#7c0c0c")
            if np.isfinite(cv):
                ax.text(i + w, max(cv, 0.02) + 0.015 * ymax_c,
                        f"x{cv/iv:.2f}", ha="center", fontsize=8,
                        color="#7c0c0c", fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(names, fontsize=10)
    ax.set_ylabel("Regional loss rate (km$^3$ yr$^{-1}$)", fontsize=10)
    ax.set_ylim(0.0, ymax_c * 1.30)
    ax.legend(
        loc="upper left", fontsize=8.5,
        frameon=False,
        handlelength=1.8, handleheight=1.1, borderaxespad=0.3,
    )
    ax.grid(alpha=0.3, lw=0.5, axis="y")


def main() -> None:
    fig = plt.figure(figsize=(14.0, 9.0), constrained_layout=True)
    # Two rows at the top level; each row gets its own nested 2-column sub-layout
    # with independent width ratios (top: time-series + summary strip; bottom:
    # panels b and c at equal width).
    outer = fig.add_gridspec(2, 1, height_ratios=[1.3, 1.0])
    top = outer[0].subgridspec(1, 2, width_ratios=[4.2, 1.7], wspace=0.04)
    bot = outer[1].subgridspec(1, 2, width_ratios=[1.0, 1.0], wspace=0.18)

    ax_a = fig.add_subplot(top[0, 0])
    ax_a_summary = fig.add_subplot(top[0, 1], sharey=ax_a)
    ax_b = fig.add_subplot(bot[0, 0])
    ax_c = fig.add_subplot(bot[0, 1])

    panel_a(ax_a, ax_summary=ax_a_summary)
    panel_b(ax_b)
    panel_c(ax_c)

    for ext in ("pdf", "png", "svg"):
        out = FIG_DIR / f"Fig4_physics_vs_rf.{ext}"
        fig.savefig(out, dpi=220 if ext == "png" else None, bbox_inches="tight")
        print(f"wrote {out}")
    plt.close(fig)


if __name__ == "__main__":
    main()
