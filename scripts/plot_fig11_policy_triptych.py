import os
"""Figure 11 — policy triptych.

Three forward-looking, policy-relevant panels that close the paper's
hazard and governance story:

(a) Time to Irreversible Compaction (TIC): per 0.5 deg cell the year
    at which the lumped Terzaghi model first accumulates permanent
    inelastic compaction, multi-SSP median envelope.  Historical
    breaches (<= 2014) drawn as a pale ghost layer so the 21st-century
    year-of-breach gradient remains the dominant visual signal.

(b) Avoidable vs unavoidable storage loss: annual global storage-loss
    rate 2025-2100 under three stylised pumping-reduction pathways
    (1 %/yr, 2 %/yr, immediate halt) on the SSP3-7.0 baseline, plus a
    shaded envelope showing the SSP1-2.6 to SSP5-8.5 BAU range from the
    main projection.  Grey committed-baseline band = halt scenario.

(c) Count-based critical-infrastructure exposure: population within
    2 km cells whose cumulative SSP3-7.0 compaction by 2100 exceeds
    0.5 m (decimated to 0.2 deg for display).  Top-10 countries ranked
    by exposed power plants and dams/reservoirs in a dedicated
    horizontal-bar subpanel below the map.

All panel headings are in the figure CAPTION, not on the axes --
per project convention, figures carry no in-axes titles.  Colorbars
and legends occupy dedicated GridSpec rows; nothing overlaps land or
data (CLAUDE.md sec 49-58).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import cartopy.crs as ccrs
import cartopy.feature as cfeature
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm, ListedColormap, LogNorm
from matplotlib.patches import Patch
import numpy as np
import pandas as pd
import rasterio
import xarray as xr

REPO = Path(__file__).resolve().parents[1]
import sys  # noqa: E402
sys.path.insert(0, str(REPO / "scripts"))
from figure_style import apply_nature_rcparams  # noqa: E402

FIG_DIR = REPO / "figures" / "nat_commun"
FIG_DIR.mkdir(parents=True, exist_ok=True)

apply_nature_rcparams()

TIC_NC = REPO / "model_output" / "physics" / "tic" / "tic_multi_ssp.nc"
PUMP_CSV = REPO / "model_output" / "physics" / "pumping_scenarios" / "avoidable_loss.csv"
PUMP_SUMMARY = REPO / "model_output" / "physics" / "pumping_scenarios" / "avoidable_summary.json"
PUMP_SUMCSV = REPO / "model_output" / "physics" / "pumping_scenarios" / "avoidable_summary.csv"
SSP_ANNUAL_CSV = REPO / "model_output" / "physics" / "ssp" / "ssp_annual_loss_km3.csv"
SSP_ANNUAL_CSV_CWATM = REPO / "model_output" / "physics" / "ssp_cwatm" / "ssp_annual_loss_km3.csv"
SSP_ANNUAL_CSV_H08 = REPO / "model_output" / "physics" / "ssp_h08" / "ssp_annual_loss_km3.csv"
EXP_TIF = REPO / "model_output" / "exposure" / "exposure_grid.tif"
EXP_CSV = REPO / "model_output" / "exposure" / "exposure_counts_country.csv"
EXP_SUMMARY = REPO / "model_output" / "exposure" / "exposure_summary.json"

SCENARIO_COLOUR = {
    "BAU":  "#d62728",
    "slow": "#ff7f0e",
    "fast": "#2ca02c",
    "halt": "#1f77b4",
}
SCENARIO_LABEL = {
    "BAU":  "BAU (SSP3-7.0)",
    "slow": "1 %/yr reduction",
    "fast": "2 %/yr reduction",
    "halt": "immediate halt (2025)",
}


def _downsample_sum(arr: np.ndarray, block: int) -> np.ndarray:
    H, W = arr.shape
    Hb = (H // block) * block
    Wb = (W // block) * block
    arr = arr[:Hb, :Wb]
    return arr.reshape(Hb // block, block, Wb // block, block).sum(axis=(1, 3))


def _base_features(ax):
    ax.add_feature(cfeature.OCEAN, facecolor="#eaf2f8", zorder=0)
    ax.add_feature(cfeature.LAND, facecolor="#f4f1ea", zorder=0)


def _finish_map(ax):
    ax.add_feature(cfeature.COASTLINE, linewidth=0.3, edgecolor="#444")
    ax.add_feature(cfeature.BORDERS, linewidth=0.15, edgecolor="#888")
    ax.set_global()
    ax.spines["geo"].set_edgecolor("#aaa")


# ---------------------------------------------------------------------------
# Panel A — TIC (continuous breach-year colormap)
# ---------------------------------------------------------------------------
def _panel_A(ax, cax):
    ds = xr.open_dataset(TIC_NC)
    fb = ds["first_breach_year"].sel(ssp="median_envelope").values.astype(np.float32)
    cat = ds["category"].sel(ssp="median_envelope").values
    ds.close()

    lat = np.linspace(90.0, -90.0, 361)
    lon = np.linspace(-180.0, 180.0, 721)

    # Two visual layers (reviewer Proposal 1: continuous "compaction
    # deadline" map analogous to a carbon-budget clock):
    #
    #   layer 1 -- already-breached cells (category == 0, deadline already
    #              past as of 2014) drawn as a saturated dark-red overlay,
    #              so the dominant majority class reads as a single
    #              "deadline past" footprint instead of saturating one
    #              end of a continuous gradient.
    #   layer 2 -- 21st-century breaches (category == 1, deadline within
    #              2015-2100) drawn with a continuous plasma_r gradient:
    #              year=2015 -> bright yellow (closest deadline, most
    #              urgent), year=2100 -> dark purple (deadline farthest
    #              out, slack for policy).
    #   never-breached cells (category == 2 or NaN) are transparent so
    #   the LAND feature beneath shows through.
    hist_m = cat == 0
    future_m = cat == 1
    n_hist = int(hist_m.sum())
    n_future = int(future_m.sum())
    n_imm = int(((cat == 1) & (fb <= 2035.0)).sum())
    n_later = int(((cat == 1) & (fb > 2035.0)).sum())
    print(f"  TIC cells: hist={n_hist:,}  21C={n_future:,}  "
          f"(of which imminent <=2035: {n_imm:,}, later: {n_later:,})")

    _base_features(ax)

    # Layer 1: solid dark-red fill for already-breached cells.
    hist_layer = np.where(hist_m, 1.0, np.nan).astype(np.float32)
    hist_cmap = ListedColormap(["#7a1414"])
    hist_cmap.set_bad(alpha=0)
    ax.pcolormesh(
        lon, lat, np.ma.masked_invalid(hist_layer),
        cmap=hist_cmap, vmin=0.5, vmax=1.5,
        transform=ccrs.PlateCarree(),
        shading="nearest", zorder=2, rasterized=True,
    )

    # Layer 2: continuous breach-year gradient for 21st-century cells.
    # The future-breach class is only ~1.7% of aquitard-eligible cells
    # (~189 of 10,857), so a 0.5 deg pcolormesh is invisible at world
    # scale.  We render those cells as scatter markers at cell centroids
    # with a moderate marker size (~14 pt^2) so the plasma_r year
    # gradient is actually legible against the dark-red majority overlay.
    fut_idx = np.where(future_m)
    fut_lats = lat[fut_idx[0]]
    fut_lons = lon[fut_idx[1]]
    fut_years = fb[fut_idx]
    fut_cmap = plt.get_cmap("plasma_r")
    pcm = ax.scatter(
        fut_lons, fut_lats, c=fut_years, cmap=fut_cmap,
        vmin=2015, vmax=2100, s=14, marker="s",
        edgecolor="0.15", linewidth=0.15,
        transform=ccrs.PlateCarree(), zorder=4,
    )

    _finish_map(ax)

    # Legend for the dark-red majority overlay placed BELOW the map in
    # figure-level coordinates so it does not sit over Antarctic /
    # Pacific land or ocean inside the axes.  The plasma_r year gradient
    # is fully described by the colorbar in the dedicated cbar slot.
    legend_handles = [
        Patch(facecolor="#7a1414", edgecolor="#333", linewidth=0.3,
              label=r"Already breached ($\leq$2014)"),
    ]
    ax.legend(
        handles=legend_handles, loc="upper left",
        bbox_to_anchor=(0.0, -0.05), fontsize=7.0,
        frameon=False, handlelength=1.0, handleheight=0.9,
        borderaxespad=0.0,
    )

    # Continuous-year colorbar in the dedicated cax row beneath the map.
    cbar = plt.colorbar(pcm, cax=cax, orientation="horizontal",
                        extend="neither")
    cbar.set_label("Year of first breach (21st-century cells)",
                   fontsize=8.5)
    cbar.ax.tick_params(labelsize=7.5, pad=1.5)
    cbar.set_ticks([2020, 2040, 2060, 2080, 2100])


# ---------------------------------------------------------------------------
# Panel B — Avoidable loss with SSP envelope
# ---------------------------------------------------------------------------
def _panel_B(ax):
    # (i) SSP envelopes from the main projection: BAU across SSP1-2.6 ...
    #     SSP5-8.5, reported per GHM to show the structural bracket.
    #     WaterGAP2-2e as the tight near-flat envelope (committed-dominated);
    #     CWatM as the wider scenario-sensitive envelope (dashed outline).
    def _env(csv_path: Path):
        df = pd.read_csv(csv_path)
        piv = (df.groupby(["ssp", "year"])["calibrated_loss_km3_yr"]
                 .mean().reset_index()
                 .pivot(index="year", columns="ssp",
                        values="calibrated_loss_km3_yr"))
        return piv.index.to_numpy(), piv.min(axis=1).values, piv.max(axis=1).values

    y_env_w, lo_w, hi_w = _env(SSP_ANNUAL_CSV)
    ax.fill_between(
        y_env_w, lo_w, hi_w,
        color="#cfcfcf", alpha=0.55,
        label="BAU SSP1-2.6 – SSP5-8.5 envelope (WaterGAP2-2e)",
        zorder=1,
    )
    if SSP_ANNUAL_CSV_CWATM.exists():
        y_env_c, lo_c, hi_c = _env(SSP_ANNUAL_CSV_CWATM)
        ax.fill_between(
            y_env_c, lo_c, hi_c,
            facecolor="none", edgecolor="#7c3a2f", linewidth=0.9,
            linestyle="--", alpha=0.9,
            label="BAU SSP1-2.6 – SSP5-8.5 envelope (CWatM)",
            zorder=1,
        )
    # H08 envelope (3rd GHM) is shown in the supplementary 3-GHM-bracket
    # figure rather than here: H08's smaller groundwater reservoir forces
    # a much larger calibration alpha and would dominate the panel's
    # vertical scale without adding to the main-text pumping-reduction
    # narrative.
    years_env = y_env_w

    # (ii) Scenario curves on SSP3-7.0 baseline.
    df = pd.read_csv(PUMP_CSV)
    agg = (df.groupby(["scenario", "year"])["calibrated_loss_km3_yr"]
             .mean().reset_index())
    for scen in ["BAU", "slow", "fast", "halt"]:
        sub = agg[agg["scenario"] == scen].sort_values("year")
        ax.plot(
            sub["year"], sub["calibrated_loss_km3_yr"],
            color=SCENARIO_COLOUR[scen],
            lw=2.2, label=SCENARIO_LABEL[scen], zorder=3,
        )

    halt = agg[agg["scenario"] == "halt"].sort_values("year")
    ax.fill_between(
        halt["year"], 0.0, halt["calibrated_loss_km3_yr"],
        color="#333333", alpha=0.10, zorder=0,
        label="committed baseline (= halt)",
    )

    # xlabel (year) omitted - the ticks 2020..2100 make it obvious, and
    # keeping it creates overlap with the legend row below in a 2x2 page
    # layout.  Described in caption.
    ax.set_ylabel(r"Global annual storage loss (km$^3$ yr$^{-1}$)", fontsize=9.5)
    # x-start at 2014 = end of the hindcast / start of the ISIMIP3b SSP branch,
    # giving 1-year of pre-SSP context before the curves fork at 2015 and the
    # pumping-reduction pathways kick in at 2025 (dashed vline).
    ax.set_xlim(2014, 2100)
    # Y-limit chosen so the CWatM SSP-max envelope (peaks ~115 km^3/yr under
    # SSP3-7.0 around 2060-2080) is fully contained.
    ax.set_ylim(0, 130)
    ax.axvline(2025, color="grey", lw=0.8, ls="--", alpha=0.6)
    ax.grid(True, alpha=0.25)
    # Legend is placed by the caller in figure coordinates so its location
    # is decoupled from the axes geometry (avoids bleeding into Panel C).


# ---------------------------------------------------------------------------
# Panel C — Exposure map + top-10 bars
# ---------------------------------------------------------------------------
def _panel_C_map(ax, cax):
    # Background: committed cumulative compaction under SSP3-7.0 by 2100,
    # read from band 4 of the exposure raster and aggregated by MAX pooling
    # (not sum) so the peak-compaction signal survives the 10x decimation.
    with rasterio.open(EXP_TIF) as src:
        comp = src.read(4)
        nd = src.nodata
        transform = src.transform
    comp = np.where(comp == nd, np.nan, comp).astype(np.float32)
    # Max-pool by 10x for display
    H, W = comp.shape
    Hb = (H // 10) * 10
    Wb = (W // 10) * 10
    comp = comp[:Hb, :Wb]
    comp_ds = np.nanmax(
        comp.reshape(Hb // 10, 10, Wb // 10, 10), axis=(1, 3)
    )
    Hd, Wd = comp_ds.shape
    # Lat/lon edges derived from the actual raster transform so the
    # plotted extent matches the data footprint (the 2 km raster ends
    # at ~60 S; a full -90..+90 linspace would shift land into ocean).
    dx = abs(transform.a)
    dy = abs(transform.e)
    top = transform.f
    left = transform.c
    lat = top - np.arange(Hd + 1) * dy * 10
    lon = left + np.arange(Wd + 1) * dx * 10
    comp_plot = np.where(comp_ds > 0.001, comp_ds, np.nan).astype(np.float32)
    finite = comp_plot[np.isfinite(comp_plot)]
    vmax = float(np.percentile(finite, 99.0)) if finite.size else 1.0
    vmin = 0.01  # 1 cm cumulative — below this is not meaningful compaction

    _base_features(ax)
    pcm = ax.pcolormesh(
        lon, lat, comp_plot,
        cmap="cividis_r",
        norm=LogNorm(vmin=vmin, vmax=max(vmax, vmin * 10)),
        transform=ccrs.PlateCarree(),
        shading="nearest", zorder=2, rasterized=True,
    )

    # Overlay: exposed power plants and exposed dams (points).
    import pandas as _pd
    gppd_path = Path(os.environ.get("MR_GWASSER_DATA", "./data")) \
        / "infrastructure" / "gppd" / "global_power_plant_database.csv"
    if gppd_path.exists():
        gppd = _pd.read_csv(gppd_path, low_memory=False)
        # Sample compaction at plant locations by re-reading full-res band.
        with rasterio.open(EXP_TIF) as src:
            full = src.read(4)
            fnd = src.nodata
            transform = src.transform
        full = np.where(full == fnd, np.nan, full).astype(np.float32)
        inv = ~transform
        cc, rr = inv * (gppd["longitude"].to_numpy(), gppd["latitude"].to_numpy())
        cc = np.floor(cc).astype(int)
        rr = np.floor(rr).astype(int)
        valid = (rr >= 0) & (rr < full.shape[0]) & (cc >= 0) & (cc < full.shape[1])
        comp_val = np.full(len(gppd), np.nan, dtype=np.float32)
        comp_val[valid] = full[rr[valid], cc[valid]]
        exp_mask = np.isfinite(comp_val) & (comp_val >= 0.5)
        ax.scatter(
            gppd["longitude"].to_numpy()[exp_mask],
            gppd["latitude"].to_numpy()[exp_mask],
            c="#1f2d5a", s=8, marker="o", alpha=0.85,
            edgecolors="white", linewidths=0.25,
            transform=ccrs.PlateCarree(), zorder=5,
            label="exposed power plants", rasterized=True,
        )

    _finish_map(ax)

    cbar = plt.colorbar(pcm, cax=cax, orientation="horizontal", extend="both")
    cbar.set_label(
        "Cumulative committed compaction by 2100 (m), SSP3-7.0", fontsize=9
    )
    cbar.ax.tick_params(labelsize=8)

    # Exposed-power-plant markers are described in the figure caption
    # rather than labelled in the axes, to keep Panel C colorbar clean.


def _panel_C_bars(ax):
    # Top-10 countries ranked by total replacement asset value at risk
    # (power plants + dams) inside the >=0.5 m committed-compaction
    # footprint.  Power-plant value = capacity_mw_exposed x 1.5 M USD/MW
    # (global-mix overnight capital cost).  Dam value uses the 7.5 M
    # USD/dam midpoint; the 5-10 M range is reported in the caption.
    df = pd.read_csv(EXP_CSV)
    df = (
        df.sort_values("total_asset_usd_b_mid", ascending=False)
          .head(10).reset_index(drop=True)
    )
    names = df["country"].astype(str).tolist()

    ypos = np.arange(len(df))
    ax.barh(
        ypos, df["power_plant_usd_b"].values,
        color="#1f77b4",
        label="power plants (capacity × 1.5 M USD/MW)",
        zorder=3,
    )
    ax.barh(
        ypos, df["dams_usd_b_mid"].values,
        left=df["power_plant_usd_b"].values,
        color="#2ca02c",
        label="dams / reservoirs (∼7.5 M USD each)",
        zorder=3,
    )
    ax.set_yticks(ypos)
    _ABBR = {
        "United States of America": "United States",
        "United Arab Emirates": "UAE",
    }
    labels = [_ABBR.get(n, n) for n in names]
    labels = [n if len(n) <= 24 else n[:22] + "." for n in labels]
    ax.set_yticklabels(labels, fontsize=8.5)
    ax.invert_yaxis()
    ax.set_xlabel("Asset value at risk (USD billions)", fontsize=8.5)
    ax.tick_params(axis="x", labelsize=8)
    ax.grid(True, alpha=0.25, axis="x")
    # Per-country total label at the right end of each bar.
    for i, total in enumerate(df["total_asset_usd_b_mid"].values):
        ax.text(total + 1.2, i, f"${total:.0f} B",
                va="center", ha="left", fontsize=7.5)
    # Legend placed by the caller in figure coordinates (see main()).
    for spine in ax.spines.values():
        spine.set_edgecolor("#aaa")


# ---------------------------------------------------------------------------
# Assembly
# ---------------------------------------------------------------------------
def main() -> None:
    # 2x2 quadrant layout that fits on a single journal page
    # (9.5 x 8.2 inches; at width=\textwidth in the tex, renders
    # ~5.6 inches tall which leaves room for the caption).
    #  top-left  = A (TIC map)              top-right = B (line plot)
    #  bot-left  = C (compaction map)       bot-right = D (top-10 bars)
    # Rows 1 and 4 are widened so the B/D legend (sitting in col 1 of
    # those rows) has clearance below Panel B/D's x-axis label.  The
    # legend is placed in the LOWER half of the row, so it never rises
    # into the xlabel band at the top of the row.
    fig = plt.figure(figsize=(9.5, 9.6))
    gs = fig.add_gridspec(
        nrows=6, ncols=2,
        height_ratios=[
            1.00,   # 0  A map              | B line
            0.36,   # 1  A cbar (upper)     | B legend (lower) — taller for 2-GHM legend
            0.18,   # 2  spacer (widened so panel D's overlay label has clearance from B's legend)
            1.00,   # 3  C map              | D bars
            0.30,   # 4  C cbar (upper)     | D legend (lower) — taller for 2-line legend
            0.04,   # 5  bottom pad
        ],
        width_ratios=[1.0, 1.0],
        left=0.07, right=0.97, top=0.96, bottom=0.04,
        hspace=0.05, wspace=0.28,
    )
    ax_a = fig.add_subplot(gs[0, 0], projection=ccrs.Robinson())
    cax_a = fig.add_subplot(gs[1, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[3, 0], projection=ccrs.Robinson())
    cax_c = fig.add_subplot(gs[4, 0])
    ax_d = fig.add_subplot(gs[3, 1])

    # Shrink the colorbars to the UPPER 50% of their row so the
    # remaining 50% below is free for B/D xlabels to breathe without
    # overlapping anything in col 0.
    for cax in (cax_a, cax_c):
        pos = cax.get_position()
        cax.set_position([pos.x0 + 0.02, pos.y0 + pos.height * 0.55,
                          pos.width - 0.04, pos.height * 0.30])

    _panel_A(ax_a, cax_a)
    _panel_B(ax_b)
    _panel_C_map(ax_c, cax_c)
    _panel_C_bars(ax_d)

    # Panel labels (a)-(d) in figure coordinates so they render in the raw
    # PNG preview too.  The tex overpic block carries duplicate labels via
    # Panel labels are rendered by the LaTeX overpic + \panellab macro at
    # compile time so they share the manuscript-wide rendering convention
    # (lowercase a/b/c/d, sans-serif bold, top-left).  No baked-in labels.

    # B and D legends placed in the LOWER 40% of their row so they
    # never collide with the xlabel at the top of the row (the row is
    # shared: xlabel sits just below the axes; legend sits below xlabel).
    leg_b_pos = gs[1, 1].get_position(fig)
    leg_d_pos = gs[4, 1].get_position(fig)

    # Place legends near the BOTTOM of their respective row, not the middle,
    # so there's a clear vertical gap between the panel's x-tick labels at
    # the top of the legend row and the legend handles themselves.
    handles_b, labels_b = ax_b.get_legend_handles_labels()
    fig.legend(
        handles_b, labels_b,
        loc="lower center",
        bbox_to_anchor=(
            leg_b_pos.x0 + leg_b_pos.width / 2.0,
            leg_b_pos.y0 - 0.008,   # sit just below the row to clear xticks
        ),
        bbox_transform=fig.transFigure,
        frameon=False, fontsize=6.5, ncol=3,
        handlelength=1.6, columnspacing=0.8, labelspacing=0.35,
    )
    handles_d, labels_d = ax_d.get_legend_handles_labels()
    fig.legend(
        handles_d, labels_d,
        loc="lower center",
        bbox_to_anchor=(
            leg_d_pos.x0 + leg_d_pos.width / 2.0,
            leg_d_pos.y0 - 0.008,
        ),
        bbox_transform=fig.transFigure,
        frameon=False, fontsize=7.0, ncol=2,
        labelspacing=0.35,
    )

    for ext in ("png", "pdf", "svg"):
        out = FIG_DIR / f"Fig11_policy_triptych.{ext}"
        fig.savefig(out, dpi=220 if ext == "png" else None,
                    bbox_inches="tight")
        print(f"  wrote {out}")
    plt.close(fig)


if __name__ == "__main__":
    main()
