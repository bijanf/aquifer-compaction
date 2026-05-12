"""Main-text figure: policy + exposure.

Four-panel composite that replaces the previous policy triptych:

(a) Time to Irreversible Compaction (TIC): per 0.5 deg cell the year at
    which the lumped Terzaghi model first accumulates permanent inelastic
    compaction; multi-SSP median envelope.  Already-breached cells (<=2014)
    drawn as a dark-red overlay; 21st-century deadline cells rendered with
    a continuous plasma_r year gradient.

(b) Avoidable vs unavoidable storage loss: annual global storage-loss rate
    2014-2100 under four pumping pathways (BAU, 1 %/yr, 2 %/yr, immediate
    halt) on the SSP3-7.0 baseline; SSP envelope (WaterGAP2-2e) shaded
    behind plus CWatM envelope outline.

(c) Country-level breached asset value (USD billions) from the regional-
    alpha-calibrated breach mask intersected with GHS-POP 2020 and IMF
    national physical-capital-per-capita.  Robinson, log-quantile bins.

(d) Top-15 countries by breached asset value (USD billions, log x).

Panels c, d previously sat as an Extended Data figure
(FigED_asset_value_at_risk); they are promoted to main-text here.  The
old triptych panels c, d (cumulative-compaction map + top-10 infrastructure
replacement value) are relocated to a new ED figure (extdata:infra_exposure;
scripts/plot_infra_exposure.py).
"""
from __future__ import annotations

from pathlib import Path

import cartopy.crs as ccrs
import cartopy.feature as cfeature
import cartopy.io.shapereader as shpreader
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.cm import ScalarMappable
from matplotlib.patches import Patch
import numpy as np
import pandas as pd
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
SSP_ANNUAL_CSV = REPO / "model_output" / "physics" / "ssp" / "ssp_annual_loss_km3.csv"
SSP_ANNUAL_CSV_CWATM = REPO / "model_output" / "physics" / "ssp_cwatm" / "ssp_annual_loss_km3.csv"
ASSET_CSV = REPO / "model_output" / "asset_value" / "asset_value_at_risk_country.csv"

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


def _base_features(ax):
    ax.add_feature(cfeature.OCEAN, facecolor="#eaf2f8", zorder=0)
    ax.add_feature(cfeature.LAND, facecolor="#f4f1ea", zorder=0)


def _finish_map(ax):
    ax.add_feature(cfeature.COASTLINE, linewidth=0.3, edgecolor="#444")
    ax.add_feature(cfeature.BORDERS, linewidth=0.15, edgecolor="#888")
    ax.set_global()
    ax.spines["geo"].set_edgecolor("#aaa")


# ---------------------------------------------------------------------------
# Panel a — TIC
# ---------------------------------------------------------------------------
def _panel_a(ax, cax):
    ds = xr.open_dataset(TIC_NC)
    fb = ds["first_breach_year"].sel(ssp="median_envelope").values.astype(np.float32)
    cat = ds["category"].sel(ssp="median_envelope").values
    ds.close()

    lat = np.linspace(90.0, -90.0, 361)
    lon = np.linspace(-180.0, 180.0, 721)

    _base_features(ax)

    hist_m = cat == 0
    hist_layer = np.where(hist_m, 1.0, np.nan).astype(np.float32)
    hist_cmap = ListedColormap(["#7a1414"])
    hist_cmap.set_bad(alpha=0)
    ax.pcolormesh(
        lon, lat, np.ma.masked_invalid(hist_layer),
        cmap=hist_cmap, vmin=0.5, vmax=1.5,
        transform=ccrs.PlateCarree(),
        shading="nearest", zorder=2, rasterized=True,
    )

    future_m = cat == 1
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

    cbar = plt.colorbar(pcm, cax=cax, orientation="horizontal",
                        extend="neither")
    cbar.set_label("Year of first breach (21st-century cells)",
                   fontsize=8.5)
    cbar.ax.tick_params(labelsize=7.5, pad=1.5)
    cbar.set_ticks([2020, 2040, 2060, 2080, 2100])


# ---------------------------------------------------------------------------
# Panel b — Avoidable loss
# ---------------------------------------------------------------------------
def _panel_b(ax):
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
        label="BAU SSP1-2.6 - SSP5-8.5 envelope (WaterGAP2-2e)",
        zorder=1,
    )
    if SSP_ANNUAL_CSV_CWATM.exists():
        y_env_c, lo_c, hi_c = _env(SSP_ANNUAL_CSV_CWATM)
        ax.fill_between(
            y_env_c, lo_c, hi_c,
            facecolor="none", edgecolor="#7c3a2f", linewidth=0.9,
            linestyle="--", alpha=0.9,
            label="BAU SSP1-2.6 - SSP5-8.5 envelope (CWatM)",
            zorder=1,
        )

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

    ax.set_ylabel(r"Global annual storage loss (km$^3$ yr$^{-1}$)", fontsize=9.5)
    ax.set_xlim(2014, 2100)
    ax.set_ylim(0, 130)
    ax.axvline(2025, color="grey", lw=0.8, ls="--", alpha=0.6)
    ax.grid(True, alpha=0.25)


# ---------------------------------------------------------------------------
# Panel c — Country choropleth of breached asset value
# ---------------------------------------------------------------------------
def _panel_c(ax, cax):
    df = pd.read_csv(ASSET_CSV)
    name_to_value = dict(zip(df["country"], df["breached_asset_usd_b"]))

    _base_features(ax)

    bounds = [0.1, 1.0, 10.0, 100.0, 1_000.0, 10_000.0, 100_000.0]
    cmap = plt.get_cmap("YlOrRd")
    cmap.set_bad("#f4f1ea")
    norm = BoundaryNorm(bounds, ncolors=cmap.N, extend="max")

    shp = shpreader.natural_earth(
        resolution="110m", category="cultural", name="admin_0_countries"
    )
    for rec in shpreader.Reader(shp).records():
        attrs = rec.attributes
        name = (attrs.get("NAME_LONG") or attrs.get("NAME")
                or attrs.get("ADMIN"))
        if name is None:
            continue
        v = name_to_value.get(name)
        if v is None or v <= 0:
            continue
        ax.add_geometries(
            [rec.geometry], crs=ccrs.PlateCarree(),
            facecolor=cmap(norm(v)), edgecolor="#888888",
            linewidth=0.2, zorder=3,
        )

    _finish_map(ax)

    sm = ScalarMappable(cmap=cmap, norm=norm)
    cb = plt.colorbar(sm, cax=cax, orientation="horizontal", extend="max")
    cb.set_label(r"Breached asset value (USD billions, log-quantile bins)",
                 fontsize=8.5, labelpad=2)
    cb.ax.tick_params(labelsize=7.5, length=3, width=0.5,
                      direction="out", pad=2)
    cb.outline.set_linewidth(0.5)


# ---------------------------------------------------------------------------
# Panel d — Top-15 countries by breached asset value
# ---------------------------------------------------------------------------
def _panel_d(ax):
    df = pd.read_csv(ASSET_CSV)
    top15 = (df.sort_values("breached_asset_usd_b", ascending=False)
               .head(15).iloc[::-1])
    y = np.arange(len(top15))
    ax.barh(y, top15["breached_asset_usd_b"].values,
            color="#a86a3e", edgecolor="none")
    ax.set_yticks(y)
    ax.set_yticklabels(top15["country"].tolist(), fontsize=8)
    ax.set_xlabel(r"Breached asset value (USD billions)", fontsize=9)
    ax.set_xscale("log")
    ax.tick_params(axis="x", labelsize=8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, alpha=0.25, axis="x")


# ---------------------------------------------------------------------------
# Assembly
# ---------------------------------------------------------------------------
def main() -> None:
    fig = plt.figure(figsize=(9.5, 9.6))
    gs = fig.add_gridspec(
        nrows=6, ncols=2,
        height_ratios=[
            1.00,  # 0  a (map)  | b (line)
            0.32,  # 1  cbar_a   | legend_b
            0.18,  # 2  spacer
            1.00,  # 3  c (map)  | d (bar)
            0.22,  # 4  cbar_c   | (free)
            0.04,  # 5  pad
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

    for cax in (cax_a, cax_c):
        pos = cax.get_position()
        cax.set_position([pos.x0 + 0.02, pos.y0 + pos.height * 0.50,
                          pos.width - 0.04, pos.height * 0.30])

    _panel_a(ax_a, cax_a)
    _panel_b(ax_b)
    _panel_c(ax_c, cax_c)
    _panel_d(ax_d)

    leg_b_pos = gs[1, 1].get_position(fig)
    handles_b, labels_b = ax_b.get_legend_handles_labels()
    fig.legend(
        handles_b, labels_b,
        loc="lower center",
        bbox_to_anchor=(
            leg_b_pos.x0 + leg_b_pos.width / 2.0,
            leg_b_pos.y0 - 0.008,
        ),
        bbox_transform=fig.transFigure,
        frameon=False, fontsize=6.5, ncol=3,
        handlelength=1.6, columnspacing=0.8, labelspacing=0.35,
    )

    for ext in ("png", "pdf"):
        out = FIG_DIR / f"Fig11_policy_and_exposure.{ext}"
        fig.savefig(out, dpi=220 if ext == "png" else None,
                    bbox_inches="tight")
        print(f"  wrote {out}")
    plt.close(fig)


if __name__ == "__main__":
    main()
