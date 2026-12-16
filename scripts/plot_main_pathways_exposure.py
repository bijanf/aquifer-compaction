"""Main Figure 3: (a) annual loss of storage capacity under four pumping pathways, (b) modelled cumulative inelastic
compaction by 2100 with exposed power plants, (c) replacement value of exposed power plants and dams by country.

Data: data/analysis/pathway_annual_series.csv (pathway_annual_series.py); 2 km raster ensemble_cum_2100_ssp370_2km_global_alpha9.tif
(the true global-factor field, see exposure_provenance.json), GPPD power plants and HydroLAKES dams (exposure_lib.py).
Run: python plot_main_pathways_exposure.py [--recompute]
Output: figures/Fig3_pathways_exposure.{pdf,png}; data/analysis/main_exposure_*.{npz,csv,json}
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LogNorm  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

import figure_style_supplement as fs  # noqa: E402

OUTDIR = fs.DATA
FIGOUT = fs.FIGDIR
BASE = "ensemble_cum_2100_ssp370_2km_global_alpha9.tif"
BLOCK = 10
THR = 0.5
USD_MW, USD_DAM = 1.5e6, 7.5e6
SIZE = (183.0, 242.0)  # mm
PATH_STYLE = {
    "BAU": ("-", "Business as usual"),
    "slow": ("--", "Reduction of drawdown by 1 % per year"),
    "fast": (":", "Reduction of drawdown by 2 % per year"),
    "halt": ("-.", "Immediate halt"),
}
PLANT_COL, DAM_COL = "#1b3a6b", "#e69f00"
RING = "#d6006e"
NAME_FIX = {
    "United States of America": "United States",
    "United Arab Emirates": "United Arab Emirates",
    "Korea, Republic of": "South Korea",
    "Republic of Korea": "South Korea",
    "South Korea": "South Korea",
    "Russian Federation": "Russia",
    "Iran (Islamic Republic of)": "Iran",
    "Viet Nam": "Vietnam",
}


def compute() -> None:
    import exposure_lib as xl

    comp = xl.read_masked(xl.PHYS_SSP / BASE)
    _, tr, _ = xl.grid_of(xl.PHYS_SSP / BASE)
    h, w = comp.shape
    big = (
        np.where(np.isfinite(comp), comp, -1.0)
        .reshape(h // BLOCK, BLOCK, w // BLOCK, BLOCK)
        .max(axis=(1, 3))
    )
    big = np.where(big < 0, np.nan, big).astype(np.float32)
    plants, dams = xl.load_plants(), xl.load_dams()
    plants["comp"] = xl.sample(comp, tr, plants["longitude"], plants["latitude"])
    dams["comp"] = xl.sample(comp, tr, dams["Pour_long"], dams["Pour_lat"])
    pe = plants[np.isfinite(plants.comp) & (plants.comp >= THR)].copy()
    de = dams[np.isfinite(dams.comp) & (dams.comp >= THR)].copy()
    np.savez_compressed(
        OUTDIR / "main_exposure_blockmax.npz",
        blockmax=big,
        lon0=tr.c,
        lat0=tr.f,
        step=abs(tr.a) * BLOCK,
    )
    pe[["longitude", "latitude", "capacity_mw", "country_long", "comp"]].to_csv(
        OUTDIR / "main_exposure_plants.csv", index=False
    )
    pc = (
        pe.assign(country=pe.country_long.str.strip())
        .groupby("country")
        .agg(plants=("capacity_mw", "size"), capacity_mw=("capacity_mw", "sum"))
    )
    dc = de.assign(country=de.Country.str.strip()).groupby("country").size().rename("dams")
    t = pd.concat([pc, dc], axis=1).fillna(0)
    t.index = [NAME_FIX.get(i, i) for i in t.index]
    t = t.groupby(level=0).sum()
    t["plants_usd_b"] = t.capacity_mw * USD_MW / 1e9
    t["dams_usd_b"] = t.dams * USD_DAM / 1e9
    t["total_usd_b"] = t.plants_usd_b + t.dams_usd_b
    t = t.sort_values("total_usd_b", ascending=False)
    t.to_csv(OUTDIR / "main_exposure_countries.csv", index_label="country")
    tot = {
        "plants": int(len(pe)),
        "capacity_gw": float(pe.capacity_mw.sum() / 1e3),
        "dams": int(len(de)),
        "cells_2km_ge_0.5m": int((comp >= THR).sum()),
        "max_m": float(np.nanmax(comp)),
        "n_countries": int(len(t)),
        "total_plants_usd_b": float(t.plants_usd_b.sum()),
        "total_dams_usd_b": float(t.dams_usd_b.sum()),
    }
    (OUTDIR / "main_exposure_totals.json").write_text(json.dumps(tot, indent=1))
    print(tot)


def panel_a(ax, model, ymax, first):
    d = pd.read_csv(OUTDIR / "pathway_annual_series.csv")
    for pth, (ls, _) in PATH_STYLE.items():
        g = d[(d.model == model) & (d.pathway == pth) & (d.year >= 2015)].sort_values("year")
        ax.plot(
            g.year,
            g.mean_km3_yr,
            ls=ls,
            color=fs.MODEL_COLOUR[model],
            lw=1.3 if model == "watergap" else 0.9,
            solid_capstyle="butt",
            zorder=3,
        )
    ax.axvline(2025, color="#7F7F7F", lw=0.5, zorder=1)
    ax.set_xlim(2015, 2100)
    ax.set_ylim(0, ymax)
    ax.set_xticks([2020, 2040, 2060, 2080, 2100])
    ax.set_xlabel("Year")
    ax.set_ylabel("Annual loss of storage capacity\n(km$^3$ per year)")
    ax.grid(True, lw=0.3, color="#E6E6E6", zorder=0)
    ax.set_axisbelow(True)


def path_legend_items():
    handles = [Line2D([], [], color="black", ls=ls, lw=1.0) for ls, _ in PATH_STYLE.values()]
    labels = [lab for _, lab in PATH_STYLE.values()]
    return handles + [Line2D([], [], color="#7F7F7F", lw=0.5)], labels + [
        "Start of reduction (2025)"
    ]


def load_countries():
    t = pd.read_csv(OUTDIR / "main_exposure_countries.csv")
    return t.sort_values("plants_usd_b", ascending=False).head(10)


def panel_c(ax):
    t = load_countries()
    y = np.arange(len(t))
    ax.barh(y, t.plants_usd_b, color=PLANT_COL, edgecolor=PLANT_COL, lw=0.3, height=0.7, zorder=3)
    ax.set_yticks(y)
    ax.set_yticklabels(t.country)
    ax.invert_yaxis()
    ax.set_xlabel("Replacement value of exposed power plants (billion USD)")
    xm = float(t.plants_usd_b.max())
    ax.set_xlim(0, xm * 1.15)
    for yi, v in zip(y, t.plants_usd_b):
        ax.text(v + xm * 0.015, yi, f"{v:.0f}", va="center", ha="left", fontsize=6)
    ax.grid(True, axis="x", lw=0.3, color="#E6E6E6", zorder=0)
    ax.set_axisbelow(True)
    ax.tick_params(axis="y", length=0)


def framed_legend(fig, box_mm, handles, labels, title=None, ncol=1, **kw):
    """Legend inside its own empty axes (box in mm) so that it has a fixed, opaque, framed space."""
    W, H = SIZE
    l, b, w, h = box_mm
    lax = fig.add_axes([l / W, b / H, w / W, h / H])
    lax.set_xticks([])
    lax.set_yticks([])
    for s in lax.spines.values():
        s.set_visible(True)
        s.set_linewidth(0.5)
        s.set_edgecolor("#BBBBBB")
    lax.set_facecolor("white")
    lax.legend(
        handles,
        labels,
        loc="center",
        ncol=ncol,
        frameon=False,
        title=title,
        borderaxespad=0.2,
        **kw,
    )
    return lax


def main() -> None:
    import cartopy.crs as ccrs
    import cartopy.feature as cfeature

    fs.setup()
    if "--recompute" in sys.argv or not (OUTDIR / "main_exposure_blockmax.npz").exists():
        compute()
    fig = plt.figure(figsize=(SIZE[0] * fs.MM, SIZE[1] * fs.MM))
    W, H = SIZE

    def y(top, h):
        return H - top - h

    a_top, a_h = 11.0, 38.0
    ax_a = fs.axmm(fig, SIZE, (17, y(a_top, a_h), 68, a_h))
    ax_b = fs.axmm(fig, SIZE, (108, y(a_top, a_h), 68, a_h))
    panel_a(ax_a, "watergap", 28, True)
    panel_a(ax_b, "cwatm", 125, False)
    hp, lp = path_legend_items()
    fig.legend(
        hp,
        lp,
        loc="center",
        bbox_to_anchor=(0.5, (H - 70.0) / H),
        ncol=3,
        frameon=True,
        fontsize=6,
        labelspacing=0.5,
        handlelength=2.6,
        columnspacing=2.0,
        borderpad=0.6,
    )
    # map
    m_top, m_h = 88.0, 76.0
    ax_m = fs.axmm(fig, SIZE, (3, y(m_top, m_h), 177, m_h), projection=ccrs.Robinson())
    z = np.load(OUTDIR / "main_exposure_blockmax.npz")
    bm = z["blockmax"]
    step = float(z["step"])
    lon = float(z["lon0"]) + np.arange(bm.shape[1] + 1) * step
    lat = float(z["lat0"]) - np.arange(bm.shape[0] + 1) * step
    ax_m.set_extent([-180, 180, -60, 85], crs=ccrs.PlateCarree())
    ax_m.add_feature(cfeature.LAND, facecolor="#E6E6E6", edgecolor="none", zorder=0)
    plot = np.where(bm >= 0.01, bm, np.nan)
    norm = LogNorm(vmin=0.01, vmax=30.0)
    pcm = ax_m.pcolormesh(
        lon,
        lat,
        plot,
        cmap="YlGnBu",
        norm=norm,
        transform=ccrs.PlateCarree(),
        shading="flat",
        zorder=2,
        rasterized=True,
    )
    ax_m.add_feature(cfeature.COASTLINE, linewidth=0.3, edgecolor="#555555", zorder=3)
    pl = pd.read_csv(OUTDIR / "main_exposure_plants.csv")
    ax_m.scatter(
        pl.longitude,
        pl.latitude,
        s=5,
        facecolor="none",
        edgecolor=RING,
        linewidths=0.4,
        alpha=0.65,
        transform=ccrs.PlateCarree(),
        zorder=5,
        rasterized=True,
    )
    ax_m.spines["geo"].set_visible(False)
    cb_top, cb_h = 168.0, 3.2
    cax = fs.axmm(fig, SIZE, (12, y(cb_top, cb_h), 78, cb_h))
    cb = fig.colorbar(pcm, cax=cax, orientation="horizontal", extend="both")
    cb.set_ticks([0.01, 0.1, 1, 10])
    cb.set_ticklabels(["0.01", "0.1", "1", "10"])
    cb.set_label(
        "Modelled cumulative inelastic compaction by 2100 (m),\nmaximum per 0.2 degree block"
    )
    cb.outline.set_linewidth(0.5)
    hb = [
        Line2D(
            [],
            [],
            marker="o",
            ls="none",
            markerfacecolor="none",
            markeredgecolor=RING,
            markersize=2.25,
            markeredgewidth=0.4,
            alpha=0.65,
        ),
        Patch(facecolor="#E6E6E6", edgecolor="#BBBBBB", lw=0.4),
    ]
    lb = [
        "Power plant in a pixel with at least 0.5 m",
        "Land without modelled compaction of 0.01 m or more",
    ]
    fig.legend(
        hb,
        lb,
        loc="center left",
        bbox_to_anchor=(108 / W, (y(cb_top, cb_h) + cb_h / 2 - 4) / H),
        frameon=True,
        fontsize=6,
        labelspacing=0.5,
        borderpad=0.6,
    )
    d_top, d_h = 197.0, 30.0
    ax_d = fs.axmm(fig, SIZE, (36, y(d_top, d_h), 130, d_h))
    panel_c(ax_d)

    # panel letters, each above its panel; model names beside the letters
    def lab(letter, x, top, name=None):
        fig.text(x / W, 1 - top / H, letter, fontsize=8, fontweight="bold", ha="left", va="top")
        if name:
            fig.text((x + 5.0) / W, 1 - (top + 0.4) / H, name, fontsize=6.5, ha="left", va="top")

    lab("a", 1.0, 2.5, "WaterGAP2-2e")
    lab("b", 92.0, 2.5, "CWatM")
    lab("c", 1.0, 80.0)
    lab("d", 1.0, 186.0)
    FIGOUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGOUT / "Fig3_pathways_exposure.pdf")
    fig.savefig(FIGOUT / "Fig3_pathways_exposure.png", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    main()
