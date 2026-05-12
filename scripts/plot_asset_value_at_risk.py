"""ED figure: country-level asset value at risk from regional-alpha breach.

Two-panel layout.

Panel a: country choropleth on Robinson, joining
breached_asset_usd_b to Natural Earth 110m polygons.  Quantile-binned
colour scale (six bins) so the heavy-tailed distribution is
distinguishable across countries.  Horizontal inset colorbar below the
map per the project figure-layout rule.

Panel b: horizontal bar of top-15 countries by breached_asset_usd_b
(USD billions).

Output: figures/nat_commun/FigED_asset_value_at_risk.{pdf,png}
"""
from __future__ import annotations

from pathlib import Path

import cartopy.crs as ccrs
import cartopy.feature as cfeature
import cartopy.io.shapereader as shpreader
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm
from matplotlib.cm import ScalarMappable
import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
CSV = REPO / "model_output" / "asset_value" / "asset_value_at_risk_country.csv"
OUT_DIR = REPO / "figures" / "nat_commun"
OUT_DIR.mkdir(parents=True, exist_ok=True)

try:
    from scripts.figure_style import apply_nature_rcparams
    apply_nature_rcparams()
except Exception:
    pass


def main() -> None:
    df = pd.read_csv(CSV)
    name_to_value = dict(zip(df["country"], df["breached_asset_usd_b"]))

    fig = plt.figure(figsize=(8.8, 8.8))
    gs = fig.add_gridspec(
        3, 1, height_ratios=[1.05, 0.04, 1.0], hspace=0.35,
        left=0.06, right=0.96, top=0.97, bottom=0.06,
    )

    ax_map = fig.add_subplot(gs[0, 0], projection=ccrs.Robinson())
    ax_map.set_global()
    ax_map.add_feature(cfeature.OCEAN, facecolor="#cfe1f4", zorder=0)
    ax_map.add_feature(cfeature.LAND, facecolor="#f5f3ef", zorder=1)
    ax_map.add_feature(cfeature.COASTLINE, linewidth=0.3,
                       edgecolor="#3a3a3a", zorder=4)

    bounds = [0.1, 1.0, 10.0, 100.0, 1_000.0, 10_000.0, 100_000.0]
    cmap = plt.get_cmap("YlOrRd")
    cmap.set_bad("#f5f3ef")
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
        ax_map.add_geometries(
            [rec.geometry], crs=ccrs.PlateCarree(),
            facecolor=cmap(norm(v)), edgecolor="#888888",
            linewidth=0.2, zorder=3,
        )
    ax_map.text(-0.005, 1.005, "a", transform=ax_map.transAxes,
                va="bottom", ha="left", fontsize=11, fontweight="bold")

    cax = fig.add_subplot(gs[1, 0])
    sm = ScalarMappable(cmap=cmap, norm=norm)
    cb = fig.colorbar(sm, cax=cax, orientation="horizontal", extend="max")
    cb.set_label(r"breached asset value (USD billions, log-quantile bins)",
                 fontsize=9, labelpad=2)
    cb.ax.tick_params(labelsize=8, length=3, width=0.5,
                      direction="out", pad=2)
    cb.outline.set_linewidth(0.5)

    ax_bar = fig.add_subplot(gs[2, 0])
    top15 = df.sort_values("breached_asset_usd_b", ascending=False).head(15).iloc[::-1]
    y = np.arange(len(top15))
    ax_bar.barh(y, top15["breached_asset_usd_b"].values,
                color="#a86a3e", edgecolor="none")
    ax_bar.set_yticks(y)
    ax_bar.set_yticklabels(top15["country"].tolist(), fontsize=8)
    ax_bar.set_xlabel(r"breached asset value (USD billions)", fontsize=9)
    ax_bar.set_xscale("log")
    ax_bar.tick_params(axis="x", labelsize=8)
    ax_bar.spines["top"].set_visible(False)
    ax_bar.spines["right"].set_visible(False)
    ax_bar.text(-0.18, 1.02, "b", transform=ax_bar.transAxes,
                va="bottom", ha="left", fontsize=11, fontweight="bold")

    for ext in ("pdf", "png"):
        out = OUT_DIR / f"FigED_asset_value_at_risk.{ext}"
        fig.savefig(out, dpi=260 if ext == "png" else None,
                    bbox_inches="tight")
        print(f"  wrote {out.relative_to(REPO)}")
    plt.close(fig)


if __name__ == "__main__":
    main()
