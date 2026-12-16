"""Gini-weighted against SHAP-weighted Water Hazard Index, two Robinson maps with a
shared colour scale and the same max-pool and dilation display pipeline.
Inputs: UQ/ICWHI_P.tif, UQ/WHI_SHAP.tif, figures/shap_whi_summary.json
(from compute_shap_whi.py).
Outputs: figures/shap_whi_comparison.{pdf,png}
"""

from __future__ import annotations

import sys
from pathlib import Path

import cartopy.crs as ccrs
import cartopy.feature as cfeature
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import rasterio
from matplotlib.colors import Normalize

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

UQ_DIR = REPO / "model_output" / "UQ"
FIG_DIR = REPO / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

GINI_TIF = UQ_DIR / "ICWHI_P.tif"
SHAP_TIF = UQ_DIR / "WHI_SHAP.tif"
SUMMARY = FIG_DIR / "shap_whi_summary.json"

BLOCK = 20
DILATE_ITERS = 2

# Human-readable predictor names for the weights table.
DISPLAY = {
    "nag_mean_annual_2000_2009_2km": "Net groundwater abstraction",
    "Aridity_Index": "Aridity index (UNEP P/PET)",
    "Irrigated_Area_Density_meier": "Irrigated-area density",
    "River_distance": "Distance to rivers",
    "Normalized_clay_indicator": "Normalized clay indicator",
    "Clay_Thickness": "Clay thickness",
    "Clay_200cm": "Clay content (200 cm)",
    "Confining_layers": "Confining layers",
    "Global_Sediment_Thickness": "Sediment thickness",
    "Population_Density": "Population density",
    "TRCLM_soil": "Soil moisture",
    "TRCLM_precp": "Precipitation",
    "TRCLM_ET": "Evapotranspiration",
    "TRCLM_RET": "Reference ET",
    "TRCLM_Tmax": "Max temperature",
    "EVI": "Enhanced vegetation index",
    "NDWI": "Normalized difference water index",
    "pet_trend_2013_2019": "Reference-ET trend",
    "ppt_trend_2013_2019": "Precipitation trend",
    "tmax_trend_2013_2019": "Max-temperature trend",
    "tmin_trend_2013_2019": "Min-temperature trend",
}


def maxpool(arr, block):
    h, w = arr.shape
    nh, nw = h // block, w // block
    a = arr[: nh * block, : nw * block].reshape(nh, block, nw, block)
    with np.errstate(invalid="ignore"):
        return np.nanmax(a, axis=(1, 3))


def dilate_valid(arr, iters=1):
    out = arr.copy()
    for _ in range(iters):
        stack = np.stack(
            [
                np.roll(out, 1, axis=0),
                np.roll(out, -1, axis=0),
                np.roll(out, 1, axis=1),
                np.roll(out, -1, axis=1),
            ]
        )
        with np.errstate(invalid="ignore"):
            nbr_max = np.nanmax(stack, axis=0)
        fill = np.isnan(out) & ~np.isnan(nbr_max)
        out = np.where(fill, nbr_max, out)
    return out


def load_display(tif):
    with rasterio.open(tif) as src:
        arr = src.read(1).astype(np.float32)
        nd = src.nodata
        t = src.transform
    if nd is not None:
        arr = np.where(arr == nd, np.nan, arr)
    arr = np.clip(arr, 0.0, 1.0)
    pool = maxpool(np.where(np.isfinite(arr), arr, np.nan), BLOCK)
    disp = dilate_valid(pool, iters=DILATE_ITERS)
    sh, sw = disp.shape
    lons = t.c + np.arange(sw + 1) * t.a * BLOCK
    lats = t.f + np.arange(sh + 1) * t.e * BLOCK
    return disp, lons, lats


def _draw_panel(ax, disp, lons, lats, cmap, norm, tag):
    ax.set_global()
    ax.add_feature(cfeature.OCEAN, facecolor="#eaf2fb", zorder=0)
    ax.add_feature(cfeature.LAND, facecolor="#f0ede8", zorder=1)
    ax.add_feature(cfeature.COASTLINE, linewidth=0.5, color="#3a3a3a", zorder=3)
    ax.add_feature(cfeature.BORDERS, linewidth=0.3, color="#888888", zorder=3)
    im = ax.pcolormesh(
        lons,
        lats,
        np.ma.masked_invalid(disp),
        transform=ccrs.PlateCarree(),
        cmap=cmap,
        norm=norm,
        shading="flat",
        zorder=2,
        rasterized=True,
    )
    ax.text(
        0.0,
        1.02,
        tag,
        transform=ax.transAxes,
        fontsize=11,
        fontweight="bold",
        va="bottom",
        ha="left",
    )
    return im


def main():
    for tif in (GINI_TIF, SHAP_TIF):
        if not tif.exists():
            raise FileNotFoundError(f"{tif} missing -- run compute_shap_whi.py first.")

    gini_disp, glons, glats = load_display(GINI_TIF)
    shap_disp, slons, slats = load_display(SHAP_TIF)

    cmap = plt.get_cmap("YlOrRd").copy()
    cmap.set_bad(alpha=0)
    norm = Normalize(vmin=0.0, vmax=1.0)

    fig = plt.figure(figsize=(9.0, 9.6))
    gs = fig.add_gridspec(
        nrows=3,
        ncols=1,
        height_ratios=[1.0, 1.0, 0.05],
        left=0.03,
        right=0.97,
        top=0.97,
        bottom=0.06,
        hspace=0.10,
    )
    axa = fig.add_subplot(gs[0, 0], projection=ccrs.Robinson())
    axb = fig.add_subplot(gs[1, 0], projection=ccrs.Robinson())
    _draw_panel(axa, gini_disp, glons, glats, cmap, norm, "a")
    im = _draw_panel(axb, shap_disp, slons, slats, cmap, norm, "b")

    cax = fig.add_subplot(gs[2, 0])
    cb = fig.colorbar(im, cax=cax, orientation="horizontal")
    cb.set_label(
        r"WHI  $\in$  [0, 1]  (0 = low susceptibility, 1 = maximum hazard)",
        fontsize=9,
    )
    cb.set_ticks([0.0, 0.25, 0.50, 0.75, 1.0])
    cb.ax.tick_params(labelsize=8)

    for ext in ("png", "pdf"):
        out = FIG_DIR / f"shap_whi_comparison.{ext}"
        fig.savefig(out, dpi=260, bbox_inches="tight")
        print(f"  wrote {out.relative_to(REPO)}")
    plt.close(fig)


if __name__ == "__main__":
    main()
