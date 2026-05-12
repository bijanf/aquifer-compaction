"""Figure 6: Irreversible Aquifer Storage Loss — Policy Hazard Index.

Composite risk map for policymakers combining:
  - Severity (q50 storage-loss magnitude)
  - Certainty (q05 > 0 = certain; q50 > 0 = likely)
  - Climate amplification (SSP585-SSP126 cumulative delta > 0)

Categories:
  CRITICAL : certain loss + top-quartile rate + climate-amplified
  HIGH     : certain loss, or likely loss + high rate
  ELEVATED : likely loss
  MODERATE : at-risk (q95 > 0 only)

Major affected cities are labeled for policy relevance.

Output: figures/nat_commun/Fig6_policy_hazard.{png,pdf,svg}
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm
from matplotlib.patches import Patch
import numpy as np
import rasterio
import cartopy.crs as ccrs
import cartopy.feature as cfeature

REPO = Path(__file__).resolve().parent.parent
UQ_DIR = REPO / "model_output" / "UQ"
PHYS_DIR = REPO / "model_output" / "physics"
FIG_DIR = REPO / "figures" / "nat_commun"
FIG_DIR.mkdir(parents=True, exist_ok=True)

BLOCK = 20
DILATE_ITERS = 3

# (name, lon, lat, dx_offset, dy_offset) for label placement
CITIES = [
    ("Jakarta",         106.85, -6.18,   3,  -3),
    ("Tehran",           51.39, 35.69,  -8,   2),
    ("Mexico City",     -99.13, 19.43,   3,  -2),
    ("Beijing",         116.40, 39.90,   3,   1),
    ("Delhi",            77.21, 28.61,   3,  -3),
    ("Cairo",            31.24, 30.04,  -6,  -2),
    ("Karachi",          67.01, 24.86,  -8,  -1),
    ("Dhaka",            90.41, 23.81,   3,  -2),
    ("Lahore",           74.35, 31.55,   3,   2),
    ("Baghdad",          44.37, 33.31,   3,  -3),
    ("Fresno",         -119.77, 36.75,   3,   1),
    ("Ho Chi Minh",     106.63, 10.82,   3,  -3),
    ("Mashhad",          59.61, 36.30,   3,   2),
]


def load_positive(path):
    with rasterio.open(path) as src:
        arr = src.read(1).astype(np.float32)
        nd = src.nodata
        t = src.transform
    if nd is not None:
        arr = np.where(arr == nd, np.nan, arr)
    arr = np.where(arr > 0, arr, np.nan)
    return arr, t


def maxpool(arr, block):
    h, w = arr.shape
    nh, nw = h // block, w // block
    a = arr[:nh * block, :nw * block].reshape(nh, block, nw, block)
    with np.errstate(invalid="ignore"):
        return np.nanmax(a, axis=(1, 3))


def maxpool_cat(arr, block):
    h, w = arr.shape
    nh, nw = h // block, w // block
    a = arr[:nh * block, :nw * block].reshape(nh, block, nw, block)
    with np.errstate(invalid="ignore"):
        return np.nanmax(a, axis=(1, 3))


def dilate_valid(arr, iters=1):
    out = arr.copy()
    for _ in range(iters):
        stack = np.stack([
            np.roll(out, 1, axis=0), np.roll(out, -1, axis=0),
            np.roll(out, 1, axis=1), np.roll(out, -1, axis=1),
        ])
        with np.errstate(invalid="ignore"):
            nbr_max = np.nanmax(stack, axis=0)
        fill = np.isnan(out) & ~np.isnan(nbr_max)
        out = np.where(fill, nbr_max, out)
    return out


def main():
    q05, t = load_positive(UQ_DIR / "GLOBAL_storage_loss_FINAL_q05.tif")
    q50, _ = load_positive(UQ_DIR / "GLOBAL_storage_loss_FINAL_q50.tif")
    q95, _ = load_positive(UQ_DIR / "GLOBAL_storage_loss_FINAL_q95.tif")

    has_q05 = np.isfinite(q05)
    has_q50 = np.isfinite(q50)
    has_q95 = np.isfinite(q95)

    q50_vals = q50[has_q50]
    p75 = np.percentile(q50_vals, 75)

    # Load climate delta (0.5 deg) and upsample to 0.02 deg
    cum585_path = PHYS_DIR / "ssp" / "ensemble_cum_2100_ssp585.tif"
    cum126_path = PHYS_DIR / "ssp" / "ensemble_cum_2100_ssp126.tif"
    climate_amplified = np.zeros(q50.shape, dtype=bool)
    if cum585_path.exists() and cum126_path.exists():
        with rasterio.open(cum585_path) as src:
            d585 = src.read(1).astype(np.float64)
            nd = src.nodata
        with rasterio.open(cum126_path) as src:
            d126 = src.read(1).astype(np.float64)
        d585 = np.where(d585 == nd, 0, d585)
        d126 = np.where(d126 == nd, 0, d126)
        d585 = np.where(d585 > 0, d585, 0)
        d126 = np.where(d126 > 0, d126, 0)
        delta_coarse = d585 - d126
        amp_coarse = delta_coarse > 0
        # Upsample from 0.5 deg (360x720) to 0.02 deg (7500x18000)
        scale = 25  # 0.5 / 0.02
        H, W = q50.shape
        Hc, Wc = amp_coarse.shape
        for r in range(Hc):
            for c in range(Wc):
                if amp_coarse[r, c]:
                    r0, r1 = r * scale, min((r + 1) * scale, H)
                    c0, c1 = c * scale, min((c + 1) * scale, W)
                    climate_amplified[r0:r1, c0:c1] = True
        print(f"Climate-amplified cells (0.5 deg): {amp_coarse.sum()}")

    # Build hazard index (1-4)
    # 1 = MODERATE (at-risk only)
    # 2 = ELEVATED (likely loss)
    # 3 = HIGH (certain loss, or likely + high rate)
    # 4 = CRITICAL (certain + high rate + climate-amplified)
    hazard = np.full(q50.shape, np.nan, dtype=np.float32)

    # Layer 1: at-risk
    hazard = np.where(has_q95 & ~has_q50, 1.0, hazard)

    # Layer 2: elevated (likely loss)
    hazard = np.where(has_q50 & ~has_q05, 2.0, hazard)

    # Layer 3: high (certain loss, or likely + top quartile rate)
    high_rate = has_q50 & (q50 >= p75)
    hazard = np.where(has_q05, 3.0, hazard)
    hazard = np.where((~has_q05) & has_q50 & high_rate, 3.0, hazard)

    # Layer 4: critical (certain + high rate + climate amplified)
    hazard = np.where(has_q05 & high_rate & climate_amplified, 4.0, hazard)

    for lvl, name in [(1, "MODERATE"), (2, "ELEVATED"), (3, "HIGH"), (4, "CRITICAL")]:
        n = int((hazard == lvl).sum())
        print(f"  {name}: {n:,} pixels")

    # Maxpool + dilate for display
    haz_pool = maxpool_cat(np.where(np.isfinite(hazard), hazard, 0), BLOCK)
    haz_pool = np.where(haz_pool == 0, np.nan, haz_pool)
    haz_disp = dilate_valid(haz_pool, iters=DILATE_ITERS)

    sh, sw = haz_disp.shape
    lons = t.c + np.arange(sw + 1) * t.a * BLOCK
    lats = t.f + np.arange(sh + 1) * t.e * BLOCK

    # Plot
    fig = plt.figure(figsize=(12, 7))
    ax = fig.add_subplot(1, 1, 1, projection=ccrs.Robinson())
    ax.set_global()
    ax.add_feature(cfeature.OCEAN, facecolor="#eaf2fb", zorder=0)
    ax.add_feature(cfeature.LAND, facecolor="#f0ede8", zorder=1)
    ax.add_feature(cfeature.COASTLINE, linewidth=0.5, color="#3a3a3a", zorder=3)
    ax.add_feature(cfeature.BORDERS, linewidth=0.3, color="#888888", zorder=3)

    colors = ["#fee08b", "#f79646", "#e31a1c", "#67001f"]
    cmap = ListedColormap(colors)
    norm = BoundaryNorm([0.5, 1.5, 2.5, 3.5, 4.5], cmap.N)

    im = ax.pcolormesh(
        lons, lats, haz_disp,
        transform=ccrs.PlateCarree(),
        cmap=cmap, norm=norm,
        shading="flat", zorder=2, rasterized=True,
    )

    # Label cities
    proj_data = ccrs.PlateCarree()
    for city, lon, lat, dx, dy in CITIES:
        ax.plot(lon, lat, "ko", markersize=2.5, transform=proj_data, zorder=5)
        ha = "left" if dx >= 0 else "right"
        ax.text(lon + dx, lat + dy, city, transform=proj_data,
                fontsize=5.5, fontweight="bold", color="#222222",
                zorder=5, ha=ha, va="center",
                bbox=dict(boxstyle="round,pad=0.15", facecolor="white",
                          edgecolor="none", alpha=0.75))

    legend_patches = [
        Patch(facecolor="#67001f", edgecolor="0.3", linewidth=0.5,
              label="CRITICAL — certain loss, high rate, climate-amplified"),
        Patch(facecolor="#e31a1c", edgecolor="0.3", linewidth=0.5,
              label="HIGH — certain loss or likely + high rate"),
        Patch(facecolor="#f79646", edgecolor="0.3", linewidth=0.5,
              label="ELEVATED — likely loss (median > 0)"),
        Patch(facecolor="#fee08b", edgecolor="0.3", linewidth=0.5,
              label="MODERATE — at-risk (upper bound > 0 only)"),
    ]
    ax.legend(handles=legend_patches, loc="lower left",
              bbox_to_anchor=(0.01, -0.22), fontsize=7.5,
              frameon=True, facecolor="white", edgecolor="0.5",
              handlelength=1.5, handleheight=1.0, ncol=2)

    fig.suptitle(
        "Irreversible Aquifer Storage Loss — Policy Risk Index",
        fontsize=13, fontweight="bold", y=0.95,
    )
    ax.text(0.5, -0.08,
            "Composite index combining prediction certainty, loss severity, "
            "and SSP5-8.5 climate amplification",
            transform=ax.transAxes, ha="center", fontsize=9, color="#444444",
            style="italic")

    fig.subplots_adjust(left=0.03, right=0.97, top=0.90, bottom=0.22)

    for ext in ("png", "pdf", "svg"):
        out = FIG_DIR / f"Fig6_policy_hazard.{ext}"
        fig.savefig(out, dpi=250, bbox_inches="tight")
        print(f"  wrote {out}")
    plt.close(fig)


if __name__ == "__main__":
    main()
