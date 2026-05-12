"""Compound coastal flood risk: modelled subsidence by 2100 vs IPCC AR6 SLR.

For a curated list of coastal deltaic megacities, samples the physics
model's SSP5-8.5 2015-2100 cumulative inelastic subsidence raster in a
small bbox around the city centre, then plots the subsidence component
alongside the IPCC AR6 SSP5-8.5 median sea-level-rise contribution
(~0.77 m by 2100) as stacked bars representing the two components of
relative sea-level rise (RSL) at each city.  Subsidence exceeding 50%
of the combined RSL signal flags cities where national/coastal
adaptation planning based on eustatic SLR alone under-estimates the
actual inundation threat.

IPCC AR6 WG1 SSP5-8.5 total global-mean sea-level rise 2015-2100
median = 0.77 m, likely range 0.63-1.01 m (AR6 WG1 Table 9.9).

Inputs
------
- model_output/physics/ssp/ensemble_cum_2100_ssp585_2km.tif  (units: m,
  per-cell cumulative inelastic compaction 2015-2100 ensemble-mean
  across five Tier-1 ISIMIP3b GCMs, already alpha-calibrated)

Outputs
-------
- figures/nat_commun/Fig14_compound_flood.{png,pdf,svg}
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import rasterio

REPO = Path(__file__).resolve().parents[1]
SUBS_TIF = REPO / "model_output" / "physics" / "ssp" / "ensemble_cum_2100_ssp585_2km.tif"
OUT_DIR = REPO / "figures" / "nat_commun"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# IPCC AR6 WG1 Table 9.9 — SSP5-8.5 global-mean sea-level change
# 2015-2100 relative to 1995-2014, median and likely (17-83%) range.
SLR_MEDIAN_M = 0.77
SLR_LOW_M = 0.63
SLR_HIGH_M = 1.01

# Coastal / deltaic megacities and their 0.5 deg bboxes.
# Centroids chosen at documented subsidence hotspots; bbox is a small
# ~0.5-1 deg window around each to accommodate 2 km raster sampling.
CITIES = [
    # name, lon_min, lat_min, lon_max, lat_max
    ("Jakarta (Java)",          106.6, -6.40, 107.0, -6.00),
    ("Ho Chi Minh City",        106.5, 10.60, 107.0, 11.00),
    ("Bangkok (Chao Phraya)",   100.3, 13.50, 100.9, 14.00),
    ("Manila (Philippines)",    120.7, 14.40, 121.2, 14.80),
    ("Dhaka (Ganges-Brahm.)",    90.0, 23.40,  90.8, 24.00),
    ("Kolkata (Bengal)",         88.1, 22.30,  88.7, 22.90),
    ("Mississippi delta (NOLA)",-90.5, 29.60, -89.5, 30.40),
    ("Shanghai (Yangtze)",      121.0, 30.80, 121.9, 31.60),
    ("Alexandria (Nile)",        29.5, 31.00,  30.3, 31.50),
    ("Lagos (Nigeria)",           3.0,  6.30,   3.8,  6.80),
]


def _sample_p75(arr, t, lon0, lat0, lon1, lat1):
    """75th percentile within the bbox — a basin-representative statistic
    that resists single-pixel outliers from locally over-calibrated cells
    (Alexandria, Lagos) while still emphasising the pumping-cone signal
    over background."""
    col0 = int(np.floor((lon0 - t.c) / t.a))
    col1 = int(np.ceil((lon1 - t.c) / t.a))
    row0 = int(np.floor((lat1 - t.f) / t.e))
    row1 = int(np.ceil((lat0 - t.f) / t.e))
    sub = arr[max(row0, 0):row1, max(col0, 0):col1]
    vals = sub[np.isfinite(sub) & (sub > 0)]
    if vals.size == 0:
        return 0.0
    return float(np.percentile(vals, 75))


def main():
    with rasterio.open(SUBS_TIF) as src:
        arr = src.read(1).astype(np.float32)
        nd = src.nodata
        t = src.transform
    if nd is not None:
        arr = np.where(arr == nd, np.nan, arr)
    # Raster units per pipeline: metres of inelastic compaction per cell,
    # accumulated 2015-2100 under SSP5-8.5 (already alpha-calibrated).
    # We treat the per-cell value as the local subsidence depth at the
    # hotspot (max within the city bbox) — consistent with how Fig 7
    # reports basin-averaged cell-mean values and notes local subsidence
    # at concentrated pumping cones is 5-10x higher; the bbox-max here
    # samples the dominant pumping-cone cell within each city.
    city_results = []
    for name, *bbox in CITIES:
        sub_m = _sample_p75(arr, t, *bbox)
        city_results.append((name, sub_m))
    # Sort by subsidence descending so the most at-risk cities appear at top
    city_results.sort(key=lambda x: -x[1])

    names = [c[0] for c in city_results]
    sub = np.array([c[1] for c in city_results])
    slr = np.full_like(sub, SLR_MEDIAN_M)
    total = sub + slr
    frac_sub = sub / np.where(total > 0, total, 1.0)

    # --- plot: horizontal stacked bars, subsidence + SLR per city ---
    fig, ax = plt.subplots(figsize=(8.0, 4.8))
    y = np.arange(len(names))
    ax.barh(
        y, sub, height=0.62, color="#d95f02",
        edgecolor="#3a1a00", linewidth=0.4,
        label="Modelled subsidence 2015-2100 (SSP5-8.5)",
    )
    ax.barh(
        y, slr, left=sub, height=0.62, color="#4e79a7",
        edgecolor="#10324e", linewidth=0.4,
        label=f"IPCC AR6 SSP5-8.5 SLR median ({SLR_MEDIAN_M:.2f} m)",
    )
    # Uncertainty whisker on SLR component (likely 17-83% range)
    for i, s in enumerate(sub):
        ax.errorbar(
            s + SLR_MEDIAN_M, i,
            xerr=[[SLR_MEDIAN_M - SLR_LOW_M], [SLR_HIGH_M - SLR_MEDIAN_M]],
            fmt="none", ecolor="#10324e", elinewidth=0.8,
            capsize=2.2, capthick=0.7,
        )
    # Subsidence fraction label
    for i, (s, t_) in enumerate(zip(sub, total)):
        if t_ > 0:
            ax.text(
                t_ + 0.10, i,
                f"{100 * s / t_:.0f}% sub.",
                va="center", ha="left", fontsize=7.0,
                color="#3a1a00" if s / t_ > 0.5 else "#555",
                fontweight="bold" if s / t_ > 0.5 else "normal",
            )

    ax.set_yticks(y)
    ax.set_yticklabels(names, fontsize=8.5)
    ax.invert_yaxis()
    ax.set_xlabel(
        "Relative sea-level rise by 2100 (m): "
        "subsidence + AR6 SSP5-8.5 global-mean SLR",
        fontsize=8.5,
    )
    ax.tick_params(axis="x", labelsize=8)
    ax.grid(True, axis="x", alpha=0.25, linewidth=0.3)
    ax.set_xlim(0, max(3.0, total.max() * 1.35))
    ax.axvline(1.0, color="#444", linestyle=":", linewidth=0.7, alpha=0.7)
    # Threshold label sits above the top bar so it does not overlap data.
    ax.text(
        1.0, -0.95, "1 m RSL threshold",
        fontsize=6.8, color="#444", va="bottom", ha="center",
    )
    ax.legend(
        loc="lower right", fontsize=7.5, frameon=True,
        facecolor="white", edgecolor="0.7", framealpha=0.9,
        borderaxespad=0.4, handlelength=1.4,
    )
    for spine_name in ("top", "right"):
        ax.spines[spine_name].set_visible(False)

    fig.tight_layout()
    for fmt in ("png", "pdf", "svg"):
        p = OUT_DIR / f"Fig14_compound_flood.{fmt}"
        fig.savefig(p, dpi=260, bbox_inches="tight")
        print(f"  wrote {p.relative_to(REPO)}")
    plt.close(fig)

    # print a summary table for the manuscript body
    print("\ncity              sub (m)  SLR (m)  total (m)  sub-frac")
    for name, s in city_results:
        t_ = s + SLR_MEDIAN_M
        print(f"  {name:30s}  {s:5.2f}   {SLR_MEDIAN_M:4.2f}    {t_:5.2f}     {100*s/t_:4.0f}%")


if __name__ == "__main__":
    main()
