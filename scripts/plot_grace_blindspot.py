"""GRACE-invisible compaction hotspots.

Renders the 163 1 deg cells worldwide where the physics model predicts
aquifer storage-capacity loss above a small positive floor
(cap > 0.02 cm/yr w.e.) while the 2002-2019 GRACE TWS trend is below the
mascon detection floor (|trend| < 0.1 cm/yr).  These cells carry
irreversible compaction that a GRACE-only analysis systematically
misses (~7.8% of the 18.1 km^3/yr global modelled capacity loss
~= 1.4 km^3/yr); they cluster at sub-mascon-footprint deltaic
megacities.

This figure intentionally uses point markers (not a continuous
pcolormesh) because the earlier 1 deg ratio map fig:irfrac was
vulnerable to coastline ring artefacts where small-land-fraction cells
received cap-loss contributions but GRACE saw mostly-ocean denominators.
A marker-only design preserves the hotspot locations without ever
computing a cell-shaded ratio.

Inputs
------
- model_output/grace/capacity_loss_1deg.tif   (cap_loss_rate, cm/yr w.e.)
- model_output/grace/grace_trend_1deg.tif     (GRACE trend, cm/yr w.e.)
- model_output/grace/irreversibility_fraction_summary.json (blind-spot
    volume and fraction, kept in sync with compute_irreversibility_fraction.py)

Outputs
-------
- figures/nat_commun/Fig13_grace_blindspot.{png,pdf,svg}
"""
from __future__ import annotations

import json
from pathlib import Path

import cartopy.crs as ccrs
import cartopy.feature as cfeature
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import rasterio

REPO = Path(__file__).resolve().parents[1]
GDIR = REPO / "model_output" / "grace"
OUT_DIR = REPO / "figures" / "nat_commun"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Same thresholds as scripts/compute_irreversibility_fraction.py:156
DETECTION_FLOOR_CMYR = 0.1
CAP_HOTSPOT_CMYR = 0.02

# Named hotspots to annotate: (label, lon, lat, dx, dy) where dx/dy are
# small text-offset nudges in degrees to avoid overlap with markers.
HOTSPOTS = [
    ("Mexico City",   -99.0, 19.5,   3.0,  3.0),
    ("Nile Delta",     31.0, 31.0,  -3.0,  3.0),
    ("Jakarta",       107.0, -6.0,  -3.0, -4.0),
    ("Bangkok",       100.5, 13.75,  3.0,  3.0),
    ("Ho Chi Minh",   106.7, 10.8,   3.0, -3.5),
    ("Dhaka",          90.4, 23.7,   3.0,  2.5),
    ("Manila",        120.5, 15.0,   3.0, -3.5),
    ("Ayeyarwady",     94.5, 16.5,  -9.0,  3.0),
    ("Mississippi\ndelta", -91.5, 30.5, -10.0, 3.5),
    ("Rio de la Plata", -57.5, -35.5, -5.0, -3.5),
]


def _load(path):
    with rasterio.open(path) as src:
        arr = src.read(1).astype(np.float64)
        nd = src.nodata
        t = src.transform
    if nd is not None:
        arr = np.where(arr == nd, np.nan, arr)
    return arr, t


def main():
    cap, transform = _load(GDIR / "capacity_loss_1deg.tif")
    grace, _ = _load(GDIR / "grace_trend_1deg.tif")

    blind = (
        np.isfinite(cap)
        & (cap > CAP_HOTSPOT_CMYR)
        & np.isfinite(grace)
        & (np.abs(grace) < DETECTION_FLOOR_CMYR)
    )
    rows, cols = np.where(blind)
    lons = transform.c + (cols + 0.5) * transform.a
    lats = transform.f + (rows + 0.5) * transform.e
    caps = cap[blind]
    n_cells = int(blind.sum())

    summary_path = GDIR / "irreversibility_fraction_summary.json"
    if summary_path.exists():
        summ = json.loads(summary_path.read_text())
        blind_vol = float(
            summ.get("grace_invisible_capacity_loss_km3_per_yr", 1.4)
        )
        blind_frac = float(summ.get("grace_invisible_fraction", 0.078))
    else:
        blind_vol, blind_frac = 1.4, 0.078

    fig = plt.figure(figsize=(9.0, 5.2))
    # Reserve a strip below the map for the size-legend so it never sits
    # over the data.
    ax = plt.axes(
        [0.02, 0.16, 0.96, 0.82], projection=ccrs.Robinson()
    )
    ax.set_global()
    # Simplistic basemap: ocean + land + coastline only; no national borders.
    ax.add_feature(cfeature.OCEAN, facecolor="#eaf2fb", zorder=0)
    ax.add_feature(cfeature.LAND, facecolor="#f5f3ef", zorder=1)
    ax.add_feature(
        cfeature.COASTLINE, linewidth=0.35, edgecolor="#3a3a3a", zorder=2
    )

    # Scatter markers: size encodes cap loss (visually emphasise the
    # largest blind-spot hotspots); single colour flags "below GRACE".
    cap_max = max(caps.max(), 2.0 * CAP_HOTSPOT_CMYR)
    sizes = 20.0 + 320.0 * (caps - CAP_HOTSPOT_CMYR) / max(
        cap_max - CAP_HOTSPOT_CMYR, 1e-6
    )
    ax.scatter(
        lons, lats, s=sizes,
        c="#1b7c83", edgecolor="#0e3d40", linewidth=0.35,
        alpha=0.85, transform=ccrs.PlateCarree(), zorder=5,
    )

    # Hotspot text labels deliberately omitted to keep the basemap
    # simplistic — named-hotspot identification belongs in the caption
    # and Methods (which cite the underlying \texttt{HOTSPOTS} list).

    # Size legend placed in figure-level coords BELOW the map so it
    # never overlaps any data, with three non-overlapping marker sizes
    # encoding the capacity-loss rate that each marker conveys.
    from matplotlib.lines import Line2D
    low_v = CAP_HOTSPOT_CMYR
    mid_v = 0.5 * (CAP_HOTSPOT_CMYR + cap_max)
    high_v = cap_max
    size_handles = [
        Line2D([0], [0], marker="o", color="none", markerfacecolor="#1b7c83",
               markeredgecolor="#0e3d40", markeredgewidth=0.35,
               markersize=5.0, alpha=0.85, linestyle="",
               label=f"{low_v:.2f}"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor="#1b7c83",
               markeredgecolor="#0e3d40", markeredgewidth=0.35,
               markersize=8.0, alpha=0.85, linestyle="",
               label=f"{mid_v:.2f}"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor="#1b7c83",
               markeredgecolor="#0e3d40", markeredgewidth=0.35,
               markersize=11.0, alpha=0.85, linestyle="",
               label=f"{high_v:.2f}"),
    ]
    leg = fig.legend(
        handles=size_handles,
        title=f"Modelled capacity-loss rate (cm yr$^{{-1}}$)\n"
              f"per blind-spot cell  (n = {n_cells})",
        loc="lower center", bbox_to_anchor=(0.5, 0.005),
        ncol=3, fontsize=8, title_fontsize=8,
        frameon=False, handlelength=1.4,
        borderaxespad=0.0, columnspacing=2.5,
    )

    for fmt in ("png", "pdf", "svg"):
        p = OUT_DIR / f"Fig13_grace_blindspot.{fmt}"
        fig.savefig(p, dpi=260, bbox_inches="tight")
        print(f"  wrote {p.relative_to(REPO)}")
    plt.close(fig)


if __name__ == "__main__":
    main()
