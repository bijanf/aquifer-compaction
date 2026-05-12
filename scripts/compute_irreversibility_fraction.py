"""Novel 1 deg diagnostic: the irreversibility fraction of GRACE-observed
total-water-storage decline.

For each 1 deg land cell where GRACE registers a significant TWS decline
(|trend| > 0.1 cm/yr) we compute

    IR_frac(x) = cap_loss_rate(x) / |GRACE_trend(x)|                (1)

where cap_loss_rate (cm/yr water-equivalent) is the alpha=9.0-calibrated
physics-model aquifer storage-capacity-loss rate re-aggregated from 2 km
to 1 deg, and GRACE_trend (cm/yr) is the 2002-2019 JPL RL06.3 mascon
LWE-thickness trend re-aggregated from 0.5 deg.

The quantity IR_frac carries no free parameter beyond alpha and the
canonical Terzaghi consolidation constants; it says what share of the
observed TWS decline is skeletal compaction that can never be recovered
by recharge (as opposed to reversible elastic dewatering of the sand
matrix, soil-moisture loss and surface-water change, all of which are
reversible on decadal timescales).

Novelty: GRACE-based studies routinely decompose TWS into GWS + SM + SW,
but they do not further decompose GWS into elastic vs inelastic.  Our
Terzaghi physics delivers exactly that second partition.  The resulting
1 deg global map of IR_frac is, to our knowledge, the first spatially
resolved irreversibility fingerprint of terrestrial water storage loss.

Secondary diagnostic: GRACE detection blind spot.  We quantify the
fraction of modelled global capacity loss that occurs in 1 deg cells
with |GRACE trend| < 0.1 cm/yr, i.e.\ below the mascon noise floor for
the 2002-2019 window.  This is the share of irreversible loss that a
GRACE-only assessment would miss, dominated by basins smaller than the
~300 km mascon footprint.

Inputs
------
- model_output/grace/grace_trend_1deg.tif          (cm/yr)
- model_output/grace/capacity_loss_1deg.tif        (cm/yr w.e.)

Outputs
-------
- model_output/grace/irreversibility_fraction_1deg.tif
- model_output/grace/irreversibility_fraction_summary.json
- model_output/grace/irreversibility_fraction_by_basin.csv
  (per-basin archetype-mean IR_frac for the thirteen aquifers in Fig 9)

Run
---
  python scripts/compute_irreversibility_fraction.py
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from rasterio.transform import Affine

REPO = Path(__file__).resolve().parent.parent
OUT_DIR = REPO / "model_output" / "grace"
GRACE_1DEG = OUT_DIR / "grace_trend_1deg.tif"
CAP_1DEG = OUT_DIR / "capacity_loss_1deg.tif"

# Noise floor for GRACE at 1 deg (cm/yr).  Chosen conservatively: at 0.1
# cm/yr water-eq per year the JPL mascon 1-sigma linear-trend uncertainty
# is roughly equal to the signal after 18 years (Landerer & Swenson 2012;
# Scanlon et al. 2018).  Cells below this are treated as below-detection.
DETECTION_FLOOR_CMYR = 0.1
# Minimum capacity-loss rate to count a cell as a compaction hotspot.
CAP_HOTSPOT_CMYR = 0.02  # 0.02 cm/yr = 0.2 mm/yr water-eq.

# Basin bboxes as in scripts/compute_grace_vs_capacity_loss.py
BASINS = [
    ("Central Valley",        -122.5, 35.0, -119.0, 40.5, "alluvial"),
    ("High Plains",           -104.0, 32.0,  -97.0, 43.0, "alluvial"),
    ("Indo-Gangetic",           73.0, 22.0,   90.0, 32.0, "alluvial"),
    ("North China Plain",      113.0, 34.0,  120.0, 41.0, "alluvial"),
    ("Iran Central",            48.0, 29.0,   60.0, 38.0, "alluvial"),
    ("Arabian Shield",          40.0, 20.0,   55.0, 30.0, "alluvial"),
    ("Murray-Darling",         140.0,-37.0,  150.0,-29.0, "alluvial"),
    ("Mexico Valley",         -100.5, 19.0,  -98.0, 20.8, "endorheic"),
    ("Bengal Delta",            88.0, 21.5,   92.5, 25.5, "deltaic"),
    ("Nile Delta",              29.5, 30.0,   32.5, 32.5, "deltaic"),
    ("Java (Jakarta)",         106.3, -7.0,  107.5, -5.8, "deltaic"),
    ("Nubian Sandstone",        22.0, 19.0,   34.0, 30.0, "fossil"),
    ("NW Sahara",                1.0, 28.0,   12.0, 35.0, "fossil"),
]


def _load(path: Path):
    with rasterio.open(path) as src:
        arr = src.read(1).astype(np.float64)
        nd = src.nodata
    if nd is not None:
        arr = np.where(arr == nd, np.nan, arr)
    return arr


def _cell_area_km2(lat_deg: np.ndarray, res_deg: float) -> np.ndarray:
    R = 6371.0088
    phi = np.deg2rad(lat_deg)
    dphi = np.deg2rad(res_deg)
    dlam = np.deg2rad(res_deg)
    return np.abs(R * R * dlam * (np.sin(phi + dphi / 2) - np.sin(phi - dphi / 2)))


def bbox_idx(lo, la, loM, laM):
    r0 = int(math.floor(90.0 - laM))
    r1 = int(math.ceil(90.0 - la))
    c0 = int(math.floor(lo + 180.0))
    c1 = int(math.ceil(loM + 180.0))
    return r0, r1, c0, c1


def write_1deg(path: Path, arr: np.ndarray) -> None:
    H, W = arr.shape
    transform = Affine(1.0, 0.0, -180.0, 0.0, -1.0, 90.0)
    profile = dict(
        driver="GTiff", height=H, width=W, count=1, dtype="float32",
        nodata=-9999.0, crs="EPSG:4326", transform=transform,
        compress="lzw", tiled=False,
    )
    out = np.where(np.isfinite(arr), arr, -9999.0).astype(np.float32)
    with rasterio.open(path, "w", **profile) as dst:
        dst.write(out, 1)


def main():
    grace = _load(GRACE_1DEG)      # cm/yr
    cap = _load(CAP_1DEG)          # cm/yr w.e.
    H, W = grace.shape
    lat_centers = 90.0 - 0.5 - np.arange(H)
    area_km2 = _cell_area_km2(lat_centers, 1.0)  # (180,)
    A = area_km2[:, None]

    declining = np.isfinite(grace) & (grace < -DETECTION_FLOOR_CMYR)
    has_cap = np.isfinite(cap) & (cap > 0)
    mask = declining & has_cap

    ir_frac = np.where(mask, cap / -grace, np.nan)
    # ratio is unphysical if > 1; tag but don't clip (documented in caption).
    print(f"[ir-frac] valid cells: {int(mask.sum()):,}")
    valid = ir_frac[np.isfinite(ir_frac)]
    print(f"  min {valid.min():.4f}  p10 {np.percentile(valid,10):.4f}  "
          f"p50 {np.percentile(valid,50):.4f}  p90 {np.percentile(valid,90):.4f}  "
          f"max {valid.max():.4f}")
    print(f"  cells with IR_frac > 0.10: {int((valid > 0.10).sum()):,}")
    print(f"  cells with IR_frac > 0.25: {int((valid > 0.25).sum()):,}")
    print(f"  cells with IR_frac > 0.50: {int((valid > 0.50).sum()):,}")

    write_1deg(OUT_DIR / "irreversibility_fraction_1deg.tif", ir_frac)

    # Detection blind spot: capacity-loss hotspots hidden below GRACE trend floor
    blind = np.isfinite(cap) & (cap > CAP_HOTSPOT_CMYR) & (
        np.isfinite(grace) & (np.abs(grace) < DETECTION_FLOOR_CMYR)
    )
    # cap (cm/yr) * area_km2 (km^2) = cm*km^2/yr.  Convert to km^3/yr:
    # 1 cm = 1e-5 km, so cm * km^2 = 1e-5 km^3; multiplier is 1e-5.
    cap_vol = np.where(np.isfinite(cap), cap * 1e-5 * A, 0.0)

    total_vol = float(cap_vol.sum())
    blind_vol = float(cap_vol[blind].sum())
    print(f"\n[blind-spot] GRACE detection floor: |trend| < {DETECTION_FLOOR_CMYR} cm/yr")
    print(f"  total modelled capacity loss:      {total_vol:.3f} km^3/yr")
    print(f"  below GRACE detection (blind):     {blind_vol:.3f} km^3/yr "
          f"({100.0*blind_vol/max(total_vol,1e-9):.1f}% of total)")

    # Per-basin archetype-mean IR_frac
    rows = []
    for name, lo, la, loM, laM, arch in BASINS:
        r0, r1, c0, c1 = bbox_idx(lo, la, loM, laM)
        sub = ir_frac[r0:r1, c0:c1]
        v = sub[np.isfinite(sub)]
        if v.size > 0:
            rows.append(dict(
                basin=name, archetype=arch, n_cells=int(v.size),
                mean_IR_frac=float(v.mean()),
                median_IR_frac=float(np.median(v)),
                p25=float(np.percentile(v, 25)),
                p75=float(np.percentile(v, 75)),
            ))
        else:
            rows.append(dict(
                basin=name, archetype=arch, n_cells=0,
                mean_IR_frac=float("nan"), median_IR_frac=float("nan"),
                p25=float("nan"), p75=float("nan"),
            ))
    df = pd.DataFrame(rows)
    df.to_csv(OUT_DIR / "irreversibility_fraction_by_basin.csv", index=False)
    print(f"\n[ir-frac] per-basin IR_frac:")
    for _, r in df.iterrows():
        print(f"  {r.basin:22s}  arch={r.archetype:10s}  n={r.n_cells:3d}  "
              f"mean={r.mean_IR_frac:.3f}  p50={r.median_IR_frac:.3f}")

    summary = dict(
        detection_floor_cm_per_yr=DETECTION_FLOOR_CMYR,
        cap_hotspot_cm_per_yr=CAP_HOTSPOT_CMYR,
        n_cells_with_ir_frac=int(mask.sum()),
        ir_frac_stats=dict(
            p10=float(np.percentile(valid, 10)),
            p25=float(np.percentile(valid, 25)),
            p50=float(np.percentile(valid, 50)),
            p75=float(np.percentile(valid, 75)),
            p90=float(np.percentile(valid, 90)),
            max=float(valid.max()),
        ),
        global_modelled_capacity_loss_km3_per_yr=total_vol,
        grace_invisible_capacity_loss_km3_per_yr=blind_vol,
        grace_invisible_fraction=blind_vol / max(total_vol, 1e-9),
    )
    (OUT_DIR / "irreversibility_fraction_summary.json").write_text(
        json.dumps(summary, indent=2)
    )
    print(f"\n[ir-frac] wrote irreversibility_fraction_summary.json")


if __name__ == "__main__":
    main()
