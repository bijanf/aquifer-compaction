"""
Lithology-constrained physical extent mask (N3e).

Inelastic compaction — the mechanism behind permanent aquifer storage-capacity
loss — requires compressible fine-grained aquitards (Galloway 2011; Freeze &
Cherry 1979, ch. 2.12).  Pixels that lack meaningful clay content or a
confining layer are not physically eligible for permanent storage loss from
aquifer-system compaction, even if the classifier predicts measurable
subsidence there.

Eligibility rule (both conditions required):
    Normalized_clay_indicator > 0.15   AND   Confining_layers > 0.5

Writes:
    model_output/UQ/LITHOLOGY_EXTENT_MASK.tif  (uint8: 1 eligible, 0 not)

The land reference is the Global_continents_ref_raster — all non-nodata land
cells count toward the denominator.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import rasterio

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
from config import PREDICTORS_DIR, OUTPUT_DIR, REFERENCE_RASTER

CLAY_THRESHOLD = 0.15
CONFINING_THRESHOLD = 0.5

PRED_DIR = Path(PREDICTORS_DIR)
UQ_DIR = OUTPUT_DIR / "UQ"
UQ_DIR.mkdir(parents=True, exist_ok=True)

CLAY_PATH = PRED_DIR / "Normalized_clay_indicator.tif"
CONF_PATH = PRED_DIR / "Confining_layers.tif"
OUT_PATH = UQ_DIR / "LITHOLOGY_EXTENT_MASK.tif"


def _read_aligned(path, ref_shape, ref_nodata_handling=True):
    with rasterio.open(path) as src:
        arr = src.read(1, out_shape=ref_shape).astype(np.float64)
        nd = src.nodata
    if ref_nodata_handling and nd is not None:
        arr = np.where(arr == nd, np.nan, arr)
    return arr


def build_mask():
    with rasterio.open(REFERENCE_RASTER) as ref:
        ref_shape = ref.shape
        ref_transform = ref.transform
        ref_crs = ref.crs
        ref_arr = ref.read(1)
        ref_nd = ref.nodata
    if ref_nd is not None:
        land_mask = ref_arr != ref_nd
    else:
        land_mask = np.ones(ref_shape, dtype=bool)
    land_mask &= np.isfinite(ref_arr.astype(np.float64))
    land_count = int(land_mask.sum())
    print(f"  reference land pixels: {land_count:,}")

    print(f"  reading {CLAY_PATH.name}")
    clay = _read_aligned(CLAY_PATH, ref_shape)
    print(f"  reading {CONF_PATH.name}")
    conf = _read_aligned(CONF_PATH, ref_shape)

    both_valid = np.isfinite(clay) & np.isfinite(conf)
    eligible = both_valid & (clay > CLAY_THRESHOLD) & (conf > CONFINING_THRESHOLD)
    mask = np.zeros(ref_shape, dtype=np.uint8)
    mask[eligible & land_mask] = 1

    eligible_count = int(mask.sum())
    pct_land = 100.0 * eligible_count / max(land_count, 1)

    clay_only = int((land_mask & both_valid & (clay > CLAY_THRESHOLD)).sum())
    conf_only = int((land_mask & both_valid & (conf > CONFINING_THRESHOLD)).sum())

    print(f"  clay > {CLAY_THRESHOLD}:        {clay_only:,} "
          f"({100.0 * clay_only / land_count:.2f}% of land)")
    print(f"  confining > {CONFINING_THRESHOLD}:   {conf_only:,} "
          f"({100.0 * conf_only / land_count:.2f}% of land)")
    print(f"  BOTH (eligible):       {eligible_count:,} "
          f"({pct_land:.2f}% of land)")

    profile = dict(
        driver="GTiff", height=ref_shape[0], width=ref_shape[1],
        count=1, dtype="uint8", crs=ref_crs, transform=ref_transform,
        nodata=255, compress="deflate", tiled=True,
    )
    with rasterio.open(OUT_PATH, "w", **profile) as dst:
        dst.write(mask, 1)
    print(f"  wrote {OUT_PATH} ({OUT_PATH.stat().st_size / 1e6:.1f} MB)")

    return dict(
        land_pixels=land_count,
        eligible_pixels=eligible_count,
        eligible_pct_of_land=round(pct_land, 3),
        clay_threshold=CLAY_THRESHOLD,
        confining_threshold=CONFINING_THRESHOLD,
    )


if __name__ == "__main__":
    stats = build_mask()
    print(stats)
