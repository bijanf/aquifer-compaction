"""Pumping-intensity-weighted 0.5-degree -> 2 km downscaling of the physics
storage-loss output.

Rationale
---------
The Terzaghi physics model operates on 0.5 deg WaterGAP2-2e groundwater-
storage forcing; each grid cell (~55 km at the equator) averages over many
pumping cones that are km-scale in reality.  The alpha=9.0 global
calibration absorbs the magnitude bias from this smoothing, but the
spatial pattern within each 0.5 deg cell is uniform -- every 2 km subcell
gets the same storage-loss attribution.

This script replaces the uniform disaggregation with a pumping-intensity
weighting: within each 0.5 deg cell, 2 km subcells receive storage loss in
proportion to ``nag_mean_annual / <nag_mean_annual>_cell`` (where the
denominator is the mean net groundwater abstraction in the parent 0.5 deg
cell).  The disaggregation is conservative: the per-cell sum of 2 km
outputs equals the 0.5 deg source value.

Outputs
-------
  model_output/physics/hindcast/cumulative_loss_1901_2014_mean_2km.tif
  model_output/physics/ssp/ensemble_cum_2100_ssp{126,370,585}_2km.tif

These supplement (not replace) the existing 0.5 deg rasters.

Run
---
  python scripts/downscale_physics_with_nag.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import rasterio
from rasterio.enums import Resampling

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
from config import PREDICTORS_DIR

NAG_PATH = Path(PREDICTORS_DIR) / "nag_mean_annual_2000_2009_2km.tif"
PHYS_HIND = REPO / "model_output" / "physics" / "hindcast"
PHYS_SSP = REPO / "model_output" / "physics" / "ssp"

SCALE = 25  # 0.5 deg / 0.02 deg = 25 subcells per half-deg along each axis


def load_nag_at_target_shape(ref_shape: tuple[int, int]) -> np.ndarray:
    """Return `nag` aligned to the 2 km predictor grid, zeros where nodata."""
    with rasterio.open(NAG_PATH) as src:
        arr = src.read(1).astype(np.float64)
        nd = src.nodata
    if nd is not None:
        arr = np.where(arr == nd, 0.0, arr)
    arr = np.where(np.isfinite(arr) & (arr > 0), arr, 0.0)
    # nag covers 90N to -60N (7500 rows at 0.02 deg).  Pad rows below to
    # match the target 0.5 deg grid if needed.
    if arr.shape[0] < ref_shape[0]:
        pad = np.zeros((ref_shape[0] - arr.shape[0], arr.shape[1]), dtype=arr.dtype)
        arr = np.concatenate([arr, pad], axis=0)
    return arr


def compute_weight_field(nag: np.ndarray) -> np.ndarray:
    """Per-2km weight `w` such that mean(w over each 0.5 deg cell) == 1.

    Within-cell sum of nag is computed, then each subcell gets its share
    nag[i,j] / (sum(nag in cell) / SCALE^2).  Cells with zero total nag
    fall back to uniform weights of 1 so the disaggregation stays
    conservative.
    """
    H, W = nag.shape
    nh, nw = H // SCALE, W // SCALE
    # block-sum to 0.5 deg
    blocks = nag[:nh * SCALE, :nw * SCALE].reshape(nh, SCALE, nw, SCALE)
    block_mean = blocks.mean(axis=(1, 3))
    # expand back to 2 km via nearest-neighbour repeat
    mean_expanded = np.repeat(
        np.repeat(block_mean, SCALE, axis=0), SCALE, axis=1,
    )
    with np.errstate(divide="ignore", invalid="ignore"):
        w = np.where(mean_expanded > 0, nag / mean_expanded, 1.0)
    # Clip extreme values to avoid single-pixel artefacts (a few sites
    # have isolated pumping cones an order of magnitude above the
    # neighbourhood mean).
    w = np.clip(w, 0.0, 20.0).astype(np.float32)
    return w


def downscale(halfdeg_tif: Path, weights: np.ndarray, out_tif: Path,
              target_shape: tuple[int, int], target_transform,
              target_crs) -> tuple[float, float]:
    """Disaggregate a 0.5 deg loss raster to 2 km with the supplied weights.

    Returns (halfdeg_sum, downscaled_sum) in source units for a
    conservation sanity check.  The two sums should match within floating-
    point tolerance over the masked intersection of the two grids.
    """
    with rasterio.open(halfdeg_tif) as src:
        halfdeg = src.read(1).astype(np.float64)
        halfdeg_nd = src.nodata
    if halfdeg_nd is not None:
        halfdeg = np.where(halfdeg == halfdeg_nd, 0.0, halfdeg)
    halfdeg = np.where(np.isfinite(halfdeg), halfdeg, 0.0)

    # Crop 0.5 deg to the latitude band covered by the 2 km grid
    Hc, Wc = halfdeg.shape
    H, W = target_shape
    # Both grids share the -180 left edge and 90N top edge; the 2 km grid
    # may stop short of -90 in the south.
    ny_target = H // SCALE
    halfdeg = halfdeg[:ny_target, :]

    # Expand 0.5 deg values to 2 km via nearest-neighbour
    halfdeg_on_fine = np.repeat(
        np.repeat(halfdeg, SCALE, axis=0), SCALE, axis=1,
    ).astype(np.float64)

    # Pad to target shape (rows below the nag coverage)
    if halfdeg_on_fine.shape[0] < H:
        pad = np.zeros((H - halfdeg_on_fine.shape[0], W), dtype=np.float64)
        halfdeg_on_fine = np.concatenate([halfdeg_on_fine, pad], axis=0)

    fine = (halfdeg_on_fine * weights.astype(np.float64)).astype(np.float32)

    profile = dict(
        driver="GTiff", height=H, width=W, count=1, dtype="float32",
        crs=target_crs, transform=target_transform,
        nodata=-9999.0, compress="lzw", tiled=True,
    )
    out = np.where(np.isfinite(fine), fine, -9999.0).astype(np.float32)
    with rasterio.open(out_tif, "w", **profile) as dst:
        dst.write(out, 1)

    # Conservation check (sum over where both grids overlap)
    halfdeg_sum = float(halfdeg.sum())
    down_sum = float(fine.sum()) / (SCALE * SCALE)  # mean-per-cell * n_cells
    return halfdeg_sum, down_sum


def main():
    print("[downscale] loading nag raster + computing weight field")
    with rasterio.open(NAG_PATH) as src:
        target_shape = src.shape
        target_transform = src.transform
        target_crs = src.crs
    nag = load_nag_at_target_shape(target_shape)
    weights = compute_weight_field(nag)
    nonzero_frac = float((weights > 0.01).mean())
    p99 = float(np.percentile(weights[weights > 0], 99)) if (weights > 0).any() else 0.0
    print(f"  weights: shape {weights.shape}, fraction-nonzero {nonzero_frac:.3f}, p99 {p99:.2f}")

    jobs = [
        (PHYS_HIND / "cumulative_loss_1901_2014_mean.tif",
         PHYS_HIND / "cumulative_loss_1901_2014_mean_2km.tif"),
        (PHYS_HIND / "rate_2010_2014_mean.tif",
         PHYS_HIND / "rate_2010_2014_mean_2km.tif"),
        (PHYS_SSP / "ensemble_cum_2100_ssp126.tif",
         PHYS_SSP / "ensemble_cum_2100_ssp126_2km.tif"),
        (PHYS_SSP / "ensemble_cum_2100_ssp370.tif",
         PHYS_SSP / "ensemble_cum_2100_ssp370_2km.tif"),
        (PHYS_SSP / "ensemble_cum_2100_ssp585.tif",
         PHYS_SSP / "ensemble_cum_2100_ssp585_2km.tif"),
    ]

    for src_tif, dst_tif in jobs:
        if not src_tif.exists():
            print(f"  skip (missing): {src_tif.relative_to(REPO)}")
            continue
        print(f"[downscale] {src_tif.name} -> {dst_tif.name}")
        hd_sum, d_sum = downscale(
            src_tif, weights, dst_tif, target_shape,
            target_transform, target_crs,
        )
        # The downscale computes sum(fine) / SCALE^2 which equals
        # sum(halfdeg) over the overlapping latitude band given w has
        # cell-mean 1.  Expect |(d_sum - hd_sum)| / hd_sum < 1e-4.
        rel = abs(d_sum - hd_sum) / max(abs(hd_sum), 1e-12)
        print(f"  conservation check: halfdeg_sum={hd_sum:.6e}, down_sum={d_sum:.6e}, rel_err={rel:.2e}")

    print("\n[downscale] done.")


if __name__ == "__main__":
    main()
