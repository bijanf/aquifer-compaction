"""Apply the GP-built regional-alpha field to the 2 km SSP3-7.0 cumulative-
compaction raster used by the infrastructure exposure analysis, and
report the resulting change in exposure-cell count (>=0.5 m by 2100).

Procedure:
  1. Load alpha field at 0.5 deg.
  2. Resample to the native 2 km grid of the SSP3-7.0 compaction raster
     using nearest-neighbour (preserves polygon boundaries; the GP field
     is smooth within the in-distribution region but transitions sharply
     at the no-analog mask edge).
  3. Multiply per-cell: comp_corrected = comp_raw * (alpha_field / 9).
  4. Re-apply the 0.5 m exposure threshold; report new exposed-cell count
     and cumulative compaction volume.
  5. Save the corrected 2 km raster for downstream rerun of
     compute_infrastructure_exposure.py if desired.

Outputs
-------
- model_output/physics/ssp/ensemble_cum_2100_ssp370_2km_alpha_field.tif
- model_output/physics/exposure_under_alpha_field.json
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.warp import reproject

REPO = Path(__file__).resolve().parents[1]
PHYS_DIR = REPO / "model_output" / "physics"
ALPHA_FIELD_TIF = PHYS_DIR / "alpha_field_0.5deg.tif"
COMP_TIF = PHYS_DIR / "ssp" / "ensemble_cum_2100_ssp370_2km.tif"
OUT_TIF = PHYS_DIR / "ssp" / "ensemble_cum_2100_ssp370_2km_alpha_field.tif"
OUT_JSON = PHYS_DIR / "exposure_under_alpha_field.json"

ALPHA_GLOBAL = 9.0
EXPOSURE_THRESHOLD_M = 0.5


def main() -> None:
    print("=== Exposure under GP regional-alpha field ===")

    # Load 2 km compaction raster
    with rasterio.open(COMP_TIF) as src:
        comp = src.read(1).astype(np.float64)
        comp_nd = src.nodata
        comp_transform = src.transform
        comp_crs = src.crs
        comp_profile = src.profile.copy()
    if comp_nd is not None:
        comp = np.where(comp == comp_nd, np.nan, comp)
    comp_shape = comp.shape
    print(f"  comp raster {comp_shape} dx={abs(comp_transform.a):.5f} deg")

    # Resample alpha field to 2 km grid via nearest-neighbour
    with rasterio.open(ALPHA_FIELD_TIF) as src_a:
        alpha_05 = src_a.read(1).astype(np.float32)
        alpha_nd = src_a.nodata
        alpha_transform = src_a.transform
        alpha_crs = src_a.crs
    if alpha_nd is not None:
        alpha_05 = np.where(alpha_05 == alpha_nd, np.nan, alpha_05)
    # NaN -> ALPHA_GLOBAL fallback BEFORE resampling so ocean cells don't
    # propagate NaN into the resampled grid.
    alpha_05_filled = np.where(np.isfinite(alpha_05), alpha_05, ALPHA_GLOBAL)
    alpha_2km = np.empty(comp_shape, dtype=np.float32)
    reproject(
        source=alpha_05_filled,
        destination=alpha_2km,
        src_transform=alpha_transform, src_crs=alpha_crs,
        dst_transform=comp_transform, dst_crs=comp_crs,
        resampling=Resampling.nearest,
    )
    print(f"  resampled alpha to 2 km, range "
          f"[{alpha_2km.min():.2f}, {alpha_2km.max():.2f}]")

    # Apply scaling
    scale = (alpha_2km / ALPHA_GLOBAL).astype(np.float64)
    comp_field = comp * scale  # NaN propagates correctly because alpha is filled

    # Compare exposure
    exp_base = np.isfinite(comp) & (comp >= EXPOSURE_THRESHOLD_M)
    exp_field = np.isfinite(comp_field) & (comp_field >= EXPOSURE_THRESHOLD_M)
    n_base = int(exp_base.sum())
    n_field = int(exp_field.sum())
    print(f"  exposed cells (>= {EXPOSURE_THRESHOLD_M} m, alpha=9 baseline):  {n_base:,}")
    print(f"  exposed cells (>= {EXPOSURE_THRESHOLD_M} m, alpha-field):       {n_field:,}  "
          f"(×{n_field/max(n_base,1):.2f})")

    # Cumulative compaction summed over exposed cells (rough magnitude)
    sum_base = float(np.nansum(np.where(exp_base, comp, 0.0)))
    sum_field = float(np.nansum(np.where(exp_field, comp_field, 0.0)))
    print(f"  cumulative compaction (in exposed cells, alpha=9): {sum_base:.2f}")
    print(f"  cumulative compaction (in exposed cells, alpha-field): {sum_field:.2f}  "
          f"(×{sum_field/max(sum_base,1e-6):.2f})")

    # Save the corrected raster for downstream re-runs
    comp_profile.update(dtype="float32", nodata=-9999.0, compress="deflate", predictor=3)
    with rasterio.open(OUT_TIF, "w", **comp_profile) as dst:
        dst.write(np.where(np.isfinite(comp_field),
                            comp_field, -9999.0).astype(np.float32), 1)
    print(f"  wrote {OUT_TIF.relative_to(REPO)}")

    summary = dict(
        threshold_m=EXPOSURE_THRESHOLD_M,
        alpha_global=ALPHA_GLOBAL,
        baseline=dict(
            exposed_cells_2km=n_base,
            cumulative_compaction_in_exposed=sum_base,
        ),
        alpha_field=dict(
            exposed_cells_2km=n_field,
            cumulative_compaction_in_exposed=sum_field,
            ratio_cell_count=n_field / max(n_base, 1),
            ratio_cumulative=sum_field / max(sum_base, 1e-6),
        ),
        notes=(
            "Exposure mask is comp >= 0.5 m at 2 km after applying alpha-"
            "field correction.  Cells outside the 3-sigma Mahalanobis "
            "envelope retain alpha=9 (global fallback), so the change in "
            "exposed-cell count is dominated by basins that fall in-"
            "distribution under the GP - primarily NCP, Indo-Gangetic, "
            "Nile, Mexico Valley.  Re-run compute_infrastructure_exposure"
            ".py against ensemble_cum_2100_ssp370_2km_alpha_field.tif to "
            "get country-level dollar rankings under the corrected "
            "exposure mask."
        ),
    )
    OUT_JSON.write_text(json.dumps(summary, indent=2))
    print(f"  wrote {OUT_JSON.relative_to(REPO)}")


if __name__ == "__main__":
    main()
