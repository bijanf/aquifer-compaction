"""Cascade the GP-built 0.5 deg alpha field through every headline output.

Phase 2 of the regional-alpha overhaul.  Reads the alpha field built by
``build_alpha_field.py`` and applies it cell-by-cell to:
  - 1901-2014 cumulative loss raster
  - 2010-2014 mean rate raster
  - 3 SSP cumulative-2100 rasters (ssp126, ssp370, ssp585)

For each, reports old (alpha=9 calibrated) total, new (alpha-field
calibrated) total, factor change, and the 95% CI from the GP
uncertainty.

Outputs
-------
- model_output/physics/headline_under_alpha_field.json
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import rasterio
from rasterio.enums import Resampling

REPO = Path(__file__).resolve().parents[1]
PHYS_DIR = REPO / "model_output" / "physics"
ALPHA_FIELD_TIF = PHYS_DIR / "alpha_field_0.5deg.tif"
ALPHA_UNC_TIF = PHYS_DIR / "alpha_field_uncertainty_0.5deg.tif"

ALPHA_GLOBAL = 9.0
TARGET_SHAPE = (360, 720)


def _read_aligned(path: Path) -> np.ndarray:
    with rasterio.open(path) as src:
        if src.shape != TARGET_SHAPE:
            arr = src.read(1, out_shape=TARGET_SHAPE,
                            resampling=Resampling.average).astype(np.float64)
        else:
            arr = src.read(1).astype(np.float64)
        nd = src.nodata
    if nd is not None:
        arr = np.where(arr == nd, np.nan, arr)
    return arr


def _summary(loss_arr, alpha_field, alpha_unc):
    """Compute old vs new total + 95% CI on the new total.

    Cells where the GP could not predict (predictor stack incomplete)
    fall back to alpha=ALPHA_GLOBAL so they are included in the
    summation rather than silently dropped.
    """
    alpha_filled = np.where(np.isfinite(alpha_field), alpha_field, ALPHA_GLOBAL)
    unc_filled = np.where(np.isfinite(alpha_unc), alpha_unc, 0.0)
    valid = np.isfinite(loss_arr)
    old_total = float(np.nansum(loss_arr))
    scale = alpha_filled / ALPHA_GLOBAL
    new_total = float(np.nansum(np.where(valid, loss_arr * scale, 0.0)))
    # Per-cell uncertainty on alpha propagates linearly to new_total.
    # Var(new) = sum( loss^2 * Var(alpha)/alpha_global^2 )
    # 95% CI half-width per cell = 1.96 * sigma_log -> linear approx
    # alpha_unc TIF stored the upper-side 95% CI half-width (alpha-space)
    var_total = float(
        np.nansum((np.where(valid, loss_arr, 0.0) ** 2)
                  * (unc_filled ** 2) / ALPHA_GLOBAL ** 2)
    )
    sigma_total = var_total ** 0.5
    ci_low = new_total - 1.0 * sigma_total
    ci_hi = new_total + 1.0 * sigma_total
    loss_w = np.abs(np.where(valid, loss_arr, 0.0))
    if loss_w.sum() > 0:
        loss_weighted_alpha = float(np.nansum(loss_w * alpha_filled) / loss_w.sum())
    else:
        loss_weighted_alpha = float("nan")
    return dict(
        old_total=old_total,
        new_total=new_total,
        ratio=new_total / old_total if old_total else float("nan"),
        ci_lo=ci_low,
        ci_hi=ci_hi,
        loss_weighted_alpha=loss_weighted_alpha,
    )


def main() -> None:
    print("=== Cascade alpha field through headline outputs ===")
    alpha_field = _read_aligned(ALPHA_FIELD_TIF)
    alpha_unc = _read_aligned(ALPHA_UNC_TIF)
    print(f"  alpha field median {np.nanmedian(alpha_field):.2f}, "
          f"5-95 [{np.nanpercentile(alpha_field, 5):.2f}, "
          f"{np.nanpercentile(alpha_field, 95):.2f}]")

    rasters = [
        ("hindcast_cumulative",
         PHYS_DIR / "hindcast" / "cumulative_loss_1901_2014_mean.tif"),
        ("hindcast_rate_2010_2014",
         PHYS_DIR / "hindcast" / "rate_2010_2014_mean.tif"),
        ("ssp126_cumulative_2100",
         PHYS_DIR / "ssp" / "ensemble_cum_2100_ssp126.tif"),
        ("ssp370_cumulative_2100",
         PHYS_DIR / "ssp" / "ensemble_cum_2100_ssp370.tif"),
        ("ssp585_cumulative_2100",
         PHYS_DIR / "ssp" / "ensemble_cum_2100_ssp585.tif"),
    ]

    results = {}
    for name, path in rasters:
        if not path.exists():
            print(f"  skipping {name}: {path} missing")
            continue
        loss = _read_aligned(path)
        s = _summary(loss, alpha_field, alpha_unc)
        results[name] = s
        print(f"\n  {name}:")
        print(f"    alpha=9 calibrated: {s['old_total']:.2f}")
        print(f"    alpha-field:        {s['new_total']:.2f}  "
              f"(×{s['ratio']:.2f}; ⟨α⟩={s['loss_weighted_alpha']:.2f})")
        print(f"    1-sigma envelope:   [{s['ci_lo']:.2f}, {s['ci_hi']:.2f}]")

    out_path = PHYS_DIR / "headline_under_alpha_field.json"
    out_path.write_text(json.dumps(results, indent=2))
    print(f"\n  wrote {out_path.relative_to(REPO)}")


if __name__ == "__main__":
    main()
