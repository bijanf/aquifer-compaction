"""Apply the GP-built 0.5 deg alpha field to the per-GCM delta_inel(2014)
fields and report the resulting union-of-GCMs breach mask + fraction.

Mirrors compute_alpha_reweighted_breach.py but with a smooth alpha field
rather than the 5-basin polygon scheme.

Outputs
-------
- model_output/physics/breach_under_alpha_field.json
- model_output/physics/breach_under_alpha_field.npz
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import rasterio
import xarray as xr

REPO = Path(__file__).resolve().parents[1]
PHYS_DIR = REPO / "model_output" / "physics"
STATE_DIR = PHYS_DIR / "hindcast" / "state_2014"
ALPHA_FIELD_TIF = PHYS_DIR / "alpha_field_0.5deg.tif"

INEL_FLOOR_M = 1.0e-4         # matches compute_tic.py
ALPHA_GLOBAL = 9.0
TOTAL_AQUITARD_ELIGIBLE = 10857
GCMS = ["GFDL-ESM4", "IPSL-CM6A-LR", "MPI-ESM1-2-HR", "MRI-ESM2-0", "UKESM1-0-LL"]


def _load_per_gcm():
    out = {}
    for gcm in GCMS:
        p = STATE_DIR / f"{gcm}.nc"
        if not p.exists():
            continue
        ds = xr.open_dataset(p)
        out[gcm] = ds["delta_inel"].values
        ds.close()
    return out


def _load_eligible():
    mask = np.zeros((360, 720), dtype=bool)
    for gcm in GCMS:
        p = STATE_DIR / f"{gcm}.nc"
        if not p.exists():
            continue
        ds = xr.open_dataset(p)
        di = ds["delta_inel"].values
        de = ds["delta_elas"].values
        ds.close()
        m = np.isfinite(di) & np.isfinite(de) & (
            (np.abs(di) > 1e-9) | (np.abs(de) > 1e-9)
        )
        mask = mask | m
    return mask


def main() -> None:
    print("=== Breach mask under GP regional-alpha field ===")
    with rasterio.open(ALPHA_FIELD_TIF) as src:
        alpha_field = src.read(1).astype(np.float64)
        nd = src.nodata
    if nd is not None:
        alpha_field = np.where(alpha_field == nd, np.nan, alpha_field)
    # Cells where GP didn't predict get the global alpha fallback
    alpha_filled = np.where(np.isfinite(alpha_field), alpha_field, ALPHA_GLOBAL)

    per_gcm = _load_per_gcm()
    eligible = _load_eligible()
    print(f"  loaded {len(per_gcm)} GCMs, {int(eligible.sum()):,} eligible cells")
    print(f"  alpha field median (global) = "
          f"{np.nanmedian(alpha_filled):.2f}")

    # Apply scaling and take union of GCMs
    scale = (alpha_filled / ALPHA_GLOBAL).astype(np.float32)
    union_field = np.zeros(eligible.shape, dtype=bool)
    for gcm, di in per_gcm.items():
        scaled = di * scale
        union_field = union_field | (scaled > INEL_FLOOR_M)
    breach_field = (union_field & eligible).astype(np.uint8)
    n_breach_field = int(breach_field.sum())
    frac_field = n_breach_field / TOTAL_AQUITARD_ELIGIBLE
    print(f"  breach (GP alpha field): {n_breach_field:,}  "
          f"({100*frac_field:.1f}%)")

    # Reference: alpha=9 baseline
    union_base = np.zeros(eligible.shape, dtype=bool)
    for di in per_gcm.values():
        union_base = union_base | (di > INEL_FLOOR_M)
    breach_base = (union_base & eligible).astype(np.uint8)
    n_breach_base = int(breach_base.sum())
    frac_base = n_breach_base / TOTAL_AQUITARD_ELIGIBLE
    print(f"  breach (alpha=9 baseline):  {n_breach_base:,}  "
          f"({100*frac_base:.1f}%)")

    summary = dict(
        denominator_reference=TOTAL_AQUITARD_ELIGIBLE,
        baseline_alpha9=dict(
            n_breached=n_breach_base,
            fraction_breached=frac_base,
        ),
        alpha_field=dict(
            n_breached=n_breach_field,
            fraction_breached=frac_field,
            ratio_vs_baseline=frac_field / frac_base if frac_base else float("nan"),
        ),
        notes=(
            "GP-field breach uses the 12-basin Mahalanobis-3sigma "
            "interpolated alpha field cell-by-cell on per-GCM delta_inel; "
            "cells outside 3sigma fall back to alpha=9.0.  Compares to the "
            "alpha=9 baseline that produces the manuscript headline 76.1%."
        ),
    )
    out_json = PHYS_DIR / "breach_under_alpha_field.json"
    out_json.write_text(json.dumps(summary, indent=2))
    print(f"\n  wrote {out_json.relative_to(REPO)}")
    np.savez_compressed(
        PHYS_DIR / "breach_under_alpha_field.npz",
        breach_alpha_field=breach_field,
        breach_baseline=breach_base,
        alpha_field=alpha_filled.astype(np.float32),
    )
    print(f"  wrote {(PHYS_DIR / 'breach_under_alpha_field.npz').relative_to(REPO)}")


if __name__ == "__main__":
    main()
