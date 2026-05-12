"""Regional-alpha reweighted breach fraction (reviewer-#1 response).

The headline ``76% already crossed'' figure (Fig 1, panel c) is computed
from the per-GCM ``delta_inel`` field at 2014, with a cell flagged as
``historically breached'' when its inelastic compaction exceeds
INEL_FLOOR_M = 0.1 mm and the union of the 5 GCMs' breach masks is
taken (scripts/compute_tic.py:56,116).

The peer review notes that the global calibration alpha = 9.0 is a
population mean; per-basin calibration yields alpha values spanning a
factor of ~25 (Central Valley 9.9, Iran 1.5, North China Plain 37,
Indo-Gangetic 31, Nile delta 29 -- see tables/regional_alpha.tex).
A single global alpha is appropriate for the *globally integrated rate*
(it matches Hasan 2017) but does not appropriately weight cell-level
claims.

Here we recompute the breach fraction under three reweighting schemes:

    1. Global alpha = 9.0   (baseline; the 76% headline).
    2. Regional alpha in the 5 anchor basins, global alpha elsewhere
       (mixed realistic scenario).
    3. Two extreme uniform-alpha scenarios:
       3a. alpha = 1.5  (Iran-uniform, lower bound on basin alpha).
       3b. alpha = 37   (NCP-uniform,  upper bound on basin alpha).

The breach criterion is ``delta_inel * (alpha_local / alpha_global) >
INEL_FLOOR_M'' on the GCM-union mask, exactly as in compute_tic.py but
with a per-cell alpha rescaling.

Outputs
-------
- model_output/physics/alpha_reweighted_breach.json
- model_output/physics/alpha_reweighted_breach.npz
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import xarray as xr
import rasterio
from rasterio.enums import Resampling

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

PHYS_DIR = REPO / "model_output" / "physics"
STATE_DIR = PHYS_DIR / "hindcast" / "state_2014"
TIC_NC = PHYS_DIR / "tic" / "tic_multi_ssp.nc"
OUT_DIR = PHYS_DIR
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Per scripts/compute_tic.py:56
INEL_FLOOR_M = 1.0e-4
GCMS = ["GFDL-ESM4", "IPSL-CM6A-LR", "MPI-ESM1-2-HR", "MRI-ESM2-0", "UKESM1-0-LL"]
TOTAL_AQUITARD_ELIGIBLE = 10857  # paper-text constant from make_narrative_fig1.py:79

ALPHA_GLOBAL = 9.0

# Per-basin alpha values from tables/regional_alpha.tex.  Bounding boxes
# are coarse hydrogeological footprints; the goal is to demonstrate the
# magnitude of alpha-driven uncertainty, not precise basin segmentation.
BASIN_ALPHA = [
    # name,                lon_min, lon_max, lat_min, lat_max, alpha
    ("Central Valley",       -122.5, -119.0,   35.0, 41.0,   9.9),
    ("Iran Central Plateau",   50.0,   60.0,   28.0, 38.0,   1.5),
    ("North China Plain",     113.0,  121.0,   34.0, 41.0,  37.0),
    ("Indo-Gangetic Plain",    70.0,   90.0,   22.0, 32.0,  31.0),
    ("Nile Delta",             29.0,   33.0,   29.0, 32.0,  29.0),
]


def _load_delta_inel_perGcm() -> dict[str, np.ndarray]:
    """Per-GCM delta_inel(2014) on the 0.5 deg physics grid (360x720)."""
    out = {}
    for gcm in GCMS:
        path = STATE_DIR / f"{gcm}.nc"
        if not path.exists():
            continue
        ds = xr.open_dataset(path)
        out[gcm] = ds["delta_inel"].values
        ds.close()
    if not out:
        raise FileNotFoundError(f"no state_2014 NetCDFs found under {STATE_DIR}")
    return out


def _load_aquitard_eligible() -> np.ndarray:
    """Aquitard-eligibility mask consistent with compute_tic.py.

    A cell is aquitard-eligible if any GCM's delta_inel(2014) or
    delta_elas(2014) shows a finite, nontrivial response.  We take the
    union of finite-response masks across the 5 GCMs.
    """
    mask = np.zeros((360, 720), dtype=bool)
    for gcm in GCMS:
        path = STATE_DIR / f"{gcm}.nc"
        if not path.exists():
            continue
        ds = xr.open_dataset(path)
        di = ds["delta_inel"].values
        de = ds["delta_elas"].values
        ds.close()
        m = np.isfinite(di) & np.isfinite(de) & (
            (np.abs(di) > 1e-9) | (np.abs(de) > 1e-9)
        )
        mask = mask | m
    return mask


def _build_alpha_field(alpha_global: float, basins: list, lon: np.ndarray,
                       lat: np.ndarray) -> np.ndarray:
    """Build the per-cell alpha field using rectangular bounding boxes."""
    field = np.full((lat.size, lon.size), alpha_global, dtype=np.float32)
    for name, lo_lo, lo_hi, la_lo, la_hi, alpha in basins:
        lon_sel = (lon >= lo_lo) & (lon <= lo_hi)
        lat_sel = (lat >= la_lo) & (lat <= la_hi)
        rows = np.where(lat_sel)[0]
        cols = np.where(lon_sel)[0]
        if rows.size == 0 or cols.size == 0:
            continue
        field[np.ix_(rows, cols)] = alpha
    return field


def _classify_breach(per_gcm_delta: dict[str, np.ndarray],
                      alpha_field: np.ndarray, alpha_global: float,
                      eligible: np.ndarray) -> np.ndarray:
    """Apply alpha rescaling, then take the union-of-GCMs breach mask.

    A cell is "breached" if any GCM's alpha-rescaled delta_inel exceeds
    INEL_FLOOR_M.  This matches compute_tic.py's union definition
    (compute_tic.py:144-147).
    """
    scale = (alpha_field / alpha_global).astype(np.float32)
    union = np.zeros(alpha_field.shape, dtype=bool)
    for gcm, di in per_gcm_delta.items():
        scaled = di * scale
        union = union | (scaled > INEL_FLOOR_M)
    return (union & eligible).astype(np.uint8)


def main() -> None:
    print("=== Regional-alpha reweighted breach fraction ===")
    per_gcm = _load_delta_inel_perGcm()
    eligible = _load_aquitard_eligible()
    n_eligible = int(eligible.sum())
    lat = np.linspace(89.75, -89.75, 360)
    lon = np.linspace(-179.75, 179.75, 720)
    print(f"  aquitard-eligible cells (union of GCMs, finite): {n_eligible:,}")
    # Use the manuscript-text constant for the breach-fraction denominator
    # to keep all reported percentages aligned with Fig 1c.
    denom = TOTAL_AQUITARD_ELIGIBLE
    print(f"  using denominator = {denom:,} (manuscript constant)")

    def _frac(mask: np.ndarray) -> tuple[int, float]:
        n = int(mask.sum())
        return n, n / denom

    # 1. Baseline (global alpha = 9.0).
    field_base = np.full((lat.size, lon.size), ALPHA_GLOBAL, dtype=np.float32)
    baseline = _classify_breach(per_gcm, field_base, ALPHA_GLOBAL, eligible)
    n_base, frac_base = _frac(baseline)
    print(f"  baseline (global alpha=9.0): {n_base:,} breached ({100*frac_base:.1f}%)")

    # 2. Regional-mixed.
    alpha_field = _build_alpha_field(ALPHA_GLOBAL, BASIN_ALPHA, lon, lat)
    mixed = _classify_breach(per_gcm, alpha_field, ALPHA_GLOBAL, eligible)
    n_mix, frac_mix = _frac(mixed)
    print(f"  regional-mixed: {n_mix:,} breached ({100*frac_mix:.1f}%)")

    # 3a. Iran-uniform.
    field_low = np.full((lat.size, lon.size), 1.5, dtype=np.float32)
    low = _classify_breach(per_gcm, field_low, ALPHA_GLOBAL, eligible)
    n_low, frac_low = _frac(low)
    print(f"  uniform alpha=1.5  (Iran extreme):  {n_low:,} breached "
          f"({100*frac_low:.1f}%)")

    # 3b. NCP-uniform.
    field_high = np.full((lat.size, lon.size), 37.0, dtype=np.float32)
    high = _classify_breach(per_gcm, field_high, ALPHA_GLOBAL, eligible)
    n_high, frac_high = _frac(high)
    print(f"  uniform alpha=37   (NCP extreme):   {n_high:,} breached "
          f"({100*frac_high:.1f}%)")

    summary = dict(
        n_aquitard_eligible_union=n_eligible,
        denominator_reference=denom,
        inel_floor_m=INEL_FLOOR_M,
        alpha_global=ALPHA_GLOBAL,
        baseline=dict(
            label="Global alpha = 9.0 (headline)",
            n_breached=n_base, fraction_breached=frac_base,
        ),
        regional_mixed=dict(
            label="Regional alpha in 5 anchor basins; 9.0 elsewhere",
            n_breached=n_mix, fraction_breached=frac_mix,
            basins=[dict(name=b[0], alpha=b[5],
                         lon_box=[b[1], b[2]], lat_box=[b[3], b[4]])
                    for b in BASIN_ALPHA],
        ),
        uniform_low=dict(
            label="Uniform alpha = 1.5 (Iran extreme; lower bound)",
            n_breached=n_low, fraction_breached=frac_low,
        ),
        uniform_high=dict(
            label="Uniform alpha = 37 (NCP extreme; upper bound)",
            n_breached=n_high, fraction_breached=frac_high,
        ),
        headline_string=(
            f"Under global alpha = {ALPHA_GLOBAL:.1f}, {100*frac_base:.0f}% of "
            f"aquitard-eligible cells are already breached.  Across the "
            f"factor-of-25 alpha range observed in the 5 anchor basins, "
            f"the breach fraction spans "
            f"{100*frac_low:.0f}-{100*frac_high:.0f}%; "
            f"the regional-mixed scheme yields {100*frac_mix:.0f}%."
        ),
    )
    out_path = OUT_DIR / "alpha_reweighted_breach.json"
    out_path.write_text(json.dumps(summary, indent=2))
    print(f"\n  wrote {out_path.relative_to(REPO)}")
    print(f"\n{summary['headline_string']}")

    # Also save the per-cell binary maps (baseline + regional-mixed) for
    # the companion plot script.
    np.savez_compressed(
        OUT_DIR / "alpha_reweighted_breach.npz",
        baseline=baseline.astype(np.uint8),
        regional_mixed=mixed.astype(np.uint8),
        uniform_low=low.astype(np.uint8),
        uniform_high=high.astype(np.uint8),
        alpha_field=alpha_field.astype(np.float32),
        lat=lat.astype(np.float32),
        lon=lon.astype(np.float32),
    )
    print(f"  wrote {(OUT_DIR / 'alpha_reweighted_breach.npz').relative_to(REPO)}")


if __name__ == "__main__":
    main()
