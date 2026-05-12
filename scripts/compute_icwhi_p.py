"""ICWHI-P: predictor-based alternative index.

Builds a single [0, 1] composite per land pixel from the four top-Gini
random-forest predictors:

    Net groundwater abstraction  (Gini 0.154)  -- risk-positive
    Aridity index                (Gini 0.092)  -- INVERTED (wetter -> lower risk)
    Irrigated area density       (Gini 0.064)  -- risk-positive
    Distance to rivers           (Gini 0.063)  -- risk-positive (less recharge)

Method
------
1. Load each predictor at the native 2 km grid (7500 x 18000).
2. Define land mask as pixels that are valid in every predictor raster.
3. Per-predictor percentile-rank across all land pixels: each value is
   mapped to its rank / N in [0, 1].  Aridity is inverted via
   (1 - percentile) so higher aridity (lower P/PET) -> higher risk.
4. Weighted mean using Gini importances renormalised to sum to 1:
       w = [0.154, 0.092, 0.064, 0.063] / 0.373
         = [0.4128, 0.2466, 0.1716, 0.1689]
5. Output the continuous ICWHI-P raster plus a quartile-binned category
   raster (MODERATE/ELEVATED/HIGH/CRITICAL at 0.25 step).

Outputs
-------
  model_output/UQ/ICWHI_P.tif                   (float32, [0, 1], -9999 nodata)
  model_output/UQ/ICWHI_P_category.tif          (uint8, 0/1/2/3/4)
  model_output/UQ/icwhi_p_summary.json          (weights, basin stats)

Run
---
  python scripts/compute_icwhi_p.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import rasterio

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
from config import PREDICTORS_DIR

UQ_DIR = REPO / "model_output" / "UQ"
UQ_DIR.mkdir(parents=True, exist_ok=True)

# (filename, gini, invert)
PREDICTORS = [
    ("nag_mean_annual_2000_2009_2km.tif",   0.154, False),
    ("Aridity_Index.tif",                   0.092, True),
    ("Irrigated_Area_Density_meier.tif",    0.064, False),
    ("River_distance.tif",                  0.063, False),
]

# Quartile bin edges, matching main-text Fig 6 categorisation.
CATEGORY_EDGES = [0.00, 0.25, 0.50, 0.75, 1.0001]
CATEGORY_NAMES = ["MODERATE", "ELEVATED", "HIGH", "CRITICAL"]

BASINS = [
    ("Central Valley",      -122.5, 35.0, -119.0, 40.5),
    ("High Plains",         -104.0, 32.0,  -97.0, 43.0),
    ("Mexico City Basin",    -99.5, 19.0,  -98.5, 20.0),
    ("Mississippi Embayment", -93.0, 32.0, -88.0, 37.0),
    ("Nile Delta",            30.0, 30.0,   32.5, 32.0),
    ("Arabian",               40.0, 20.0,   55.0, 30.0),
    ("Iran Central",          48.0, 29.0,   60.0, 38.0),
    ("North-west Sahara",     -3.0, 28.0,   10.0, 34.0),
    ("Indo-Gangetic",         73.0, 22.0,   90.0, 32.0),
    ("North China Plain",    113.0, 34.0,  120.0, 41.0),
]


def _load_masked(path: Path) -> tuple[np.ndarray, object]:
    with rasterio.open(path) as src:
        arr = src.read(1).astype(np.float64)
        nd = src.nodata
        profile = src.profile
    if nd is not None:
        arr = np.where(arr == nd, np.nan, arr)
    # A few rasters encode absurd sentinels (e.g. 3.4e38 for nag).
    arr = np.where(np.abs(arr) > 1e18, np.nan, arr)
    return arr, profile


def _percentile_rank(arr: np.ndarray, land_mask: np.ndarray) -> np.ndarray:
    """Map raster values to percentile in [0, 1] computed on the land mask."""
    out = np.full(arr.shape, np.nan, dtype=np.float32)
    vals = arr[land_mask]
    # Handle possible NaNs inside land mask conservatively.
    finite_mask = np.isfinite(vals)
    finite_vals = vals[finite_mask]
    if finite_vals.size == 0:
        return out
    # argsort-based rank
    order = np.argsort(finite_vals, kind="stable")
    ranks = np.empty(finite_vals.size, dtype=np.float64)
    ranks[order] = np.arange(1, finite_vals.size + 1)
    percentile = (ranks - 0.5) / finite_vals.size  # (rank - 0.5) / N in (0, 1)
    out_land = np.full(vals.size, np.nan, dtype=np.float32)
    out_land[finite_mask] = percentile.astype(np.float32)
    out[land_mask] = out_land
    return out


def _categorise(arr: np.ndarray) -> np.ndarray:
    cat = np.zeros(arr.shape, dtype=np.uint8)
    finite = np.isfinite(arr)
    digits = np.digitize(arr, CATEGORY_EDGES[1:-1])
    cat[finite] = digits[finite] + 1  # 1..4
    return cat


def _bbox_slice(transform, shape, lon_min, lat_min, lon_max, lat_max):
    col_min = int(max(0, (lon_min - transform.c) / transform.a))
    col_max = int(min(shape[1], (lon_max - transform.c) / transform.a))
    row_min = int(max(0, (lat_max - transform.f) / transform.e))
    row_max = int(min(shape[0], (lat_min - transform.f) / transform.e))
    return slice(row_min, row_max), slice(col_min, col_max)


def main():
    weights_raw = np.array([p[1] for p in PREDICTORS], dtype=np.float64)
    weights = weights_raw / weights_raw.sum()
    print("[ICWHI-P] weights:")
    for (fn, g, inv), w in zip(PREDICTORS, weights):
        print(f"  {fn:<40s}  gini={g:.3f}  weight={w:.4f}  invert={inv}")

    print("[ICWHI-P] loading predictors")
    arrs = []
    profile_ref = None
    for fn, _, _ in PREDICTORS:
        path = Path(PREDICTORS_DIR) / fn
        arr, prof = _load_masked(path)
        arrs.append(arr)
        if profile_ref is None:
            profile_ref = prof
    ref_shape = arrs[0].shape
    for a, (fn, _, _) in zip(arrs, PREDICTORS):
        if a.shape != ref_shape:
            raise RuntimeError(f"{fn} shape {a.shape} != reference {ref_shape}")

    # Land mask: pixel is land if ALL four predictors have finite values.
    land_mask = np.ones(ref_shape, dtype=bool)
    for a in arrs:
        land_mask &= np.isfinite(a)
    n_land = int(land_mask.sum())
    print(f"[ICWHI-P] land mask: {n_land:,} pixels "
          f"({100.0 * n_land / land_mask.size:.2f}% of global grid)")

    print("[ICWHI-P] computing percentile ranks")
    ranks = []
    for (fn, _, invert), arr in zip(PREDICTORS, arrs):
        r = _percentile_rank(arr, land_mask)
        if invert:
            r = np.where(np.isfinite(r), 1.0 - r, np.nan).astype(np.float32)
            print(f"  {fn:<40s}  inverted -> (1 - percentile)")
        ranks.append(r)

    print("[ICWHI-P] Gini-weighted mean combination")
    stack = np.stack(ranks, axis=0).astype(np.float32)
    w = weights.reshape(-1, 1, 1).astype(np.float32)
    icwhi_p = np.full(ref_shape, np.nan, dtype=np.float32)
    with np.errstate(invalid="ignore"):
        combined = (stack * w).sum(axis=0)
    icwhi_p[land_mask] = combined[land_mask]

    cat = _categorise(icwhi_p)
    hist = {name: int((cat == lvl).sum())
            for lvl, name in enumerate(CATEGORY_NAMES, start=1)}
    print("[ICWHI-P] category histogram (land-only):")
    for name, n in hist.items():
        print(f"    {name:<8s}  {n:>10,}  ({100.0 * n / max(n_land, 1):.2f}% of land)")

    # Write rasters
    cont_path = UQ_DIR / "ICWHI_P.tif"
    cat_path = UQ_DIR / "ICWHI_P_category.tif"

    prof_cont = dict(profile_ref)
    prof_cont.update(dtype="float32", count=1, nodata=-9999.0,
                     compress="lzw", tiled=False)
    # Drop block-size keys inherited from the source raster, which may
    # not satisfy GDAL's "multiple of 16" requirement for the LZW+tiled
    # TIFF we are writing here.
    for k in ("blockxsize", "blockysize"):
        prof_cont.pop(k, None)
    out_cont = np.where(np.isfinite(icwhi_p), icwhi_p, -9999.0).astype(np.float32)
    with rasterio.open(cont_path, "w", **prof_cont) as dst:
        dst.write(out_cont, 1)
    print(f"  wrote {cont_path.relative_to(REPO)}")

    prof_cat = dict(profile_ref)
    prof_cat.update(dtype="uint8", count=1, nodata=255,
                    compress="lzw", tiled=False)
    for k in ("blockxsize", "blockysize"):
        prof_cat.pop(k, None)
    with rasterio.open(cat_path, "w", **prof_cat) as dst:
        dst.write(cat, 1)
    print(f"  wrote {cat_path.relative_to(REPO)}")

    # Per-basin diagnostics
    transform = profile_ref["transform"]
    basin_out = {}
    print("[ICWHI-P] per-basin means")
    for name, lo, la, loM, laM in BASINS:
        rs, cs = _bbox_slice(transform, ref_shape, lo, la, loM, laM)
        vals = icwhi_p[rs, cs]
        finite = np.isfinite(vals)
        if not finite.any():
            continue
        mean = float(np.nanmean(vals))
        crit_frac = float(((cat[rs, cs] == 4) & finite).sum() / finite.sum())
        basin_out[name] = dict(mean=mean, critical_fraction=crit_frac,
                               n_land=int(finite.sum()))
        print(f"  {name:<22s}  mean={mean:.3f}  critical_frac={crit_frac:.3f}")

    summary = dict(
        weights_raw=weights_raw.tolist(),
        weights_normalised=weights.tolist(),
        predictors=[p[0] for p in PREDICTORS],
        inverted=[p[2] for p in PREDICTORS],
        n_land_pixels=n_land,
        category_histogram=hist,
        basins=basin_out,
        notes=(
            "Percentile-rank per predictor over the common-valid land "
            "domain; Gini-weighted mean; aridity inverted (UNEP P/PET "
            "convention, higher = wetter, so risk := 1 - percentile)."
        ),
    )
    (UQ_DIR / "icwhi_p_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"  wrote {(UQ_DIR / 'icwhi_p_summary.json').relative_to(REPO)}")


if __name__ == "__main__":
    main()
