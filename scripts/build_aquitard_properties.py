"""Precompute aquitard property rasters for the consolidation model.

Writes four 2 km GeoTIFFs to ``<CACHE>/aquitard_props/``:

    b.tif       — drainable aquitard thickness (m), clipped to [5, 300].
    Sskv.tif    — inelastic specific storage (1/m), Hoffmann 2003 lookup.
    Sske.tif    — elastic specific storage   (1/m), Hoffmann 2003 lookup.
    tau_b.tif   — Riley drainage timescale (yr).

All output rasters share the grid, CRS and nodata of the reference
predictor ``Normalized_clay_indicator.tif``.  Applied lithology mask is
the existing aquitard-eligibility criterion from
``scripts/lithology_extent_mask.py`` (clay-indicator > 0.15 and
confining flag > 0.5 → ~2.84% of land).  Cells outside the mask are set
to NaN so downstream physics scripts can skip them cleanly.

The outputs are deterministic and re-runnable in ~3 minutes.

Usage:
    python scripts/build_aquitard_properties.py
    python scripts/build_aquitard_properties.py --kv 5e-10   # sensitivity
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import rasterio

# Allow ``import src.consolidation`` when running as a script from the repo.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config import PREDICTORS_DIR, _CACHE  # noqa: E402
from src.consolidation import (  # noqa: E402
    KV_DEFAULT,
    drainage_timescale,
    skeletal_storage_from_litho,
)

OUTPUT_DIR = _CACHE / "aquitard_props"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

CLAY_INDICATOR = PREDICTORS_DIR / "Normalized_clay_indicator.tif"
CONFINING = PREDICTORS_DIR / "Confining_layers.tif"
CLAY_THICKNESS = PREDICTORS_DIR / "Clay_Thickness.tif"
SEDIMENT_THICKNESS = PREDICTORS_DIR / "Global_Sediment_Thickness.tif"

# Aquitard-eligibility thresholds; consistent with lithology_extent_mask.py.
CLAY_THRESHOLD = 0.15
CONFINING_THRESHOLD = 0.5

# Thickness clip (Zamrsky 2018-style): below 5 m the Terzaghi continuum
# model loses meaning; above 300 m, single-layer b is unrealistic and
# drainage is effectively infinite.
B_MIN = 5.0
B_MAX = 300.0


def _read(path: Path) -> tuple[np.ndarray, dict]:
    with rasterio.open(path) as src:
        arr = src.read(1).astype(np.float32)
        profile = src.profile.copy()
        nd = src.nodata
    if nd is not None:
        arr = np.where(arr == nd, np.nan, arr)
    return arr, profile


def _write(path: Path, arr: np.ndarray, ref_profile: dict) -> None:
    profile = ref_profile.copy()
    profile.update(dtype="float32", count=1, nodata=np.float32(-9999.0),
                   compress="deflate", predictor=3, tiled=True,
                   blockxsize=512, blockysize=512)
    out = np.where(np.isfinite(arr), arr, -9999.0).astype(np.float32)
    with rasterio.open(path, "w", **profile) as dst:
        dst.write(out, 1)
    print(f"    wrote {path}  ({out.nbytes / 1e6:.1f} MB)")


def build(kv: float = KV_DEFAULT) -> None:
    print(f"Reading predictors from {PREDICTORS_DIR} ...")
    clay, prof_ref = _read(CLAY_INDICATOR)
    conf, _ = _read(CONFINING)
    thick_clay, _ = _read(CLAY_THICKNESS)
    thick_sed, _ = _read(SEDIMENT_THICKNESS)

    if clay.shape != conf.shape:
        raise ValueError(
            f"Grid mismatch: clay {clay.shape} vs confining {conf.shape}"
        )

    # Aquitard-eligibility mask: clay-rich AND confining-present.
    eligible = (clay > CLAY_THRESHOLD) & (conf > CONFINING_THRESHOLD)
    eligible &= np.isfinite(clay) & np.isfinite(conf)
    print(f"  eligible cells: {eligible.sum():,} / {eligible.size:,} "
          f"({100 * eligible.mean():.2f}%)")

    # b: the drainable-aquitard thickness is the larger of (i) the
    # measured clay-layer thickness and (ii) the clay-fraction-weighted
    # sediment column.  The global predictor rasters cap out at ~35 m
    # (Clay_Thickness) and 50 m (Global_Sediment_Thickness), which
    # underestimates deep subsidence basins (Central Valley ~400 m,
    # Mexico City ~500 m); this cap is acknowledged as a known
    # limitation and explored via the tau_b +-50% sensitivity.
    clay_weighted_sed = clay * np.where(np.isfinite(thick_sed), thick_sed, 0.0)
    clay_thick_safe = np.where(np.isfinite(thick_clay), thick_clay, 0.0)
    b = np.fmax(clay_thick_safe, clay_weighted_sed)
    b = np.clip(b, B_MIN, B_MAX).astype(np.float32)
    b = np.where(eligible, b, np.nan)

    # Sskv, Sske from clay+confining lookup.
    sskv, sske = skeletal_storage_from_litho(clay, conf)
    sskv = np.where(eligible, sskv, np.nan)
    sske = np.where(eligible, sske, np.nan)

    # tau_b in years.
    tau = drainage_timescale(b, sskv, Kv=kv)
    tau = np.where(eligible, tau, np.nan)

    # Print a quick diagnostic histogram summary.
    for name, arr in [("b [m]", b), ("Sskv [1/m]", sskv),
                      ("Sske [1/m]", sske), ("tau_b [yr]", tau)]:
        v = arr[np.isfinite(arr)]
        if v.size:
            print(
                f"  {name:14s}  median={np.median(v):.3g}  "
                f"p05={np.percentile(v, 5):.3g}  "
                f"p95={np.percentile(v, 95):.3g}  "
                f"n={v.size:,}"
            )

    print(f"Writing to {OUTPUT_DIR} ...")
    _write(OUTPUT_DIR / "b.tif", b, prof_ref)
    _write(OUTPUT_DIR / "Sskv.tif", sskv, prof_ref)
    _write(OUTPUT_DIR / "Sske.tif", sske, prof_ref)
    _write(OUTPUT_DIR / "tau_b.tif", tau, prof_ref)
    print("Done.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--kv", type=float, default=KV_DEFAULT,
        help=f"Vertical hydraulic conductivity (m/s), default {KV_DEFAULT:g}.",
    )
    args = parser.parse_args()
    build(kv=args.kv)


if __name__ == "__main__":
    main()
