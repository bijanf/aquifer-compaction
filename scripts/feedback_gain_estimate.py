"""Positive-feedback gain from storage-coefficient erosion (Reviewer-extension).

Mechanism: as inelastic compaction accumulates, each unit of remaining
aquitard column loses some of its drainable porosity (volumetric strain) and
its inelastic specific storage Sskv falls.  The same head decline therefore
drives a larger fractional storage release, which closes a positive feedback
loop:
        less water → more drawdown → more compaction → less buffer → more drawdown ...

For a one-pass analytical estimate we use the pre-existing 5-GCM ensemble-mean
cumulative inelastic compaction Δb_inel(2014) and the spatially varying
aquitard column b, porosity n(clay), and inelastic fraction f_inel as carried
by the calibration.  The first-order feedback gain per cell is

        G ≈ 1 / (1 - n · f_inel · (Δb_inel / b))

so cells that have already lost a sizeable fraction of their drainable
porosity see proportionally amplified future compaction for the same head
decline.

Inputs (all pre-computed):
    model_output/physics/hindcast/cumulative_loss_1901_2014_mean.tif
        → Δb_inel(2014) at 0.5 deg, metres (5-GCM ensemble mean).
    aquitard_props/b.tif → b at 2 km, metres (median 18.6 m).

Outputs:
    model_output/physics/feedback/feedback_gain_summary.json
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import rasterio
from rasterio.enums import Resampling

REPO = Path(__file__).resolve().parents[1]
import sys
sys.path.insert(0, str(REPO))
from config import _CACHE  # noqa: E402

CUM_PATH = REPO / "model_output" / "physics" / "hindcast" / "cumulative_loss_1901_2014_mean.tif"
B_PATH = _CACHE / "aquitard_props" / "b.tif"
OUT_DIR = REPO / "model_output" / "physics" / "feedback"
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT = OUT_DIR / "feedback_gain_summary.json"

# Effective porosity (Freeze & Cherry 1979 Table 2.4 with clay-frac scaling).
# We use the population-mean values from the WHI conversion.
N_MEAN = 0.30
F_INEL = 0.5  # mid-range inelastic fraction


def _resample_to_halfdeg(arr: np.ndarray, src_tf, src_crs) -> np.ndarray:
    """Resample a 2 km raster (NaN-flagged for nodata) to 0.5 deg average."""
    from rasterio.warp import reproject
    H, W = 360, 720
    dst_tf = rasterio.transform.from_bounds(-180, -90, 180, 90, W, H)
    dst = np.full((H, W), np.nan, dtype=np.float32)
    reproject(
        source=arr,
        destination=dst,
        src_transform=src_tf, src_crs=src_crs,
        dst_transform=dst_tf, dst_crs=src_crs,
        resampling=Resampling.average,
        src_nodata=np.nan, dst_nodata=np.nan,
    )
    return dst


def main() -> None:
    print(f"Loading cumulative compaction: {CUM_PATH}")
    with rasterio.open(CUM_PATH) as src:
        cum = src.read(1).astype(np.float32)
        cum_tf = src.transform
        cum_crs = src.crs
        cum_nd = src.nodata
    cum = np.where(np.isfinite(cum) & (cum != cum_nd) & (cum > -1000), cum, np.nan)

    print(f"Loading b raster: {B_PATH}")
    with rasterio.open(B_PATH) as src:
        b_2km = src.read(1).astype(np.float32)
        b_tf = src.transform
        b_crs = src.crs
        nodata = src.nodata
    # Mask sentinel values before resampling so nodata cells do not
    # poison the area-weighted mean.
    b_2km = np.where(np.isfinite(b_2km) & (b_2km > 0) & (b_2km != nodata), b_2km, np.nan)
    b_hd = _resample_to_halfdeg(b_2km, b_tf, b_crs)
    b_hd = np.where(np.isfinite(b_hd) & (b_hd > 0), b_hd, np.nan)

    valid = np.isfinite(cum) & np.isfinite(b_hd) & (b_hd > 0)
    print(f"valid 0.5 deg cells: {valid.sum()}")

    # Per-cell strain fraction and feedback gain.
    strain = N_MEAN * F_INEL * (cum / b_hd)
    strain = np.where(valid, np.clip(strain, 0.0, 0.95), np.nan)
    gain = 1.0 / (1.0 - strain)

    pos = strain[valid] > 0
    summary = {
        "valid_cells": int(valid.sum()),
        "cells_with_positive_strain": int(pos.sum()),
        "strain_pct": {
            "median": float(np.nanmedian(strain[valid][pos]) * 100),
            "p90": float(np.nanpercentile(strain[valid][pos], 90) * 100),
            "p99": float(np.nanpercentile(strain[valid][pos], 99) * 100),
            "max": float(np.nanmax(strain[valid][pos]) * 100),
        },
        "gain": {
            "median": float(np.nanmedian(gain[valid][pos])),
            "p90": float(np.nanpercentile(gain[valid][pos], 90)),
            "p99": float(np.nanpercentile(gain[valid][pos], 99)),
            "max": float(np.nanmax(gain[valid][pos])),
            "global_area_weighted_mean": None,  # filled below
        },
        "notes": (
            f"Feedback gain G = 1 / (1 - n*f_inel*Δb_inel/b) per 0.5 deg cell. "
            f"n={N_MEAN}, f_inel={F_INEL} (Freeze & Cherry 1979 mid-range). "
            "Δb_inel is the 5-GCM ensemble-mean cumulative inelastic "
            "compaction over 1901-2014.  Strain capped at 0.95 to avoid "
            "singularity.  This is a per-cell first-order amplification "
            "factor on FUTURE compaction at the same head decline; the "
            "global mean is dominated by cells with small strain."
        ),
    }

    # Area-weighted mean using cell-area approximation.
    lat_centres = np.linspace(89.75, -89.75, 360)
    cos_lat = np.cos(np.deg2rad(lat_centres))[:, None]
    weights = np.broadcast_to(cos_lat, (360, 720)).astype(np.float32)
    weights = np.where(valid, weights, 0.0)
    aw_mean = float(np.nansum(gain * weights) / weights.sum())
    summary["gain"]["global_area_weighted_mean"] = aw_mean

    OUT.write_text(json.dumps(summary, indent=2))
    print(f"\nWrote {OUT}\n")
    for k, v in summary["strain_pct"].items():
        print(f"  strain {k:>6s}: {v:.2f}%")
    print(f"  gain  median:           {summary['gain']['median']:.3f}")
    print(f"  gain  p90:              {summary['gain']['p90']:.3f}")
    print(f"  gain  p99:              {summary['gain']['p99']:.3f}")
    print(f"  gain  max:              {summary['gain']['max']:.3f}")
    print(f"  gain  global area-mean: {aw_mean:.4f}")


if __name__ == "__main__":
    main()
