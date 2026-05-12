import os
"""Build training dataset for the XGBoost emulator of the consolidation model.

Per (cell, GCM, SSP) example, features:
  - aquitard: b, Sskv, Sske, tau_b (0.5 deg, area-averaged from 2 km)
  - alpha calibration: alpha_field
  - 2014 state (per GCM): h_eff, h_pc, delta_inel, delta_elas
  - GCM and SSP one-hot
  - latitude / longitude (cyclical encoding for GP-like spatial smoothing)

Target: cumulative inelastic compaction at 2100 (delta_inel_2100, m)
sourced from model_output/physics/ssp/per_model/cumulative_2100_<gcm>_<ssp>.tif.

Output: model_output/emulator/training_dataset.parquet
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
import xarray as xr
from rasterio.warp import Resampling, reproject

REPO = Path(__file__).resolve().parents[1]
CACHE = Path(os.environ.get("MR_GWASSER_DATA", "./data"))
AQ_DIR = CACHE / "aquitard_props"
ALPHA_TIF = REPO / "model_output" / "physics" / "alpha_field_0.5deg.tif"
STATE_DIR = REPO / "model_output" / "physics" / "hindcast" / "state_2014"
PER_MODEL_DIR = REPO / "model_output" / "physics" / "ssp" / "per_model"
OUT_DIR = REPO / "model_output" / "emulator"
OUT_DIR.mkdir(parents=True, exist_ok=True)

GCMS = ["GFDL-ESM4", "IPSL-CM6A-LR", "MPI-ESM1-2-HR", "MRI-ESM2-0", "UKESM1-0-LL"]
SSPS = ["ssp126", "ssp370", "ssp585"]


def _read_to_halfdeg(path: Path) -> np.ndarray:
    """Read a raster and area-average to 0.5 deg global grid (360 x 720)."""
    with rasterio.open(path) as src:
        if src.shape == (360, 720):
            arr = src.read(1).astype(np.float32)
            nd = src.nodata
            if nd is not None:
                arr = np.where(arr == nd, np.nan, arr)
            return arr
        # Area-average from 2 km to 0.5 deg.
        src_arr = src.read(1).astype(np.float64)
        nd = src.nodata
        if nd is not None:
            src_arr = np.where(src_arr == nd, np.nan, src_arr)
        dst = np.full((360, 720), np.nan, dtype=np.float64)
        from rasterio.transform import from_origin
        dst_transform = from_origin(-180.0, 90.0, 0.5, 0.5)
        reproject(
            source=src_arr, destination=dst,
            src_transform=src.transform, src_crs=src.crs,
            dst_transform=dst_transform, dst_crs="EPSG:4326",
            resampling=Resampling.average, src_nodata=np.nan,
            dst_nodata=np.nan,
        )
        return dst.astype(np.float32)


def main() -> None:
    print("loading aquitard props...")
    b = _read_to_halfdeg(AQ_DIR / "b.tif")
    sskv = _read_to_halfdeg(AQ_DIR / "Sskv.tif")
    sske = _read_to_halfdeg(AQ_DIR / "Sske.tif")
    tau_b = _read_to_halfdeg(AQ_DIR / "tau_b.tif")
    print("loading alpha field...")
    alpha = _read_to_halfdeg(ALPHA_TIF)

    # Per-cell static feature stack (broadcast for every GCM x SSP).
    lat = np.linspace(89.75, -89.75, 360)
    lon = np.linspace(-179.75, 179.75, 720)
    lat2d, lon2d = np.meshgrid(lat, lon, indexing="ij")
    sin_lat = np.sin(np.deg2rad(lat2d)).astype(np.float32)
    cos_lon = np.cos(np.deg2rad(lon2d)).astype(np.float32)
    sin_lon = np.sin(np.deg2rad(lon2d)).astype(np.float32)

    rows = []
    for gcm in GCMS:
        state_fn = STATE_DIR / f"{gcm}.nc"
        if not state_fn.exists():
            print(f"  skip {gcm}: missing state_2014")
            continue
        ds = xr.open_dataset(state_fn)
        h_eff = ds["h_eff"].values.astype(np.float32)
        h_pc = ds["h_pc"].values.astype(np.float32)
        d_inel_2014 = ds["delta_inel"].values.astype(np.float32)
        d_elas_2014 = ds["delta_elas"].values.astype(np.float32)
        ds.close()

        for ssp in SSPS:
            tif = PER_MODEL_DIR / f"cumulative_2100_{gcm}_{ssp}.tif"
            if not tif.exists():
                print(f"  skip {gcm} {ssp}: missing target")
                continue
            target = _read_to_halfdeg(tif)
            # Eligibility: any cell where target is finite and aquitard
            # property is finite.  The reproject(average) operation can
            # mix the -9999 nodata sentinel from the 2 km source if the
            # destination cell straddles the land/water boundary, so we
            # additionally require physically plausible head values.
            ok = (np.isfinite(target) & np.isfinite(b)
                  & np.isfinite(sskv) & np.isfinite(h_eff)
                  & (b > 0) & (target > 0)
                  & (h_eff > -1000) & (h_eff < 5000)
                  & (h_pc > -1000) & (h_pc < 5000))
            if not ok.any():
                continue
            rows_gcm = pd.DataFrame({
                "gcm": gcm,
                "ssp": ssp,
                "lat": lat2d[ok].astype(np.float32),
                "lon": lon2d[ok].astype(np.float32),
                "sin_lat": sin_lat[ok],
                "cos_lon": cos_lon[ok],
                "sin_lon": sin_lon[ok],
                "b": b[ok],
                "Sskv": sskv[ok],
                "Sske": sske[ok] if np.isfinite(sske[ok]).all() else 0.0,
                "tau_b": tau_b[ok],
                "alpha": alpha[ok],
                "h_eff_2014": h_eff[ok],
                "h_pc_2014": h_pc[ok],
                "d_inel_2014": d_inel_2014[ok],
                "d_elas_2014": d_elas_2014[ok],
                "delta_inel_2100": target[ok],
            })
            rows.append(rows_gcm)
            print(f"  {gcm} {ssp}: {ok.sum():,} cells")

    df = pd.concat(rows, ignore_index=True)
    print(f"\ntotal training rows: {len(df):,}")
    out = OUT_DIR / "training_dataset.parquet"
    df.to_parquet(out, index=False)
    print(f"wrote {out.relative_to(REPO)} ({out.stat().st_size / 1e6:.1f} MB)")
    print(df.describe().T[["min", "mean", "max"]].round(4).to_string())


if __name__ == "__main__":
    main()
