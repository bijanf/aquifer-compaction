"""GRACE TWS trend vs modelled aquifer storage-capacity loss per basin (1 deg).

For each of thirteen major aquifer systems we aggregate the GRACE/GRACE-FO
2002-2019 liquid-water-equivalent (LWE) trend (cm/yr water-equivalent) and
the alpha-calibrated physics-model storage-capacity loss rate (cm/yr
water-equivalent) onto a common 1 deg grid, then report per-basin
summaries.

GRACE TWS trend is total water storage change (soil moisture + surface
water + groundwater, including both reversible dewatering and the
irreversible skeletal compaction that the physics model resolves).
Modelled storage-capacity loss is ONLY the inelastic part of the
groundwater signal.  The expected relationship is

    |capacity loss rate|  <=  |GRACE TWS trend|

with the ratio set by (i) aquitard compressibility and clay fraction,
(ii) degree of confinement, (iii) whether h_eff has breached the
preconsolidation threshold h_pc, and (iv) the reversible-to-irreversible
partitioning of the GRACE signal.

Inputs
------
- model_output/grace/grace_trend_2002_2019.tif       (0.5 deg, cm/yr w.e.)
- model_output/UQ/GLOBAL_storage_loss_FINAL_q50.tif  (2 km, m3/yr/pixel)

Outputs
-------
- model_output/grace/grace_vs_capacity_loss_basins.csv
- model_output/grace/grace_vs_capacity_loss_basins.json
- model_output/grace/grace_trend_1deg.tif
- model_output/grace/capacity_loss_1deg.tif  (cm/yr water-equivalent)

Run
---
  python scripts/compute_grace_vs_capacity_loss.py
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from rasterio.transform import Affine

REPO = Path(__file__).resolve().parent.parent
GRACE = REPO / "model_output" / "grace" / "grace_trend_2002_2019.tif"
CAP = REPO / "model_output" / "UQ" / "GLOBAL_storage_loss_FINAL_q50.tif"
OUT_DIR = REPO / "model_output" / "grace"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Thirteen major aquifer systems spanning all four physical archetypes.
# (name, lon_min, lat_min, lon_max, lat_max, archetype)
BASINS = [
    # Alluvial-plain irrigation belt
    ("Central Valley",        -122.5, 35.0, -119.0, 40.5, "alluvial"),
    ("High Plains",           -104.0, 32.0,  -97.0, 43.0, "alluvial"),
    ("Indo-Gangetic",           73.0, 22.0,   90.0, 32.0, "alluvial"),
    ("North China Plain",      113.0, 34.0,  120.0, 41.0, "alluvial"),
    ("Iran Central",            48.0, 29.0,   60.0, 38.0, "alluvial"),
    ("Arabian Shield",          40.0, 20.0,   55.0, 30.0, "alluvial"),
    ("Murray-Darling",         140.0,-37.0,  150.0,-29.0, "alluvial"),
    # Megacity endorheic
    ("Mexico Valley",         -100.5, 19.0,  -98.0, 20.8, "endorheic"),
    # Deltaic megacity
    ("Bengal Delta",            88.0, 21.5,   92.5, 25.5, "deltaic"),
    ("Nile Delta",              29.5, 30.0,   32.5, 32.5, "deltaic"),
    ("Java (Jakarta)",         106.3, -7.0,  107.5, -5.8, "deltaic"),
    # Fossil aquifer
    ("Nubian Sandstone",        22.0, 19.0,   34.0, 30.0, "fossil"),
    ("NW Sahara",                1.0, 28.0,   12.0, 35.0, "fossil"),
]


def _load(path: Path):
    with rasterio.open(path) as src:
        arr = src.read(1).astype(np.float64)
        nd = src.nodata
        transform = src.transform
        crs = src.crs
    if nd is not None:
        arr = np.where(arr == nd, np.nan, arr)
    return arr, transform, crs


def _cell_area_km2(lat_deg: np.ndarray, res_deg: float) -> np.ndarray:
    """Area (km^2) of a lat-lon cell at latitude lat_deg given square res_deg."""
    R = 6371.0088
    phi = np.deg2rad(lat_deg)
    dphi = np.deg2rad(res_deg)
    dlam = np.deg2rad(res_deg)
    # band area between phi-dphi/2 and phi+dphi/2
    area = R * R * dlam * (np.sin(phi + dphi / 2) - np.sin(phi - dphi / 2))
    return np.abs(area)


def aggregate_to_1deg_mean(arr05: np.ndarray) -> np.ndarray:
    """Aggregate a 0.5-deg field to 1 deg by nan-mean of the 2x2 block."""
    H, W = arr05.shape
    h1, w1 = H // 2, W // 2
    out = np.full((h1, w1), np.nan, dtype=np.float64)
    for di in range(2):
        for dj in range(2):
            sub = arr05[di:h1 * 2:2, dj:w1 * 2:2]
            # running nanmean accumulation
            pass
    blk = arr05[:h1 * 2, :w1 * 2].reshape(h1, 2, w1, 2)
    with np.errstate(invalid="ignore"):
        out = np.nanmean(blk, axis=(1, 3))
    return out


def aggregate_2km_sum_to_1deg(arr2km: np.ndarray) -> np.ndarray:
    """Sum a 0.02-deg field over 50x50 blocks to 1 deg (conservative)."""
    H, W = arr2km.shape  # 7500 x 18000
    h1, w1 = H // 50, 360  # 150 x 360 (covers 90N..-60N)
    blk = arr2km[:h1 * 50, :w1 * 50].reshape(h1, 50, w1, 50)
    with np.errstate(invalid="ignore"):
        out = np.where(np.isfinite(blk), blk, 0.0).sum(axis=(1, 3))
    return out


def bbox_to_1deg_indices(lo: float, la: float, loM: float, laM: float,
                         grid_lat_origin: float = 90.0,
                         grid_lon_origin: float = -180.0) -> tuple[int, int, int, int]:
    """Return (row0, row1, col0, col1) into a north-down 1 deg array."""
    r0 = int(math.floor(grid_lat_origin - laM))
    r1 = int(math.ceil(grid_lat_origin - la))
    c0 = int(math.floor(lo - grid_lon_origin))
    c1 = int(math.ceil(loM - grid_lon_origin))
    return r0, r1, c0, c1


def write_1deg_geotiff(path: Path, arr: np.ndarray, north_cap: float = 90.0,
                       south_cap: float = -60.0) -> None:
    """Write a 150x360 (or full 180x360) 1 deg GeoTIFF, EPSG:4326."""
    H, W = arr.shape
    transform = Affine(1.0, 0.0, -180.0, 0.0, -1.0, north_cap)
    profile = dict(
        driver="GTiff", height=H, width=W, count=1, dtype="float32",
        nodata=-9999.0, crs="EPSG:4326", transform=transform,
        compress="lzw", tiled=False,
    )
    arr_out = np.where(np.isfinite(arr), arr, -9999.0).astype(np.float32)
    with rasterio.open(path, "w", **profile) as dst:
        dst.write(arr_out, 1)


def main():
    print("[grace-vs-cap] loading GRACE trend (0.5 deg, cm/yr w.e.)")
    grace05, _, _ = _load(GRACE)
    print(f"  shape {grace05.shape}, valid {np.mean(np.isfinite(grace05)):.3f}")

    print("[grace-vs-cap] loading capacity-loss raster (2 km, m^3/yr/pixel)")
    cap2km, _, _ = _load(CAP)
    print(f"  shape {cap2km.shape}, n_valid {int(np.isfinite(cap2km).sum()):,}")

    print("[grace-vs-cap] aggregating GRACE to 1 deg (nanmean)")
    grace1 = aggregate_to_1deg_mean(grace05)  # 360 x 720 -> 180 x 360
    print(f"  1-deg shape {grace1.shape}")

    print("[grace-vs-cap] aggregating capacity loss to 1 deg (sum m^3/yr)")
    cap1_vol = aggregate_2km_sum_to_1deg(cap2km)  # 150 x 360
    # capacity-loss pads only to -60S; embed into full 180x360 with NaN below
    cap1 = np.full((180, 360), np.nan, dtype=np.float64)
    cap1[:150, :] = cap1_vol  # 90N .. -60S rows 0..149; below that -60S..-90S NaN

    # convert cap1 from m^3/yr/1-deg-cell to cm/yr water-equivalent
    lat_centers = 90.0 - 0.5 - np.arange(180)  # north-down
    area_km2 = _cell_area_km2(lat_centers, 1.0)  # 180 vector
    area_m2 = area_km2[:, None] * 1e6  # 180x1
    cap1_cmyr = np.where(
        np.isfinite(cap1) & (area_m2 > 0),
        cap1 / area_m2 * 100.0,  # m3/yr / m2 = m/yr -> *100 cm/yr
        np.nan,
    )

    print("[grace-vs-cap] per-basin aggregation")
    rows = []
    for name, lo, la, loM, laM, archetype in BASINS:
        r0, r1, c0, c1 = bbox_to_1deg_indices(lo, la, loM, laM)
        # GRACE: area-weighted mean of cm/yr
        g_box = grace1[r0:r1, c0:c1]
        a_box = np.broadcast_to(area_km2[r0:r1, None], g_box.shape)
        g_valid = np.isfinite(g_box)
        if g_valid.any():
            g_mean = float(np.nansum(g_box * a_box) / np.nansum(np.where(g_valid, a_box, 0.0)))
            g_n = int(g_valid.sum())
        else:
            g_mean = float("nan"); g_n = 0
        # Capacity loss: sum in km^3/yr + area-weighted mean cm/yr
        c_box_vol = cap1[r0:r1, c0:c1]
        c_sum_km3 = float(np.nansum(c_box_vol) * 1e-9)  # m3 -> km3
        basin_area_km2 = float(np.nansum(np.where(np.isfinite(c_box_vol), a_box, 0.0)))
        if basin_area_km2 > 0:
            c_mean_cmyr = c_sum_km3 * 1e9 / (basin_area_km2 * 1e6) * 100.0  # cm/yr
        else:
            c_mean_cmyr = float("nan")
        # GRACE volumetric (TWS) loss km^3/yr over the same footprint
        if g_valid.any():
            tws_km3 = float(np.nansum(g_box * a_box * 1e-2 * 1e-3))  # cm*km2 -> m*km2 -> km3
        else:
            tws_km3 = float("nan")
        ratio = (c_sum_km3 / -tws_km3) if (tws_km3 and tws_km3 < 0 and c_sum_km3 > 0) else float("nan")
        rows.append(dict(
            basin=name, archetype=archetype,
            lon_min=lo, lat_min=la, lon_max=loM, lat_max=laM,
            n_1deg_cells=g_n,
            grace_trend_cm_per_yr=g_mean,
            tws_loss_km3_per_yr=(-tws_km3 if np.isfinite(tws_km3) else float("nan")),
            capacity_loss_km3_per_yr=c_sum_km3,
            capacity_loss_cm_per_yr_we=c_mean_cmyr,
            capacity_fraction_of_tws=ratio,
        ))
        print(f"  {name:22s}  GRACE={g_mean:+.2f} cm/yr  "
              f"cap-loss={c_sum_km3:.3f} km3/yr  "
              f"({c_mean_cmyr:.2f} cm/yr w.e.)  ratio={ratio:.3f}")

    df = pd.DataFrame(rows)
    csv_path = OUT_DIR / "grace_vs_capacity_loss_basins.csv"
    df.to_csv(csv_path, index=False)
    print(f"[grace-vs-cap] wrote {csv_path.relative_to(REPO)}")

    json_path = OUT_DIR / "grace_vs_capacity_loss_basins.json"
    json_path.write_text(json.dumps(rows, indent=2))
    print(f"[grace-vs-cap] wrote {json_path.relative_to(REPO)}")

    # 1 deg rasters for the figure
    write_1deg_geotiff(OUT_DIR / "grace_trend_1deg.tif", grace1,
                       north_cap=90.0, south_cap=-90.0)
    write_1deg_geotiff(OUT_DIR / "capacity_loss_1deg.tif", cap1_cmyr,
                       north_cap=90.0, south_cap=-90.0)
    print(f"[grace-vs-cap] wrote grace_trend_1deg.tif, capacity_loss_1deg.tif")


if __name__ == "__main__":
    main()
