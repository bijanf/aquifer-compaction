"""Build the preconsolidation-head raster h_pc from an ISIMIP3b GHM's histsoc.

Per-cell temporal minimum of hydraulic head over the historical window
(default 1901-2014), ensemble-median across the 5 Tier-1 GCMs.  Writes
both native 0.5 deg (NetCDF) and 2 km predictor-grid (GeoTIFF) outputs.

Head conversion from ISIMIP3b ``groundwstor`` (kg m-2):

    h(x, t) = groundwstor(x, t) / (rho_w * S_y(x)) + h0

    rho_w  = 1000 kg m-3
    S_y    = uniform 0.12  (WGHM default, Mueller Schmied et al. 2021).
             TODO Week 2: swap in a spatially varying S_y from GLHYMPS 2.0
             or the predictor ``specific_yield.tif`` when available.
    h0     = 0  (arbitrary reference; h_pc is used relatively by the
                consolidation model, so the absolute offset cancels).

**GHM convention note.** WaterGAP2-2e reports ``groundwstor`` as a signed
anomaly (kg m-2); CWatM reports it as absolute mass (>=0).  Since h_pc is
the per-cell temporal *minimum* and the consolidation model uses
``h - h_pc`` (a difference), the absolute-vs-anomaly convention does NOT
affect the Terzaghi forcing.  The h_pc *values* themselves do differ in
sign offset between the two GHMs and must not be compared directly.

Usage:
    python scripts/build_preconsolidation_head.py                       # WaterGAP (default)
    python scripts/build_preconsolidation_head.py --ghm cwatm           # CWatM
    python scripts/build_preconsolidation_head.py --window 1960 2014
    python scripts/build_preconsolidation_head.py --sy 0.1
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import rasterio
import xarray as xr
from rasterio.transform import from_bounds
from rasterio.warp import Resampling, reproject

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import PREDICTORS_DIR, _CACHE  # noqa: E402

DERIVED_ROOT = Path(__file__).resolve().parents[1] / "data" / "derived"
DERIVED_ROOT.mkdir(parents=True, exist_ok=True)

GCMS = ["GFDL-ESM4", "IPSL-CM6A-LR", "MPI-ESM1-2-HR", "MRI-ESM2-0", "UKESM1-0-LL"]

RHO_W = 1000.0       # kg m-3
SY_DEFAULT = 0.12    # WGHM default specific yield
# IMPORTANT: kept in sync with physics_hindcast.py:SY_DEFAULT (same physical
# constant, reused for the unconfined fallback in both scripts). Any change
# here MUST be mirrored there or the hindcast and preconsolidation grids
# will diverge.

# Per-GHM paths + output naming. `watergap` keeps the historical filename
# (`h_pc_ensemble_median.nc`) for backward-compat with physics_hindcast.py
# and every downstream consumer; additional GHMs get an explicit suffix.
GHM_SPEC = {
    "watergap": {
        "heads_subdir": "heads",
        "out_stem": "h_pc_ensemble_median",
        "source_label": "ISIMIP3b WaterGAP2-2e groundwstor (histsoc, monthly->yearmean)",
        "long_name": "WaterGAP2-2e",
    },
    "cwatm": {
        "heads_subdir": "heads_cwatm",
        "out_stem": "h_pc_ensemble_median_cwatm",
        "source_label": "ISIMIP3b CWatM groundwstor (histsoc, monthly->yearmean)",
        "long_name": "CWatM",
    },
}


def _heads_root(ghm: str) -> Path:
    if ghm not in GHM_SPEC:
        raise ValueError(f"Unknown GHM {ghm!r}; choices: {sorted(GHM_SPEC)}")
    return _CACHE / "isimip3b" / GHM_SPEC[ghm]["heads_subdir"]


def _open_hist(gcm: str, ghm: str) -> xr.Dataset | None:
    path = _heads_root(ghm) / gcm / "historical_groundwstor_yearly.nc"
    if not path.exists():
        return None
    return xr.open_dataset(path, decode_times=False)


def _storage_to_head(storage_kg_m2: np.ndarray, sy: float) -> np.ndarray:
    """Convert groundwater storage (kg m-2) to head (m), relative reference."""
    storage_m = storage_kg_m2 / RHO_W                        # kg m-2 / kg m-3 = m
    with np.errstate(divide="ignore", invalid="ignore"):
        head_m = storage_m / sy
    return head_m.astype(np.float32)


def _time_slice(ds: xr.Dataset, start_year: int, end_year: int) -> np.ndarray:
    """Select a year range from a yearmean file using its internal time axis."""
    # ISIMIP3b files have time units like "days since 1901-01-01"; yearmean
    # produces one record per year.  The file covers 1901-2014 for our
    # staging -> direct index slicing by year offset is cheapest.
    stor = ds["groundwstor"].values  # (T, lat, lon)
    T = stor.shape[0]
    # Assume T annual records starting at 1901 (our staging window).
    file_start = 1901
    i0 = max(0, start_year - file_start)
    i1 = min(T, end_year - file_start + 1)
    if i0 >= i1:
        raise ValueError(
            f"Requested window {start_year}-{end_year} does not intersect the "
            f"staged data ({file_start}-{file_start + T - 1})."
        )
    return stor[i0:i1]


def build_hpc(
    window: tuple[int, int] = (1901, 2014),
    sy: float = SY_DEFAULT,
    ghm: str = "watergap",
) -> Path:
    start_year, end_year = window
    spec = GHM_SPEC[ghm]
    print(
        f"Building preconsolidation head from {spec['long_name']} over "
        f"{start_year}-{end_year}, S_y={sy}, N={len(GCMS)} GCMs.",
        flush=True,
    )

    per_gcm_mins: list[np.ndarray] = []
    template_ds: xr.Dataset | None = None
    used_gcms: list[str] = []

    for gcm in GCMS:
        ds = _open_hist(gcm, ghm)
        if ds is None:
            print(f"  [{gcm:15s}] SKIP — not yet staged")
            continue
        stor = _time_slice(ds, start_year, end_year)
        head = _storage_to_head(stor, sy)
        h_min = np.nanmin(head, axis=0)
        per_gcm_mins.append(h_min)
        used_gcms.append(gcm)
        print(f"  [{gcm:15s}] T={stor.shape[0]}  "
              f"head_min  median={np.nanmedian(h_min):.3f} m  "
              f"p05={np.nanpercentile(h_min, 5):.3f}  "
              f"p95={np.nanpercentile(h_min, 95):.3f}",
              flush=True)
        if template_ds is None:
            template_ds = ds
        else:
            ds.close()

    if not per_gcm_mins:
        raise FileNotFoundError(
            f"No staged historical groundwstor files found under "
            f"{_heads_root(ghm)}.  Run the matching stage script first "
            "(scripts/isimip3b_stage_heads.py for WaterGAP, "
            "scripts/isimip3b_stage_heads_cwatm.py for CWatM)."
        )

    # Ensemble median of per-cell mins.
    stack = np.stack(per_gcm_mins, axis=0)
    h_pc_med = np.nanmedian(stack, axis=0).astype(np.float32)
    # Ensemble spread for reference.
    h_pc_p05 = np.nanpercentile(stack, 5, axis=0).astype(np.float32)
    h_pc_p95 = np.nanpercentile(stack, 95, axis=0).astype(np.float32)

    # Save NetCDF at native 0.5 deg grid.
    assert template_ds is not None
    lat = template_ds["lat"].values
    lon = template_ds["lon"].values
    out_nc = DERIVED_ROOT / f"{spec['out_stem']}.nc"
    ds_out = xr.Dataset(
        {
            "h_pc_median": (("lat", "lon"), h_pc_med),
            "h_pc_p05": (("lat", "lon"), h_pc_p05),
            "h_pc_p95": (("lat", "lon"), h_pc_p95),
        },
        coords={"lat": lat, "lon": lon},
        attrs={
            "description": (
                f"Preconsolidation head: per-cell temporal min of "
                f"{spec['long_name']} histsoc groundwater storage converted "
                f"to head, ensemble over {len(used_gcms)} Tier-1 GCMs."
            ),
            "window": f"{start_year}-{end_year}",
            "specific_yield": sy,
            "rho_w": RHO_W,
            "ghm": ghm,
            "gcms": ",".join(used_gcms),
            "source": spec["source_label"],
        },
    )
    ds_out.to_netcdf(out_nc)
    template_ds.close()
    print(f"  wrote {out_nc}  (0.5 deg native grid)")

    # Reproject median field to the 2 km predictor grid for physics scripts.
    out_tif = DERIVED_ROOT / f"{spec['out_stem']}_2km.tif"
    _reproject_to_predictor_grid(h_pc_med, lat, lon, out_tif)
    print(f"  wrote {out_tif}  (2 km predictor grid)")

    return out_nc


def _reproject_to_predictor_grid(
    arr_latlon: np.ndarray,
    lat: np.ndarray,
    lon: np.ndarray,
    out_path: Path,
) -> None:
    """Resample a 0.5 deg (lat, lon) array to the 2 km predictor grid."""
    ref_path = PREDICTORS_DIR / "Normalized_clay_indicator.tif"
    with rasterio.open(ref_path) as ref:
        dst_profile = ref.profile.copy()
        dst_shape = (ref.height, ref.width)
        dst_transform = ref.transform
        dst_crs = ref.crs

    # Source transform from the lat/lon vectors (assume ascending lon, descending lat).
    dlat = float(np.abs(lat[1] - lat[0]))
    dlon = float(np.abs(lon[1] - lon[0]))
    if lat[0] < lat[-1]:
        arr = arr_latlon[::-1, :]
        lat = lat[::-1]
    else:
        arr = arr_latlon
    west = float(lon[0] - dlon / 2)
    east = float(lon[-1] + dlon / 2)
    north = float(lat[0] + dlat / 2)
    south = float(lat[-1] - dlat / 2)
    src_transform = from_bounds(west, south, east, north, arr.shape[1], arr.shape[0])

    dst = np.full(dst_shape, np.nan, dtype=np.float32)
    reproject(
        source=arr.astype(np.float32),
        destination=dst,
        src_transform=src_transform,
        src_crs="EPSG:4326",
        dst_transform=dst_transform,
        dst_crs=dst_crs,
        resampling=Resampling.bilinear,
        src_nodata=np.nan,
        dst_nodata=np.nan,
    )
    dst_profile.update(
        dtype="float32", count=1, nodata=np.float32(-9999.0),
        compress="deflate", predictor=3, tiled=True,
        blockxsize=512, blockysize=512,
    )
    out = np.where(np.isfinite(dst), dst, -9999.0).astype(np.float32)
    with rasterio.open(out_path, "w", **dst_profile) as out_ds:
        out_ds.write(out, 1)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ghm", choices=sorted(GHM_SPEC), default="watergap",
                    help="Global hydrological model providing groundwstor. "
                         "Default: watergap (WaterGAP2-2e).")
    ap.add_argument("--window", type=int, nargs=2, default=(1901, 2014),
                    metavar=("START", "END"),
                    help="Year window for h_pc estimation. Default 1901-2014.")
    ap.add_argument("--sy", type=float, default=SY_DEFAULT,
                    help=f"Specific yield. Default {SY_DEFAULT}.")
    args = ap.parse_args()
    build_hpc(window=tuple(args.window), sy=args.sy, ghm=args.ghm)


if __name__ == "__main__":
    main()
