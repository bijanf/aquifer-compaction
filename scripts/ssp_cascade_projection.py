import os
"""Dual-tier ISIMIP + NEX-GDDP cascade projection pipeline (N4b v3).

Per-ensemble, per-GCM, per-SSP end-to-end SSP projection of permanent
aquifer storage-capacity loss with three forcing ensembles:

    ensemble A : ISIMIP3b Tier-1 full cascade
                 climate anomaly + SSP pop ratio + WaterGAP2-2e demand anomaly
                 (5 GCMs: GFDL-ESM4, IPSL-CM6A-LR, MPI-ESM1-2-HR,
                  MRI-ESM2-0, UKESM1-0-LL)
    ensemble B : ISIMIP3b Tier-2 climate + pop
                 climate anomaly + SSP pop ratio; demand held at the
                 Tier-1 ensemble-mean demand ratio per SSP (documented
                 assumption — Tier-2 GCMs lack a WaterGAP2-2e run)
                 (5 GCMs: CanESM5, MIROC6, CNRM-ESM2-1, EC-Earth3, TaiESM1)
    ensemble C : NEX-GDDP-CMIP6 climate-only
                 climate anomaly only (no pop, no demand). This deliberately
                 isolates the climate-forced component and is the contrast
                 used in Fig 3c to attribute the demand/population cascade.
                 (28 GCMs after completeness filtering — see
                  scripts/nex_gddp_model_inventory.md)

Predictor perturbation scheme (applied to the 21-layer training stack):

    - TRCLM_precp      += delta_pr   (additive; NEX pr in kg/m2/s -> mm/month
                                      via 86400*30.4375; clipped to >= 0)
    - TRCLM_Tmax       += delta_tas  (additive degrees-C/K)
    - Population_Density *= pop_ratio       (Tier-1 & Tier-2 only)
    - Irrigated_Area_Density_meier *= demand_ratio
                          (Tier-1 uses per-GCM demand_ratio; Tier-2 uses
                           the Tier-1 ensemble-mean demand_ratio for that
                           SSP; NEX-GDDP skips this modifier)
    - nag_mean_annual_2000_2009_2km *= demand_ratio
                          (proposal_2.md item 7: same WaterGAP2-2e demand
                           anomaly applied to net abstraction so the RF sees
                           SSP-specific pumping explicitly; without this the
                           classifier was near-invariant across SSPs)

Other predictors are held at their present-day values. The trained RF
classifier is then re-applied, subsidence classes are mapped to rate
midpoints, Formula C spatial prefactor n(clay)*f_inel(confining) is
applied, and the lithology extent mask (Normalized_clay_indicator > 0.15
AND Confining_layers > 0.5) is applied to discard physically ineligible
pixels.

Aggregate outputs per (ensemble, SSP):

    model_output/UQ/ssp_cascade/GLOBAL_storage_loss_<SSP>_<ensemble>_mean.tif
    model_output/UQ/ssp_cascade/GLOBAL_storage_loss_<SSP>_<ensemble>_std.tif
    model_output/UQ/ssp_cascade/GLOBAL_storage_loss_<SSP>_<ensemble>_q05.tif
    model_output/UQ/ssp_cascade/GLOBAL_storage_loss_<SSP>_<ensemble>_q95.tif

Per-GCM diagnostic CSV:

    model_output/UQ/ssp_cascade/perturbation_diagnostics.csv
        ensemble, gcm, ssp, mean_delta_tas_K, mean_delta_pr_mmmonth,
        mean_pop_ratio, mean_demand_ratio, global_loss_km3_yr

Usage
-----
    python scripts/ssp_cascade_projection.py          # run all three ensembles
    python scripts/ssp_cascade_projection.py tier1    # only Tier-1
    python scripts/ssp_cascade_projection.py tier2    # only Tier-2
    python scripts/ssp_cascade_projection.py nex      # only NEX-GDDP
"""
from __future__ import annotations

import csv
import gc
import json
import sys
import time
from pathlib import Path

import numpy as np
import rasterio
from rasterio.windows import Window
from scipy.interpolate import RegularGridInterpolator
from sklearn.ensemble import RandomForestClassifier
import xarray as xr

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
from config import PREDICTORS_DIR, OUTPUT_DIR
from src.storage_loss_constants import (
    RATE_MIDPOINTS_M_PER_YR,
    compute_spatial_prefactor,
    CLAY_RASTER_NAME, CONFINING_RASTER_NAME,
)

PRED_DIR = Path(PREDICTORS_DIR)
CASCADE_DIR = OUTPUT_DIR / "UQ" / "ssp_cascade"
CASCADE_DIR.mkdir(parents=True, exist_ok=True)
PER_MODEL_DIR = CASCADE_DIR / "per_model"
PER_MODEL_DIR.mkdir(parents=True, exist_ok=True)

# Overridden via --force on the command line. When True, per-model cascade
# outputs are recomputed even if a cached TIF already exists; used to refresh
# results after the perturbation scheme changes.
FORCE_RERUN = False

CACHE_ROOT = Path(os.environ.get("MR_GWASSER_DATA", "./data"))
TIER1_CLIM = CACHE_ROOT / "isimip3b" / "climate"
TIER2_CLIM = CACHE_ROOT / "isimip3b" / "climate_tier2"
NEX_CLIM = CACHE_ROOT / "nex_gddp" / "climate"
POP_DIR = CACHE_ROOT / "isimip3b" / "pop"
DEMAND_DIR = CACHE_ROOT / "isimip3b" / "demand"

# Pre-existing lithology mask built by scripts/lithology_extent_mask.py
LITHO_MASK = OUTPUT_DIR / "UQ" / "LITHOLOGY_EXTENT_MASK.tif"

SSPS = ["ssp126", "ssp370", "ssp585"]

TIER1_GCMS = ["GFDL-ESM4", "IPSL-CM6A-LR", "MPI-ESM1-2-HR",
              "MRI-ESM2-0", "UKESM1-0-LL"]
TIER2_GCMS = ["CanESM5", "MIROC6", "CNRM-ESM2-1", "EC-Earth3", "TaiESM1"]

CLASSES = np.array([1, 5, 10])
RASTER_VAL_TO_CLASS = {1: 0, 5: 1, 10: 2}

PR_UNIT_TO_MM_MONTH = 86400.0 * 30.4375   # kg/m2/s -> mm/month

DEG_TO_M_LAT = 110_540.0
DEG_TO_M_LON_EQ = 111_320.0

TILE_ROWS = 200
CHUNK = 50_000


# ---------------------------------------------------------------------------
# Raster I/O helpers
# ---------------------------------------------------------------------------

def get_raster_paths() -> tuple[dict, list[str]]:
    rasters = {p.stem: p for p in sorted(PRED_DIR.glob("*.tif"))}
    feature_names = sorted(k for k in rasters if k != "Subsidence")
    return rasters, feature_names


def load_training_data():
    rasters, feature_names = get_raster_paths()
    with rasterio.open(rasters["Subsidence"]) as src:
        ref_shape = src.shape
        ref_transform = src.transform
        ref_crs = src.crs
        sub_arr = src.read(1).astype(float).ravel()

    valid_mask = np.isin(sub_arr, CLASSES.astype(float))
    valid_idx = np.where(valid_mask)[0]
    y = sub_arr[valid_idx].astype(int)
    del sub_arr

    X_cols = []
    keep = np.ones(len(valid_idx), dtype=bool)
    for name in feature_names:
        with rasterio.open(rasters[name]) as src:
            arr = src.read(1, out_shape=ref_shape).astype(float).ravel()
            if src.nodata is not None:
                arr = np.where(arr == src.nodata, np.nan, arr)
        vals = arr[valid_idx]
        del arr
        keep &= ~np.isnan(vals)
        X_cols.append(vals)
        gc.collect()

    X = np.column_stack([c[keep] for c in X_cols]).astype(np.float32)
    y = y[keep]
    del X_cols, keep
    gc.collect()

    meta = dict(ref_shape=ref_shape, ref_transform=ref_transform,
                ref_crs=ref_crs, feature_names=feature_names)
    return X, y, meta


def pixel_area_m2(lat_deg, res_deg=0.02):
    lat_rad = np.radians(lat_deg)
    dx = res_deg * DEG_TO_M_LON_EQ * np.cos(lat_rad)
    dy = res_deg * DEG_TO_M_LAT
    return dx * dy


def load_and_regrid(nc_path: Path, varname_hint: list[str],
                    target_lons: np.ndarray, target_lats: np.ndarray,
                    fill_value=0.0) -> np.ndarray:
    """Interpolate a 2-D ISIMIP/NEX anomaly field to the predictor grid."""
    with xr.open_dataset(nc_path) as ds:
        var = next((v for v in ds.data_vars if v in varname_hint), None)
        if var is None:
            # fallback: first non-bnds variable
            var = next(v for v in ds.data_vars
                       if not v.endswith("_bnds"))
        da = ds[var].squeeze(drop=True)
        lat_name = "lat" if "lat" in da.dims else "latitude"
        lon_name = "lon" if "lon" in da.dims else "longitude"
        src_lats = da[lat_name].values.astype(float)
        src_lons = da[lon_name].values.astype(float)
        data = da.values
    if src_lons.max() > 180.1:
        shift_idx = int(np.searchsorted(src_lons, 180.0))
        src_lons = np.concatenate([src_lons[shift_idx:] - 360.0,
                                    src_lons[:shift_idx]])
        if data.ndim == 2:
            data = np.concatenate([data[:, shift_idx:], data[:, :shift_idx]], axis=1)
        else:
            data = np.concatenate([data[shift_idx:], data[:shift_idx]], axis=0)
    if data.ndim == 1:
        data = data.reshape(len(src_lats), len(src_lons))

    lat_order = np.argsort(src_lats)
    src_lats = src_lats[lat_order]
    data = data[lat_order, :]
    data = np.where(np.isfinite(data), data, fill_value)

    interp = RegularGridInterpolator(
        (src_lats, src_lons), data.astype(np.float32),
        method="linear", bounds_error=False, fill_value=fill_value,
    )
    lat_grid, lon_grid = np.meshgrid(target_lats, target_lons, indexing="ij")
    out = interp(np.column_stack([lat_grid.ravel(), lon_grid.ravel()]))
    return out.reshape(len(target_lats), len(target_lons)).astype(np.float32)


def build_target_axes(meta):
    t = meta["ref_transform"]
    h, w = meta["ref_shape"]
    target_lons = t.c + np.arange(w) * t.a + t.a / 2.0
    target_lats = t.f + np.arange(h) * t.e + t.e / 2.0
    return target_lons, target_lats


# ---------------------------------------------------------------------------
# Forcing loaders
# ---------------------------------------------------------------------------

def load_climate_anomaly(nc_tas: Path, nc_pr: Path, target_lons, target_lats):
    d_tas = load_and_regrid(nc_tas, ["tas", "tasmax"], target_lons, target_lats,
                            fill_value=0.0)
    d_pr = load_and_regrid(nc_pr, ["pr", "precp"], target_lons, target_lats,
                           fill_value=0.0)
    d_pr = d_pr * PR_UNIT_TO_MM_MONTH
    return d_tas, d_pr


POP_RATIO_CLIP = (0.0, 10.0)       # outlier guard (99th pct ~ 9.7)
DEMAND_RATIO_CLIP = (0.1, 5.0)     # physical plausibility guard


def load_pop_ratio(ssp: str, target_lons, target_lats) -> np.ndarray:
    p = POP_DIR / f"{ssp}_pop_ratio.nc"
    arr = load_and_regrid(p, ["pop_ratio"], target_lons, target_lats,
                          fill_value=1.0)
    return np.clip(arr, *POP_RATIO_CLIP).astype(np.float32)


def load_demand_ratio_gcm(gcm: str, ssp: str, target_lons, target_lats) -> np.ndarray:
    p = DEMAND_DIR / gcm / f"{ssp}_demand_ratio.nc"
    arr = load_and_regrid(p, ["demand_ratio"], target_lons, target_lats,
                          fill_value=1.0)
    return np.clip(arr, *DEMAND_RATIO_CLIP).astype(np.float32)


def tier1_mean_demand_ratio(ssp: str, target_lons, target_lats) -> np.ndarray:
    stack = []
    for gcm in TIER1_GCMS:
        p = DEMAND_DIR / gcm / f"{ssp}_demand_ratio.nc"
        if p.exists():
            arr = load_and_regrid(p, ["demand_ratio"],
                                   target_lons, target_lats, fill_value=1.0)
            stack.append(np.clip(arr, *DEMAND_RATIO_CLIP))
    if not stack:
        return np.ones((len(target_lats), len(target_lons)), dtype=np.float32)
    return np.mean(np.stack(stack, 0), axis=0).astype(np.float32)


# ---------------------------------------------------------------------------
# Spatial prefactor + lithology mask
# ---------------------------------------------------------------------------

def build_prefactor_and_mask(meta):
    rasters, _ = get_raster_paths()
    prefactor = compute_spatial_prefactor(
        rasters[CLAY_RASTER_NAME.replace(".tif", "")],
        rasters[CONFINING_RASTER_NAME.replace(".tif", "")],
        ref_shape=meta["ref_shape"],
    )
    with rasterio.open(LITHO_MASK) as src:
        litho = src.read(1, out_shape=meta["ref_shape"])
    return prefactor, litho.astype(np.uint8)


# ---------------------------------------------------------------------------
# Prediction with perturbed predictors
# ---------------------------------------------------------------------------

def predict_perturbed(clf, meta, delta_tas_2d, delta_pr_2d,
                      pop_mul_2d, demand_mul_2d,
                      prefactor_2d, litho_mask_2d,
                      out_path: Path) -> tuple[float, dict]:
    """Apply cascade perturbation to predictor stack, run RF, write storage-loss TIF.

    Parameters
    ----------
    pop_mul_2d, demand_mul_2d :
        Multiplicative modifiers (ratio rasters). Pass np.ones-filled arrays
        to disable (e.g. for the NEX-GDDP climate-only ensemble).
    """
    rasters, feature_names = get_raster_paths()
    h, w = meta["ref_shape"]
    t = meta["ref_transform"]

    profile = dict(
        driver="GTiff", height=h, width=w, count=1, dtype="float64",
        crs=meta["ref_crs"], transform=meta["ref_transform"],
        nodata=-9999.0, compress="deflate", tiled=True,
    )
    dst = rasterio.open(out_path, "w", **profile)
    handles = {name: rasterio.open(rasters[name]) for name in feature_names}
    precp_idx = feature_names.index("TRCLM_precp") if "TRCLM_precp" in feature_names else None
    tmax_idx = feature_names.index("TRCLM_Tmax") if "TRCLM_Tmax" in feature_names else None
    pop_idx = feature_names.index("Population_Density") if "Population_Density" in feature_names else None
    irr_idx = feature_names.index("Irrigated_Area_Density_meier") if "Irrigated_Area_Density_meier" in feature_names else None
    # Net groundwater abstraction — newly SSP-perturbed (proposal_2.md item 7).
    # The same ISIMIP3b WaterGAP2-2e demand ratio that drives irrigation is
    # also applied to net abstraction so that SSP-specific pumping enters the
    # classifier explicitly.  Without this, the memoryless RF sees no pumping
    # differential across SSPs and returns a flat cascade.
    nag_idx = (
        feature_names.index("nag_mean_annual_2000_2009_2km")
        if "nag_mean_annual_2000_2009_2km" in feature_names else None
    )

    n_tiles = (h + TILE_ROWS - 1) // TILE_ROWS
    global_loss = 0.0
    diag_accum = {"tas_sum": 0.0, "pr_sum": 0.0, "pop_sum": 0.0,
                  "dem_sum": 0.0, "nag_sum": 0.0, "n": 0}

    for ti in range(n_tiles):
        r0 = ti * TILE_ROWS
        r1 = min(r0 + TILE_ROWS, h)
        nr = r1 - r0
        win = Window(0, r0, w, nr)

        cols = []
        valid = np.ones(nr * w, dtype=bool)
        for fi, name in enumerate(feature_names):
            arr = handles[name].read(1, window=win).astype(float).ravel()
            nd = handles[name].nodata
            if nd is not None:
                arr = np.where(arr == nd, np.nan, arr)
            valid &= ~np.isnan(arr)

            if fi == precp_idx:
                dtile = delta_pr_2d[r0:r1, :].ravel()
                arr = np.maximum(arr + dtile, 0.0)
            elif fi == tmax_idx:
                arr = arr + delta_tas_2d[r0:r1, :].ravel()
            elif fi == pop_idx:
                mtile = pop_mul_2d[r0:r1, :].ravel()
                arr = arr * mtile
            elif fi == irr_idx:
                mtile = demand_mul_2d[r0:r1, :].ravel()
                arr = arr * mtile
            elif fi == nag_idx:
                # Same demand ratio applied to net abstraction; this is the
                # high-leverage SSP signal that the static RF previously missed.
                mtile = demand_mul_2d[r0:r1, :].ravel()
                arr = np.maximum(arr * mtile, 0.0)

            cols.append(arr)

        idx = np.where(valid)[0]
        tile_loss = np.full(nr * w, -9999.0, dtype=np.float64)

        if len(idx) > 0:
            X_tile = np.column_stack([c[idx] for c in cols]).astype(np.float32)
            del cols
            gc.collect()

            pred = np.zeros(len(idx), dtype=np.int8)
            for i in range(0, len(idx), CHUNK):
                end = min(i + CHUNK, len(idx))
                pred[i:end] = clf.predict(X_tile[i:end]).astype(np.int8)
            del X_tile

            lats = t.f + (r0 + np.arange(nr) + 0.5) * t.e
            areas = pixel_area_m2(lats)
            row_idx = idx // w
            col_idx = idx % w

            rate_m = np.array([RATE_MIDPOINTS_M_PER_YR.get(
                RASTER_VAL_TO_CLASS.get(int(c), 0), 0.0) for c in pred])
            prf_tile = prefactor_2d[r0:r1, :].ravel()[idx]
            # Replace NaN prefactor with median of finite (very few pixels).
            if np.any(~np.isfinite(prf_tile)):
                finite = prf_tile[np.isfinite(prf_tile)]
                if finite.size:
                    med = np.nanmedian(finite)
                    prf_tile = np.where(np.isfinite(prf_tile), prf_tile, med)
                else:
                    prf_tile = np.full_like(prf_tile, 0.20)

            pixel_loss = prf_tile * rate_m * areas[row_idx]

            # Apply lithology mask
            mask_tile = litho_mask_2d[r0:r1, :].ravel()[idx]
            pixel_loss = np.where(mask_tile > 0, pixel_loss, 0.0)

            tile_loss[idx] = pixel_loss
            global_loss += np.sum(pixel_loss)

            # Diagnostics (land-only)
            diag_accum["tas_sum"] += float(delta_tas_2d[r0:r1, :].ravel()[idx].sum())
            diag_accum["pr_sum"]  += float(delta_pr_2d[r0:r1, :].ravel()[idx].sum())
            diag_accum["pop_sum"] += float(pop_mul_2d[r0:r1, :].ravel()[idx].sum())
            diag_accum["dem_sum"] += float(demand_mul_2d[r0:r1, :].ravel()[idx].sum())
            diag_accum["n"] += int(len(idx))
        else:
            del cols
        dst.write(tile_loss.reshape(1, nr, w), window=win)
        gc.collect()

    for src in handles.values():
        src.close()
    dst.close()

    n = max(diag_accum["n"], 1)
    diag = dict(
        mean_delta_tas_K=diag_accum["tas_sum"] / n,
        mean_delta_pr_mmmonth=diag_accum["pr_sum"] / n,
        mean_pop_ratio=diag_accum["pop_sum"] / n,
        mean_demand_ratio=diag_accum["dem_sum"] / n,
        global_loss_km3_yr=global_loss / 1e9,
    )
    return diag["global_loss_km3_yr"], diag


# ---------------------------------------------------------------------------
# Ensemble aggregation
# ---------------------------------------------------------------------------

def compute_ensemble_stats(model_paths: list[Path], meta, ssp: str,
                            ensemble_key: str) -> None:
    h, w = meta["ref_shape"]
    n_models = len(model_paths)
    if n_models == 0:
        return
    print(f"  aggregating {n_models} models for {ssp}/{ensemble_key}")

    # Pre-create output files
    out_paths = {}
    for stat in ("mean", "std", "q05", "q95"):
        p = CASCADE_DIR / f"GLOBAL_storage_loss_{ssp}_{ensemble_key}_{stat}.tif"
        out_paths[stat] = p
        profile = dict(
            driver="GTiff", height=h, width=w, count=1, dtype="float64",
            crs=meta["ref_crs"], transform=meta["ref_transform"],
            nodata=-9999.0, compress="deflate", tiled=True,
        )
        with rasterio.open(p, "w", **profile):
            pass

    handles = [rasterio.open(p) for p in model_paths]
    out_handles = {k: rasterio.open(v, "r+") for k, v in out_paths.items()}

    n_tiles = (h + TILE_ROWS - 1) // TILE_ROWS
    for ti in range(n_tiles):
        r0 = ti * TILE_ROWS
        r1 = min(r0 + TILE_ROWS, h)
        nr = r1 - r0
        win = Window(0, r0, w, nr)

        stack = np.zeros((n_models, nr, w), dtype=np.float64)
        for mi, src in enumerate(handles):
            tile = src.read(1, window=win)
            tile = np.where(tile == -9999.0, 0.0, tile)
            stack[mi] = tile

        mean = np.mean(stack, axis=0)
        std = np.std(stack, axis=0, ddof=0)
        q05 = np.percentile(stack, 5, axis=0)
        q95 = np.percentile(stack, 95, axis=0)

        no_data = np.all(stack == 0.0, axis=0)
        for arr in (mean, std, q05, q95):
            arr[no_data] = -9999.0

        out_handles["mean"].write(mean.reshape(1, nr, w), window=win)
        out_handles["std"].write(std.reshape(1, nr, w), window=win)
        out_handles["q05"].write(q05.reshape(1, nr, w), window=win)
        out_handles["q95"].write(q95.reshape(1, nr, w), window=win)

        if ti % 10 == 0:
            print(f"    ensemble tile {ti}/{n_tiles}")
        del stack
        gc.collect()

    for src in handles:
        src.close()
    for dst in out_handles.values():
        dst.close()


# ---------------------------------------------------------------------------
# Main driver
# ---------------------------------------------------------------------------

def kept_nex_gcms() -> list[str]:
    inv_path = CACHE_ROOT / "nex_gddp" / "inventory.json"
    if not inv_path.exists():
        return []
    with open(inv_path) as f:
        inv = json.load(f)
    return sorted([g for g, e in inv.items() if e["kept"]])


def train_rf():
    X, y, meta = load_training_data()
    print(f"  training: {len(y):,} pixels, {X.shape[1]} features")
    clf = RandomForestClassifier(
        n_estimators=300, max_depth=14, min_samples_split=7,
        class_weight="balanced", n_jobs=-1, random_state=42,
    )
    clf.fit(X, y)
    del X, y
    gc.collect()
    return clf, meta


def run_ensemble(ensemble_key: str, clf, meta,
                  diag_rows: list[dict]):
    """Run all GCMs under one ensemble (tier1, tier2, or nex) across SSPS."""
    print(f"\n{'='*60}\nEnsemble: {ensemble_key}\n{'='*60}")
    target_lons, target_lats = build_target_axes(meta)
    prefactor, litho = build_prefactor_and_mask(meta)
    zero = np.zeros((len(target_lats), len(target_lons)), dtype=np.float32)
    ones = np.ones((len(target_lats), len(target_lons)), dtype=np.float32)

    if ensemble_key == "tier1":
        gcms = TIER1_GCMS
        clim_dir = TIER1_CLIM
        use_pop = True
        use_demand = True
    elif ensemble_key == "tier2":
        gcms = TIER2_GCMS
        clim_dir = TIER2_CLIM
        use_pop = True
        use_demand = True
    elif ensemble_key == "nex":
        gcms = kept_nex_gcms()
        clim_dir = NEX_CLIM
        use_pop = False
        use_demand = False
    else:
        raise ValueError(ensemble_key)

    for ssp in SSPS:
        print(f"\n  --- {ensemble_key} / {ssp} ({len(gcms)} GCMs) ---")
        if use_pop:
            pop_mul = load_pop_ratio(ssp, target_lons, target_lats)
        else:
            pop_mul = ones
        if use_demand and ensemble_key == "tier2":
            demand_mul = tier1_mean_demand_ratio(ssp, target_lons, target_lats)
            print(f"    Tier-2 demand_ratio: Tier-1 ensemble mean (held constant per SSP)")

        model_paths = []
        for gi, gcm in enumerate(gcms):
            tas_nc = clim_dir / gcm / f"{ssp}_tas_anom.nc"
            pr_nc = clim_dir / gcm / f"{ssp}_pr_anom.nc"
            if not (tas_nc.exists() and pr_nc.exists()):
                print(f"    [{gi+1}/{len(gcms)}] {gcm}: missing anomaly files, skip")
                continue

            out_path = PER_MODEL_DIR / f"{ensemble_key}_{ssp}_{gcm}_loss.tif"
            if out_path.exists() and not FORCE_RERUN:
                # Reuse cached projection
                with rasterio.open(out_path) as src:
                    arr = src.read(1)
                    arr = np.where(arr == -9999.0, 0.0, arr)
                    total = float(np.sum(arr)) / 1e9
                model_paths.append(out_path)
                # still emit a cached diagnostic from stub (we do not rerun predictor means)
                diag_rows.append(dict(ensemble=ensemble_key, gcm=gcm, ssp=ssp,
                                       mean_delta_tas_K=None,
                                       mean_delta_pr_mmmonth=None,
                                       mean_pop_ratio=None,
                                       mean_demand_ratio=None,
                                       global_loss_km3_yr=total,
                                       cached=True))
                print(f"    [{gi+1}/{len(gcms)}] {gcm}: cached ({total:.4f} km3/yr)")
                continue

            t0 = time.time()
            d_tas, d_pr = load_climate_anomaly(tas_nc, pr_nc,
                                                 target_lons, target_lats)
            if use_demand and ensemble_key == "tier1":
                demand_mul = load_demand_ratio_gcm(gcm, ssp,
                                                      target_lons, target_lats)
            elif not use_demand:
                demand_mul = ones

            total, diag = predict_perturbed(clf, meta, d_tas, d_pr,
                                              pop_mul, demand_mul,
                                              prefactor, litho,
                                              out_path)
            dt = time.time() - t0
            print(f"    [{gi+1}/{len(gcms)}] {gcm}: {total:.4f} km3/yr "
                  f"(dTas={diag['mean_delta_tas_K']:.2f}K, "
                  f"dPr={diag['mean_delta_pr_mmmonth']:.2f}mm/mo, "
                  f"pop={diag['mean_pop_ratio']:.3f}, "
                  f"dem={diag['mean_demand_ratio']:.3f}) [{dt:.0f}s]")
            diag.update(dict(ensemble=ensemble_key, gcm=gcm, ssp=ssp,
                              cached=False))
            diag_rows.append(diag)
            model_paths.append(out_path)
            del d_tas, d_pr
            gc.collect()

        # Aggregate ensemble
        compute_ensemble_stats(model_paths, meta, ssp, ensemble_key)


def run_all(selected: list[str]):
    print("Training RF classifier ...")
    clf, meta = train_rf()
    print("Building prefactor + mask ...")
    diag_rows: list[dict] = []

    for ens in selected:
        run_ensemble(ens, clf, meta, diag_rows)

    # Append diagnostics CSV (preserves rows from prior invocations of
    # run_all for a different ensemble subset).
    diag_csv = CASCADE_DIR / "perturbation_diagnostics.csv"
    cols = ["ensemble", "gcm", "ssp",
            "mean_delta_tas_K", "mean_delta_pr_mmmonth",
            "mean_pop_ratio", "mean_demand_ratio",
            "global_loss_km3_yr", "cached"]
    existing_rows = []
    if diag_csv.exists():
        with open(diag_csv) as f:
            rd = csv.DictReader(f)
            for r in rd:
                # Only keep rows for ensembles not in this selection
                if r.get("ensemble") not in selected:
                    existing_rows.append({k: r.get(k) for k in cols})
    with open(diag_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in existing_rows:
            w.writerow(r)
        for row in diag_rows:
            w.writerow({k: row.get(k) for k in cols})
    print(f"\nDiagnostics -> {diag_csv}")


def main():
    global FORCE_RERUN
    args = sys.argv[1:]
    if "--force" in args:
        FORCE_RERUN = True
        args = [a for a in args if a != "--force"]
        print("[cascade] --force: ignoring cached per-model outputs")
    if not args:
        selected = ["tier1", "tier2", "nex"]
    else:
        selected = []
        for a in args:
            if a not in ("tier1", "tier2", "nex"):
                print(f"unknown ensemble: {a}", file=sys.stderr)
                sys.exit(2)
            selected.append(a)
    run_all(selected)


if __name__ == "__main__":
    main()
