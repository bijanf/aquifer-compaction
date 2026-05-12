"""
Global UQ-banded permanent aquifer storage-capacity loss rasters.

Uses MAPIE conformal prediction sets to propagate classifier uncertainty
into storage-loss bands.  For each pixel the MAPIE set selects which of
the three subsidence classes {1, 5, 10} cm/yr are plausible at alpha=0.10.
The minimum-rate class gives q05, the maximum gives q95, and their midpoint
gives q50.

    V_capacity_lost = f_inel * n * Δb * A    (Formula C)

with f_inel = 0.5 (Galloway 2011), n = 0.4 (Freeze & Cherry 1979).

Outputs:
    model_output/UQ/GLOBAL_storage_loss_q05.tif
    model_output/UQ/GLOBAL_storage_loss_q50.tif   (overwrite — now MAPIE-derived)
    model_output/UQ/GLOBAL_storage_loss_q95.tif

CLI:
    python scripts/global_uq_banded.py
        full pipeline (train + conformalize + predict) → unmasked rasters.

    python scripts/global_uq_banded.py --extent-mask PATH
        full pipeline, multiply each pixel loss by the 0/1 mask before
        aggregating. Output names gain a `_lithomask_` suffix.

    python scripts/global_uq_banded.py --apply-mask-to-existing PATH
        skip training/prediction, just read the previously-written
        unmasked q05/q50/q95 rasters, apply the mask, write
        `*_lithomask_q0{5,95}.tif` and `*_lithomask_q50.tif`, plus the
        figures/global_storage_loss_lithomask_summary.json file with
        both unmasked and masked totals for comparison.
"""
from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path

import numpy as np
import rasterio
from rasterio.windows import Window
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from mapie.classification import SplitConformalClassifier

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
from config import PREDICTORS_DIR, OUTPUT_DIR
from src.storage_loss_constants import (
    PREFACTOR,
    RATE_MIDPOINTS_M_PER_YR,
    compute_spatial_prefactor,
    CLAY_RASTER_NAME,
    CONFINING_RASTER_NAME,
)

PRED_DIR = Path(PREDICTORS_DIR)
UQ_DIR = OUTPUT_DIR / "UQ"
UQ_DIR.mkdir(parents=True, exist_ok=True)
FIG_DIR = REPO_ROOT / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

CLASSES = np.array([1, 5, 10])
# Map subsidence raster class values {1, 5, 10} to Formula-C rate midpoints [m/yr]
CLASS_RATE_M = np.array([RATE_MIDPOINTS_M_PER_YR[0],
                         RATE_MIDPOINTS_M_PER_YR[1],
                         RATE_MIDPOINTS_M_PER_YR[2]])

DEG_TO_M_LAT = 110_540.0
DEG_TO_M_LON_EQ = 111_320.0

ALPHA = 0.10
MAX_SAMPLE = 200_000
TILE_ROWS = 500
CHUNK = 50_000

CONTINENT_BOUNDS = {
    "Africa":        (-20, -35, 55, 37),
    "Asia":          (25, -12, 180, 82),
    "Europe":        (-25, 35, 45, 72),
    "North America": (-170, 10, -50, 84),
    "South America": (-82, -56, -34, 13),
    "Oceania":       (110, -50, 180, -10),
}


def get_raster_paths():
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
    print(f"  labelled pixels: {len(valid_idx):,}")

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


def _load_mask_array(path, ref_shape):
    with rasterio.open(path) as src:
        arr = src.read(1, out_shape=ref_shape)
    mask = (arr == 1).astype(np.float64)
    return mask


def predict_banded(mapie_model, meta, extent_mask=None, prefactor_2d=None):
    rasters, feature_names = get_raster_paths()
    h, w = meta["ref_shape"]
    t = meta["ref_transform"]

    loss_lo = np.zeros((h, w), dtype=np.float64)
    loss_mid = np.zeros((h, w), dtype=np.float64)
    loss_hi = np.zeros((h, w), dtype=np.float64)

    handles = {name: rasterio.open(rasters[name]) for name in feature_names}
    n_tiles = (h + TILE_ROWS - 1) // TILE_ROWS

    for ti in range(n_tiles):
        r0 = ti * TILE_ROWS
        r1 = min(r0 + TILE_ROWS, h)
        nr = r1 - r0
        win = Window(0, r0, w, nr)

        cols = []
        valid = np.ones(nr * w, dtype=bool)
        for name in feature_names:
            arr = handles[name].read(1, window=win).astype(float).ravel()
            nd = handles[name].nodata
            if nd is not None:
                arr = np.where(arr == nd, np.nan, arr)
            valid &= ~np.isnan(arr)
            cols.append(arr)

        idx = np.where(valid)[0]
        if len(idx) == 0:
            if ti % 5 == 0:
                print(f"  tile {ti}/{n_tiles}: skip")
            continue

        X_tile = np.column_stack([c[idx] for c in cols]).astype(np.float32)
        del cols
        gc.collect()

        lo_rates = np.zeros(len(idx), dtype=np.float64)
        mid_rates = np.zeros(len(idx), dtype=np.float64)
        hi_rates = np.zeros(len(idx), dtype=np.float64)

        for i in range(0, len(idx), CHUNK):
            end = min(i + CHUNK, len(idx))
            _, ps = mapie_model.predict_set(X_tile[i:end])
            in_set = ps[:, :, 0]  # (n, 3) boolean: columns = classes 1, 5, 10
            for j in range(end - i):
                members = CLASS_RATE_M[in_set[j]]
                if len(members) == 0:
                    continue
                lo_rates[i + j] = members.min()
                hi_rates[i + j] = members.max()
                mid_rates[i + j] = (members.min() + members.max()) / 2.0

        del X_tile

        lats = t.f + (r0 + np.arange(nr) + 0.5) * t.e
        areas = pixel_area_m2(lats)
        row_idx = idx // w

        if extent_mask is not None:
            mask_tile = extent_mask[r0:r1, :].ravel()
            mask_vals = mask_tile[idx]
        else:
            mask_vals = 1.0

        if prefactor_2d is not None:
            tile_pre = prefactor_2d[r0:r1, :].ravel()[idx]
            tile_pre = np.where(np.isfinite(tile_pre), tile_pre, PREFACTOR)
        else:
            tile_pre = PREFACTOR

        for rates, dest in [(lo_rates, loss_lo), (mid_rates, loss_mid),
                            (hi_rates, loss_hi)]:
            pixel_loss = tile_pre * rates * areas[row_idx] * mask_vals
            tile = np.zeros(nr * w, dtype=np.float64)
            tile[idx] = pixel_loss
            dest[r0:r1, :] = tile.reshape(nr, w)

        if ti % 5 == 0:
            print(f"  tile {ti}/{n_tiles}: {len(idx):,} pixels")
        gc.collect()

    for src in handles.values():
        src.close()

    return loss_lo, loss_mid, loss_hi


def write_raster(path, data, meta, nodata=-9999.0):
    profile = dict(
        driver="GTiff", height=meta["ref_shape"][0],
        width=meta["ref_shape"][1], count=1, dtype="float64",
        crs=meta["ref_crs"], transform=meta["ref_transform"],
        nodata=nodata, compress="deflate",
    )
    out = data.copy()
    out[out == 0] = nodata
    with rasterio.open(path, "w", **profile) as dst:
        dst.write(out, 1)
    print(f"  wrote {path} ({Path(path).stat().st_size / 1e6:.1f} MB)")


def continent_breakdown(loss_lo, loss_mid, loss_hi, meta):
    t = meta["ref_transform"]
    h, w = meta["ref_shape"]
    lons = t.c + np.arange(w) * t.a + t.a / 2
    lats = t.f + np.arange(h) * t.e + t.e / 2

    results = {}
    for cname, (lon_min, lat_min, lon_max, lat_max) in CONTINENT_BOUNDS.items():
        col_mask = (lons >= lon_min) & (lons <= lon_max)
        row_mask = (lats >= lat_min) & (lats <= lat_max)
        r_lo = loss_lo[np.ix_(row_mask, col_mask)]
        r_mid = loss_mid[np.ix_(row_mask, col_mask)]
        r_hi = loss_hi[np.ix_(row_mask, col_mask)]
        results[cname] = {
            "low_km3_yr":  round(float(np.sum(r_lo[r_lo > 0])) / 1e9, 4),
            "mid_km3_yr":  round(float(np.sum(r_mid[r_mid > 0])) / 1e9, 4),
            "high_km3_yr": round(float(np.sum(r_hi[r_hi > 0])) / 1e9, 4),
        }
    return results


def fig_uq_banded(loss_lo, loss_mid, loss_hi, meta, totals):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import cartopy.crs as ccrs
    import cartopy.feature as cfeature
    from matplotlib.colors import LogNorm

    t = meta["ref_transform"]
    h, w = meta["ref_shape"]
    extent = (t.c, t.c + t.a * w, t.f + t.e * h, t.f)

    block = 4
    nh = h // block
    nw = w // block

    def downsample(arr):
        cropped = arr[:nh * block, :nw * block]
        return cropped.reshape(nh, block, nw, block).max(axis=(1, 3))

    panels = [
        (downsample(loss_lo) / 1e9, f"5th percentile — {totals['low']:.2f} km³/yr"),
        (downsample(loss_mid) / 1e9, f"Median — {totals['mid']:.2f} km³/yr"),
        (downsample(loss_hi) / 1e9, f"95th percentile — {totals['high']:.2f} km³/yr"),
    ]

    proj = ccrs.Robinson()
    data_crs = ccrs.PlateCarree()
    fig, axes = plt.subplots(1, 3, figsize=(22, 7),
                             subplot_kw=dict(projection=proj))
    vmin, vmax = 3e-8, 8e-7

    for ax, (data, title) in zip(axes, panels):
        masked = np.where(data <= 0, np.nan, data)
        im = ax.imshow(masked, extent=extent, origin="upper",
                       transform=data_crs, cmap="YlOrRd",
                       norm=LogNorm(vmin=vmin, vmax=vmax),
                       interpolation="nearest", zorder=2)
        ax.add_feature(cfeature.LAND, facecolor="#f0f0f0", zorder=0)
        ax.add_feature(cfeature.OCEAN, facecolor="#d4e5f7", zorder=0)
        ax.coastlines(linewidth=0.4, color="0.3", zorder=3)
        ax.add_feature(cfeature.BORDERS, linewidth=0.2, edgecolor="0.5", zorder=3)
        ax.set_global()
        ax.set_title(title, fontsize=11)

    fig.subplots_adjust(bottom=0.12)
    cbar_ax = fig.add_axes([0.25, 0.06, 0.50, 0.025])
    cb = fig.colorbar(im, cax=cbar_ax, orientation="horizontal")
    cb.set_label("permanent aquifer storage-capacity loss [km³ per pixel per year]",
                 fontsize=10)

    fig.suptitle(
        "Permanent aquifer storage-capacity loss — global uncertainty quantification\n"
        "from InSAR-trained random forest with MAPIE conformal prediction",
        fontsize=13, y=0.98,
    )
    fig.savefig(FIG_DIR / "global_storage_loss_UQbanded.png",
                dpi=300, bbox_inches="tight")
    fig.savefig(FIG_DIR / "global_storage_loss_UQbanded.pdf",
                bbox_inches="tight")
    plt.close(fig)
    print("  wrote figures/global_storage_loss_UQbanded.{png,pdf}")


def _read_existing_loss_raster(path):
    with rasterio.open(path) as src:
        arr = src.read(1).astype(np.float64)
        nd = src.nodata
        meta = dict(
            ref_shape=src.shape, ref_transform=src.transform, ref_crs=src.crs,
        )
    if nd is not None:
        arr = np.where(arr == nd, 0.0, arr)
    arr = np.where(np.isnan(arr), 0.0, arr)
    return arr, meta


def apply_mask_to_existing(extent_mask_path):
    """Apply a lithology extent mask to pre-existing unmasked q05/q50/q95
    rasters. No retraining; multiplicative per-pixel application is
    mathematically equivalent to re-running the full pipeline with the
    mask since the mask enters only through the final pixel-loss product.
    """
    t0 = time.time()
    print(f"[LITHOMASK] loading existing unmasked rasters from {UQ_DIR}")
    loss_lo, meta = _read_existing_loss_raster(UQ_DIR / "GLOBAL_storage_loss_q05.tif")
    loss_mid, _ = _read_existing_loss_raster(UQ_DIR / "GLOBAL_storage_loss_q50.tif")
    loss_hi, _ = _read_existing_loss_raster(UQ_DIR / "GLOBAL_storage_loss_q95.tif")

    total_lo_u = float(np.sum(loss_lo)) / 1e9
    total_mid_u = float(np.sum(loss_mid)) / 1e9
    total_hi_u = float(np.sum(loss_hi)) / 1e9
    print(f"  unmasked totals [km^3/yr]: low={total_lo_u:.4f} "
          f"mid={total_mid_u:.4f} high={total_hi_u:.4f}")

    print(f"[LITHOMASK] loading mask {extent_mask_path}")
    mask = _load_mask_array(extent_mask_path, meta["ref_shape"])
    n_elig = int(mask.sum())
    print(f"  eligible pixels: {n_elig:,}")

    lm_lo = loss_lo * mask
    lm_mid = loss_mid * mask
    lm_hi = loss_hi * mask

    total_lo = float(np.sum(lm_lo)) / 1e9
    total_mid = float(np.sum(lm_mid)) / 1e9
    total_hi = float(np.sum(lm_hi)) / 1e9
    print(f"  masked totals [km^3/yr]:   low={total_lo:.4f} "
          f"mid={total_mid:.4f} high={total_hi:.4f}")

    out_lo = UQ_DIR / "GLOBAL_storage_loss_lithomask_q05.tif"
    out_mid = UQ_DIR / "GLOBAL_storage_loss_lithomask_q50.tif"
    out_hi = UQ_DIR / "GLOBAL_storage_loss_lithomask_q95.tif"
    write_raster(out_lo, lm_lo, meta)
    write_raster(out_mid, lm_mid, meta)
    write_raster(out_hi, lm_hi, meta)

    print("[LITHOMASK] per-continent breakdown (masked)")
    breakdown = continent_breakdown(lm_lo, lm_mid, lm_hi, meta)
    for cname, stats in sorted(breakdown.items(),
                               key=lambda x: -x[1]["mid_km3_yr"]):
        print(f"  {cname}: {stats['low_km3_yr']:.4f} / "
              f"{stats['mid_km3_yr']:.4f} / {stats['high_km3_yr']:.4f}")

    summary = {
        "mode": "apply-mask-to-existing",
        "formula": ("f_inel=0.5 * n=0.4 * \u0394b * A "
                    "(physics-correct Formula C; Galloway 2011, "
                    "Freeze & Cherry 1979)"),
        "prefactor": PREFACTOR,
        "alpha": ALPHA,
        "extent_mask_path": str(extent_mask_path),
        "eligible_pixels": n_elig,
        "unmasked_total_low_km3_yr":    round(total_lo_u, 4),
        "unmasked_total_median_km3_yr": round(total_mid_u, 4),
        "unmasked_total_high_km3_yr":   round(total_hi_u, 4),
        "lithomask_total_low_km3_yr":    round(total_lo, 4),
        "lithomask_total_median_km3_yr": round(total_mid, 4),
        "lithomask_total_high_km3_yr":   round(total_hi, 4),
        "per_continent_lithomask": breakdown,
        "hasan_2023_reference_km3_yr": 17.0,
        "hasan_comparability_ratio_median": round(total_mid / 17.0, 3),
        "runtime_sec": round(time.time() - t0, 1),
    }
    out_json = FIG_DIR / "global_storage_loss_lithomask_summary.json"
    out_json.write_text(json.dumps(summary, indent=2))
    print(f"[LITHOMASK] wrote {out_json}")
    print(json.dumps(summary, indent=2))
    return summary


def run(extent_mask_path=None, final_mode=False):
    t0 = time.time()

    print("[UQ-BANDED] loading global training data")
    X_all, y_all, meta = load_training_data()
    print(f"  total valid labelled pixels: {len(y_all):,}")

    if len(y_all) > MAX_SAMPLE:
        rng = np.random.RandomState(42)
        idx = rng.choice(len(y_all), MAX_SAMPLE, replace=False)
        X_sample, y_sample = X_all[idx], y_all[idx]
        print(f"  subsampled to {MAX_SAMPLE:,}")
    else:
        X_sample, y_sample = X_all, y_all
    del X_all, y_all
    gc.collect()

    X_train, X_cal_test, y_train, y_cal_test = train_test_split(
        X_sample, y_sample, test_size=0.40, random_state=567, stratify=y_sample,
    )
    X_cal, X_test, y_cal, y_test = train_test_split(
        X_cal_test, y_cal_test, test_size=0.80, random_state=567,
        stratify=y_cal_test,
    )
    del X_sample, y_sample, X_cal_test, y_cal_test
    gc.collect()
    print(f"  train={len(X_train):,}, cal={len(X_cal):,}, test={len(X_test):,}")

    print("[UQ-BANDED] training 3-class RandomForestClassifier")
    clf = RandomForestClassifier(
        n_estimators=300, max_depth=14, min_samples_split=7,
        class_weight="balanced", n_jobs=-1, random_state=42,
    )
    clf.fit(X_train, y_train)
    test_acc = float(np.mean(clf.predict(X_test) == y_test))
    print(f"  test accuracy: {test_acc:.3f}")

    print("[UQ-BANDED] calibrating APS conformal predictor")
    mapie_aps = SplitConformalClassifier(
        estimator=clf, confidence_level=1.0 - ALPHA,
        conformity_score="aps", prefit=True, random_state=42,
    )
    mapie_aps.conformalize(X_cal, y_cal)

    del X_train, X_cal, X_test, y_train, y_cal, y_test
    gc.collect()

    extent_mask = None
    suffix = ""
    if extent_mask_path is not None:
        print(f"[UQ-BANDED] loading extent mask {extent_mask_path}")
        extent_mask = _load_mask_array(extent_mask_path, meta["ref_shape"])
        suffix = "_FINAL" if final_mode else "_lithomask"
        print(f"  eligible pixels: {int(extent_mask.sum()):,}")

    print("[UQ-BANDED] computing spatial prefactor (clay + confining-layer)")
    prefactor_2d = compute_spatial_prefactor(
        PRED_DIR / CLAY_RASTER_NAME,
        PRED_DIR / CONFINING_RASTER_NAME,
        ref_shape=meta["ref_shape"],
    )
    _valid_pre = prefactor_2d[np.isfinite(prefactor_2d)]
    pre_min = float(_valid_pre.min())
    pre_med = float(np.median(_valid_pre))
    pre_max = float(_valid_pre.max())
    print(f"  prefactor: n={_valid_pre.size:,} min={pre_min:.4f} "
          f"median={pre_med:.4f} max={pre_max:.4f}")

    print("[UQ-BANDED] predicting banded storage loss globally (tiled)")
    loss_lo, loss_mid, loss_hi = predict_banded(
        mapie_aps, meta, extent_mask=extent_mask, prefactor_2d=prefactor_2d,
    )
    del mapie_aps, clf
    gc.collect()

    total_lo = float(np.sum(loss_lo)) / 1e9
    total_mid = float(np.sum(loss_mid)) / 1e9
    total_hi = float(np.sum(loss_hi)) / 1e9
    print(f"  global totals [km^3/yr]: low={total_lo:.4f}  mid={total_mid:.4f}  "
          f"high={total_hi:.4f}")

    print("[UQ-BANDED] writing rasters")
    write_raster(UQ_DIR / f"GLOBAL_storage_loss{suffix}_q05.tif", loss_lo, meta)
    write_raster(UQ_DIR / f"GLOBAL_storage_loss{suffix}_q50.tif", loss_mid, meta)
    write_raster(UQ_DIR / f"GLOBAL_storage_loss{suffix}_q95.tif", loss_hi, meta)

    print("[UQ-BANDED] rendering figure")
    totals = dict(low=total_lo, mid=total_mid, high=total_hi)
    fig_uq_banded(loss_lo, loss_mid, loss_hi, meta, totals)

    print("[UQ-BANDED] per-continent breakdown")
    breakdown = continent_breakdown(loss_lo, loss_mid, loss_hi, meta)
    for cname, stats in sorted(breakdown.items(),
                                key=lambda x: -x[1]["mid_km3_yr"]):
        print(f"  {cname}: {stats['low_km3_yr']:.4f} / "
              f"{stats['mid_km3_yr']:.4f} / {stats['high_km3_yr']:.4f}")

    headline = (f"Globally, {total_mid:.2f} km\u00b3/yr "
                f"[{total_lo:.2f}\u2013{total_hi:.2f}] of permanent aquifer "
                f"storage capacity has been lost.")

    summary = {
        "formula": ("f_inel(confining) * n(clay) * \u0394b * A "
                    "(physics-correct Formula C; Galloway 2011, "
                    "Freeze & Cherry 1979)"),
        "spatial_prefactor_mode": True,
        "lithology_mask_applied": extent_mask is not None,
        "extent_mask_path": (str(extent_mask_path)
                             if extent_mask_path is not None else None),
        "eligible_pixels": (int(extent_mask.sum())
                            if extent_mask is not None else None),
        "prefactor_mode": "spatial",
        "prefactor_fallback_scalar": PREFACTOR,
        "prefactor_stats": {
            "min": pre_min,
            "median": pre_med,
            "max": pre_max,
        },
        "alpha": ALPHA,
        "global_total_low_km3_yr": round(total_lo, 4),
        "global_total_median_km3_yr": round(total_mid, 4),
        "global_total_high_km3_yr": round(total_hi, 4),
        "hasan_2023_reference_km3_yr": 17.0,
        "hasan_comparability_ratio_median": round(total_mid / 17.0, 3),
        "previous_value": ("3.13 km\u00b3/yr [1.72\u20134.53] "
                           "(Formula B: S_sk\u00d7b_c prefactor 0.0015)"),
        "hasan_2023_context": ("Hasan et al. 2023 reported 17 km\u00b3/yr "
                               "using prefactor 1.0 (no porosity or "
                               "inelastic correction)."),
        "per_continent": breakdown,
        "headline": headline,
        "runtime_sec": round(time.time() - t0, 1),
    }
    json_name = ("global_storage_loss_FINAL_summary.json" if final_mode
                 else "global_uq_banded_summary.json")
    out_json = FIG_DIR / json_name
    out_json.write_text(json.dumps(summary, indent=2))
    print(f"\n[UQ-BANDED] done in {summary['runtime_sec']:.1f}s")
    print(json.dumps(summary, indent=2))
    return summary


def _cli():
    p = argparse.ArgumentParser(description=__doc__)
    g = p.add_mutually_exclusive_group()
    g.add_argument("--extent-mask", type=str, default=None,
                   help="Optional 0/1 extent mask GeoTIFF applied during prediction.")
    g.add_argument("--apply-mask-to-existing", type=str, default=None,
                   help="Apply a mask to previously-written unmasked q05/q50/q95 "
                        "rasters without retraining.")
    p.add_argument("--final", action="store_true",
                   help="Write Phase-1 locked outputs (GLOBAL_storage_loss_FINAL_*) "
                        "and global_storage_loss_FINAL_summary.json. Requires "
                        "--extent-mask.")
    return p.parse_args()


if __name__ == "__main__":
    args = _cli()
    if args.apply_mask_to_existing is not None:
        apply_mask_to_existing(args.apply_mask_to_existing)
    else:
        run(extent_mask_path=args.extent_mask, final_mode=args.final)
