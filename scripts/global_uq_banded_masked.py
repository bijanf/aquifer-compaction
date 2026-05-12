"""
MAPIE-masked global UQ-banded permanent aquifer storage-capacity loss.

Same physics as global_uq_banded.py (Formula C, PREFACTOR=0.20) but restricts
the storage-loss sum to pixels where the MAPIE conformal prediction set at
alpha=0.10 EXCLUDES class 0 (<1 cm/yr).  This is the Type-I-controlled subset:
only pixels where the classifier confidently flags subsidence >= 1 cm/yr.

Outputs:
    model_output/UQ/GLOBAL_storage_loss_MAPIEmasked_{q05,q50,q95}.tif
    figures/global_uq_banded_masked_summary.json
    figures/global_storage_loss_UQbanded_masked.{png,pdf}
"""
from __future__ import annotations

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
from src.storage_loss_constants import PREFACTOR, RATE_MIDPOINTS_M_PER_YR

PRED_DIR = Path(PREDICTORS_DIR)
UQ_DIR = OUTPUT_DIR / "UQ"
UQ_DIR.mkdir(parents=True, exist_ok=True)
FIG_DIR = REPO_ROOT / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

CLASSES = np.array([1, 5, 10])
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


def predict_banded_masked(mapie_model, meta):
    """Predict UQ-banded storage loss, masking pixels where class 0 is in set."""
    rasters, feature_names = get_raster_paths()
    h, w = meta["ref_shape"]
    t = meta["ref_transform"]

    loss_lo = np.zeros((h, w), dtype=np.float64)
    loss_mid = np.zeros((h, w), dtype=np.float64)
    loss_hi = np.zeros((h, w), dtype=np.float64)
    mask_pass = np.zeros((h, w), dtype=np.uint8)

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
        tile_mask = np.zeros(len(idx), dtype=np.uint8)

        for i in range(0, len(idx), CHUNK):
            end = min(i + CHUNK, len(idx))
            _, ps = mapie_model.predict_set(X_tile[i:end])
            in_set = ps[:, :, 0]  # (n, 3) boolean: columns = classes 1, 5, 10
            for j in range(end - i):
                if in_set[j, 0]:
                    continue
                tile_mask[i + j] = 1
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

        for rates, dest in [(lo_rates, loss_lo), (mid_rates, loss_mid),
                            (hi_rates, loss_hi)]:
            pixel_loss = PREFACTOR * rates * areas[row_idx]
            tile = np.zeros(nr * w, dtype=np.float64)
            tile[idx] = pixel_loss
            dest[r0:r1, :] = tile.reshape(nr, w)

        m_flat = np.zeros(nr * w, dtype=np.uint8)
        m_flat[idx] = tile_mask
        mask_pass[r0:r1, :] = m_flat.reshape(nr, w)

        if ti % 5 == 0:
            print(f"  tile {ti}/{n_tiles}: {len(idx):,} pixels, "
                  f"{int(tile_mask.sum()):,} pass mask")
        gc.collect()

    for src in handles.values():
        src.close()

    return loss_lo, loss_mid, loss_hi, mask_pass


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


def fig_uq_banded_masked(loss_lo, loss_mid, loss_hi, meta, totals):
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
        "MAPIE-masked permanent aquifer storage-capacity loss\n"
        "Type-I-controlled subset (class 0 excluded from prediction set at α = 0.10)",
        fontsize=13, y=0.98,
    )
    fig.savefig(FIG_DIR / "global_storage_loss_UQbanded_masked.png",
                dpi=300, bbox_inches="tight")
    fig.savefig(FIG_DIR / "global_storage_loss_UQbanded_masked.pdf",
                bbox_inches="tight")
    plt.close(fig)
    print("  wrote figures/global_storage_loss_UQbanded_masked.{png,pdf}")


def run():
    t0 = time.time()

    print("[UQ-MASKED] loading global training data")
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

    print("[UQ-MASKED] training 3-class RandomForestClassifier")
    clf = RandomForestClassifier(
        n_estimators=300, max_depth=14, min_samples_split=7,
        class_weight="balanced", n_jobs=-1, random_state=42,
    )
    clf.fit(X_train, y_train)
    test_acc = float(np.mean(clf.predict(X_test) == y_test))
    print(f"  test accuracy: {test_acc:.3f}")

    print("[UQ-MASKED] calibrating APS conformal predictor")
    mapie_aps = SplitConformalClassifier(
        estimator=clf, confidence_level=1.0 - ALPHA,
        conformity_score="aps", prefit=True, random_state=42,
    )
    mapie_aps.conformalize(X_cal, y_cal)

    del X_train, X_cal, X_test, y_train, y_cal, y_test
    gc.collect()

    print("[UQ-MASKED] predicting masked banded storage loss globally (tiled)")
    loss_lo, loss_mid, loss_hi, mask_pass = predict_banded_masked(mapie_aps, meta)
    del mapie_aps, clf
    gc.collect()

    total_lo = float(np.sum(loss_lo)) / 1e9
    total_mid = float(np.sum(loss_mid)) / 1e9
    total_hi = float(np.sum(loss_hi)) / 1e9
    n_pass = int(np.sum(mask_pass))
    n_land = int(np.sum(mask_pass >= 0) - np.sum(mask_pass == 0))

    h, w = meta["ref_shape"]
    t = meta["ref_transform"]
    rasters, _ = get_raster_paths()
    with rasterio.open(rasters[list(rasters.keys())[0]]) as src:
        sample = src.read(1)
        if src.nodata is not None:
            n_land_total = int(np.sum(sample != src.nodata))
        else:
            n_land_total = int(np.sum(~np.isnan(sample.astype(float))))
        del sample

    pct_pass = round(n_pass / n_land_total * 100, 4) if n_land_total > 0 else 0.0

    print(f"  global totals [km^3/yr]: low={total_lo:.4f}  mid={total_mid:.4f}  "
          f"high={total_hi:.4f}")
    print(f"  pixels passing mask: {n_pass:,} ({pct_pass:.2f}% of land)")

    print("[UQ-MASKED] writing rasters")
    write_raster(UQ_DIR / "GLOBAL_storage_loss_MAPIEmasked_q05.tif", loss_lo, meta)
    write_raster(UQ_DIR / "GLOBAL_storage_loss_MAPIEmasked_q50.tif", loss_mid, meta)
    write_raster(UQ_DIR / "GLOBAL_storage_loss_MAPIEmasked_q95.tif", loss_hi, meta)

    print("[UQ-MASKED] rendering figure")
    totals = dict(low=total_lo, mid=total_mid, high=total_hi)
    fig_uq_banded_masked(loss_lo, loss_mid, loss_hi, meta, totals)

    print("[UQ-MASKED] per-continent breakdown")
    breakdown = continent_breakdown(loss_lo, loss_mid, loss_hi, meta)
    for cname, stats in sorted(breakdown.items(),
                                key=lambda x: -x[1]["mid_km3_yr"]):
        print(f"  {cname}: {stats['low_km3_yr']:.4f} / "
              f"{stats['mid_km3_yr']:.4f} / {stats['high_km3_yr']:.4f}")

    gross_unmasked = json.loads(
        (FIG_DIR / "global_uq_banded_summary.json").read_text()
    )

    headline = (f"Globally, {total_mid:.2f} km\u00b3/yr "
                f"[{total_lo:.2f}\u2013{total_hi:.2f}] of permanent aquifer "
                f"storage capacity has been lost (MAPIE-masked).")

    summary = {
        "formula": ("f_inel=0.5 * n=0.4 * \u0394b * A "
                    "(physics-correct Formula C; Galloway 2011, "
                    "Freeze & Cherry 1979)"),
        "prefactor": PREFACTOR,
        "alpha": ALPHA,
        "mask_rule": "exclude pixel if class 0 (<1 cm/yr) is in MAPIE prediction set",
        "gross_unmasked_median": gross_unmasked["global_total_median_km3_yr"],
        "masked_median": round(total_mid, 4),
        "masked_low": round(total_lo, 4),
        "masked_high": round(total_hi, 4),
        "pixels_passing_mask_count": n_pass,
        "pixels_passing_mask_pct_of_land": pct_pass,
        "comparison_to_Hasan_2023": (
            f"Masked median {total_mid:.2f} km\u00b3/yr vs "
            f"Hasan et al. 2023 reported 17 km\u00b3/yr "
            f"(prefactor 1.0). Ratio: {total_mid / 17:.2f}x. "
            f"Our prefactor 0.20 implies Hasan-equivalent "
            f"{total_mid / 0.20:.2f} km\u00b3/yr."
        ),
        "per_continent": breakdown,
        "headline": headline,
        "runtime_sec": round(time.time() - t0, 1),
    }
    out_json = FIG_DIR / "global_uq_banded_masked_summary.json"
    out_json.write_text(json.dumps(summary, indent=2))
    print(f"\n[UQ-MASKED] done in {summary['runtime_sec']:.1f}s")
    print(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    run()
