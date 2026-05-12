"""
California-only quantile RF retrained on a CONTINUOUS InSAR subsidence target.

Replaces the 3-class midpoint training labels (1, 5, 10 cm/yr) used by the
NA prototype with TRE-ALTAMIRA / CA-DWR Annual-Rate vertical-displacement
mosaic resampled to the 2-km global reference grid and converted to
cm/yr (positive = subsidence). The continuous target removes the
discrete-class saturation that pushed NA test-set 5-95% coverage to
~99% (vs the 90% target).

Outputs (under figures/):
  uq_CA_continuous_calibration.{png,pdf}
  uq_CA_continuous_storage_loss.{png,pdf}
  uq_CA_continuous_hotspots.{png,pdf}
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from rasterio.windows import from_bounds
from sklearn.model_selection import train_test_split

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
from config import PREDICTORS_NA_DIR, REPO_ROOT as _RR  # noqa: F401

CACHE = Path(os.environ.get("MR_GWASSER_DATA",
                            Path(os.environ.get("MR_GWASSER_DATA", "./data"))))
TARGET_TIF = CACHE / "public_insar_CA" / "Subsidence_CA_continuous.tif"
FIG_DIR = REPO_ROOT / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

CA_BBOX = (-125.0, 32.0, -114.0, 42.0)
QUANTILES = [0.05, 0.50, 0.95]
PIXEL_AREA_KM2 = 4.0
CM_TO_KM = 1e-5

AQUIFERS_CA = {
    "Tulare Basin (S. Central Valley)":   (-120.5, 35.0, -118.8, 36.5),
    "San Joaquin Valley (central)":       (-121.5, 36.5, -119.5, 38.0),
    "Sacramento Valley":                  (-122.5, 38.5, -121.0, 40.0),
    "Salinas Valley":                     (-121.7, 36.2, -120.8, 36.9),
    "Santa Clara Valley":                 (-122.2, 37.0, -121.5, 37.6),
    "Cuyama Valley":                      (-120.0, 34.7, -119.4, 35.2),
    "Antelope Valley (Mojave)":           (-118.6, 34.5, -117.6, 35.2),
    "Coachella Valley":                   (-116.6, 33.4, -116.0, 34.0),
    "Imperial Valley":                    (-116.2, 32.5, -114.7, 33.5),
    "Owens Valley":                       (-118.6, 36.4, -117.8, 37.5),
    "Pajaro Valley":                      (-122.0, 36.7, -121.6, 37.0),
    "Oxnard Plain":                       (-119.4, 34.0, -118.9, 34.4),
}

try:
    from quantile_forest import RandomForestQuantileRegressor as _QRF
    _BACKEND = "quantile_forest"
except ImportError:
    from sklearn_quantile import RandomForestQuantileRegressor as _QRF
    _BACKEND = "sklearn_quantile"


def _ca_window(src):
    win = from_bounds(*CA_BBOX, src.transform).round_offsets().round_lengths()
    return win


def load_ca_stack():
    """Stack CA-clipped predictors + continuous subsidence target.

    All NA predictors share the global 2-km grid, so a window read with
    `from_bounds` on the same CA_BBOX gives identical shape/transform
    as the target raster.
    """
    with rasterio.open(TARGET_TIF) as t:
        ref_transform = t.transform
        ref_shape = t.shape
        ref_crs = t.crs
        y_arr = t.read(1).astype(np.float32)
        y_nd = t.nodata
        if y_nd is not None:
            y_arr = np.where(y_arr == y_nd, np.nan, y_arr)

    pred_files = sorted(Path(PREDICTORS_NA_DIR).glob("*.tif"))
    cols = {}
    for p in pred_files:
        if p.stem == "Subsidence":
            continue
        with rasterio.open(p) as src:
            win = _ca_window(src)
            arr = src.read(1, window=win,
                           out_shape=ref_shape).astype(np.float32)
            if src.nodata is not None:
                arr = np.where(arr == src.nodata, np.nan, arr)
        cols[p.stem] = arr.ravel()

    df = pd.DataFrame(cols)
    feat_valid = ~df.isna().any(axis=1).values
    y_flat = y_arr.ravel()
    train_mask = feat_valid & np.isfinite(y_flat)

    X = df.loc[train_mask].reset_index(drop=True)
    y = y_flat[train_mask]
    meta = dict(
        ref_shape=ref_shape, ref_transform=ref_transform, ref_crs=ref_crs,
        full_df=df, grid_valid_mask=feat_valid,
        feature_names=list(df.columns),
    )
    return X, y, meta


def write_raster_like(path: Path, arr_2d: np.ndarray, meta: dict, nodata=-9999.0):
    profile = dict(
        driver="GTiff", height=meta["ref_shape"][0], width=meta["ref_shape"][1],
        count=1, dtype="float32", crs=meta["ref_crs"],
        transform=meta["ref_transform"], nodata=nodata, compress="lzw",
    )
    with rasterio.open(path, "w", **profile) as dst:
        dst.write(arr_2d.astype(np.float32), 1)


def predict_quantile_raster(model, full_df, grid_mask, meta, feature_names):
    X_grid = full_df.loc[grid_mask, feature_names].values
    if _BACKEND == "quantile_forest":
        preds = model.predict(X_grid, quantiles=QUANTILES)
    else:
        preds = np.stack([model.predict(X_grid, q=q) for q in QUANTILES], axis=1)
    out = np.full((len(grid_mask), len(QUANTILES)), np.nan, dtype=np.float32)
    out[grid_mask] = preds
    out = out.reshape(meta["ref_shape"][0], meta["ref_shape"][1], len(QUANTILES))
    return out


def storage_loss_from_rate(rate_cm_yr, clay_ind, confining):
    s_y = 0.25 - 0.24 * np.clip(np.where(np.isnan(clay_ind), 0.0, clay_ind), 0, 1)
    f_inel = np.where(np.where(np.isnan(confining), 0, confining) > 0.5, 0.5, 0.2)
    r = np.where(np.isnan(rate_cm_yr), 0.0, rate_cm_yr)
    r = np.where(r < 1.0, 0.0, r)
    return r * CM_TO_KM * PIXEL_AREA_KM2 * s_y * f_inel


def fig_calibration(y_te, lo, mid, hi, cov, n_train, out_stem):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(5.5, 5.0))
    rng = np.random.default_rng(0)
    n_show = min(2000, len(y_te))
    idx = rng.choice(len(y_te), size=n_show, replace=False)
    ax.errorbar(y_te[idx], mid[idx],
                yerr=[mid[idx] - lo[idx], hi[idx] - mid[idx]],
                fmt="o", ms=2.5, alpha=0.3, lw=0.5,
                color="#1f77b4", ecolor="#888888")
    lims = [float(np.nanmin(y_te)) - 0.5,
            float(np.nanpercentile(y_te, 99.5)) + 1.0]
    ax.plot(lims, lims, "k--", lw=1)
    ax.set_xlim(lims); ax.set_ylim(lims)
    ax.set_xlabel("Observed subsidence rate [cm/yr]\n(TRE-ALTAMIRA / CA-DWR InSAR)")
    ax.set_ylabel("Predicted subsidence rate [cm/yr] (5-95% interval)")
    ax.set_title(
        "California prediction-interval calibration\n"
        f"continuous InSAR target; coverage = {cov:.1%}"
    )
    ax.text(0.03, 0.97,
            f"n train = {n_train:,}\nn test = {len(y_te):,}\n"
            "target 5-95% coverage = 90%",
            transform=ax.transAxes, va="top", ha="left",
            fontsize=9, bbox=dict(facecolor="white", edgecolor="0.7", alpha=0.9))
    fig.tight_layout()
    fig.savefig(FIG_DIR / f"{out_stem}.png", dpi=200)
    fig.savefig(FIG_DIR / f"{out_stem}.pdf")
    plt.close(fig)


def fig_storage_loss_map(q_cube, meta, out_stem):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import cartopy.crs as ccrs
    import cartopy.feature as cfeature

    full_df = meta["full_df"]
    clay = full_df.get("Normalized_clay_indicator",
                       pd.Series(np.zeros(len(full_df)))).values.reshape(meta["ref_shape"])
    confining = full_df.get("Confining_layers",
                            pd.Series(np.zeros(len(full_df)))).values.reshape(meta["ref_shape"])

    losses = []
    for qi in range(3):
        loss = storage_loss_from_rate(q_cube[:, :, qi], clay, confining)
        loss[loss == 0] = np.nan
        losses.append(loss)

    t = meta["ref_transform"]
    h, w = meta["ref_shape"]
    left, top = t.c, t.f
    right = left + t.a * w
    bottom = top + t.e * h
    extent = (left, right, bottom, top)

    proj = ccrs.PlateCarree()
    fig = plt.figure(figsize=(15.5, 5.8))
    titles = ["5th percentile (lower bound)", "Median",
              "95th percentile (upper bound)"]
    for i, (arr, label) in enumerate(zip(losses, titles)):
        ax = fig.add_subplot(1, 3, i + 1, projection=proj)
        finite = arr[np.isfinite(arr)]
        vmax = float(np.percentile(finite, 99)) if finite.size else 1e-5
        im = ax.imshow(arr, extent=extent, origin="upper",
                       transform=proj, cmap="magma_r", vmin=0, vmax=vmax)
        ax.add_feature(cfeature.LAND, facecolor="#f5f5f5", zorder=0)
        ax.add_feature(cfeature.OCEAN, facecolor="#e5eef5", zorder=0)
        ax.coastlines(linewidth=0.5, color="0.3")
        ax.add_feature(cfeature.BORDERS, linewidth=0.4, edgecolor="0.4")
        ax.add_feature(cfeature.STATES, linewidth=0.25, edgecolor="0.55")
        ax.set_extent(extent, crs=proj)
        ax.set_title(label, fontsize=11)
        cb = fig.colorbar(im, ax=ax, orientation="horizontal",
                          pad=0.05, shrink=0.9, extend="max")
        cb.set_label("Storage-capacity loss [km³ per 2×2 km pixel]", fontsize=9)
        cb.ax.tick_params(labelsize=8)
    fig.suptitle(
        "California permanent aquifer storage-capacity loss — "
        "quantile RF on continuous InSAR target",
        fontsize=13, y=1.02,
    )
    fig.savefig(FIG_DIR / f"{out_stem}.png", dpi=200, bbox_inches="tight")
    fig.savefig(FIG_DIR / f"{out_stem}.pdf", bbox_inches="tight")
    plt.close(fig)
    return losses


def _sum_in_bbox_arr(arr, transform, bbox):
    win = from_bounds(*bbox, transform).round_offsets().round_lengths()
    r0, r1 = int(win.row_off), int(win.row_off + win.height)
    c0, c1 = int(win.col_off), int(win.col_off + win.width)
    r0, c0 = max(0, r0), max(0, c0)
    r1 = min(arr.shape[0], r1); c1 = min(arr.shape[1], c1)
    if r1 <= r0 or c1 <= c0:
        return 0.0, 0
    sub = arr[r0:r1, c0:c1]
    return float(np.nansum(sub)), int(np.sum(np.isfinite(sub) & (sub > 0)))


def fig_hotspots(losses, q_cube, meta, out_stem):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rate_med = q_cube[:, :, 1]
    full_df = meta["full_df"]
    clay = full_df.get("Normalized_clay_indicator",
                       pd.Series(np.zeros(len(full_df)))).values.reshape(meta["ref_shape"])

    LITHO_CLAY_THRESH = 0.10
    MIN_SUB_PIXELS = 5  # CA bbox is small; 5 pixels = 20 km^2

    rows = []
    dropped = []
    for name, bbox in AQUIFERS_CA.items():
        win = from_bounds(*bbox, meta["ref_transform"]).round_offsets().round_lengths()
        r0, r1 = max(0, int(win.row_off)), min(meta["ref_shape"][0],
                                                int(win.row_off + win.height))
        c0, c1 = max(0, int(win.col_off)), min(meta["ref_shape"][1],
                                                int(win.col_off + win.width))
        if r1 <= r0 or c1 <= c0:
            dropped.append((name, "outside grid")); continue
        rate_sub = rate_med[r0:r1, c0:c1]
        clay_sub = clay[r0:r1, c0:c1]
        active = np.isfinite(rate_sub) & (rate_sub > 1.0)
        n_active = int(np.sum(active))
        if n_active < MIN_SUB_PIXELS:
            dropped.append((name, f"only {n_active} active pixels")); continue
        clay_mean = float(np.nanmean(clay_sub[active])) if n_active else np.nan
        if not np.isfinite(clay_mean) or clay_mean < LITHO_CLAY_THRESH:
            dropped.append((name, f"low clay ({clay_mean:.2f})")); continue
        sums = []
        for L in losses:
            s, _ = _sum_in_bbox_arr(L, meta["ref_transform"], bbox)
            sums.append(s)
        rows.append({
            "aquifer": name,
            "q05_km3": sums[0], "q50_km3": sums[1], "q95_km3": sums[2],
            "n_active_pixels": n_active, "clay_mean": clay_mean,
        })
    if dropped:
        print("[hotspots] dropped:", dropped)

    df = pd.DataFrame(rows).sort_values("q50_km3", ascending=False).head(10)
    df_plot = df.iloc[::-1]

    fig, ax = plt.subplots(figsize=(8.5, 5.5))
    y = np.arange(len(df_plot))
    xerr_lo = df_plot["q50_km3"].values - df_plot["q05_km3"].values
    xerr_hi = df_plot["q95_km3"].values - df_plot["q50_km3"].values
    ax.barh(y, df_plot["q50_km3"].values,
            xerr=[np.maximum(xerr_lo, 0), np.maximum(xerr_hi, 0)],
            color="#5b8ec2", edgecolor="black",
            error_kw=dict(ecolor="black", lw=1.0, capsize=3))
    ax.set_yticks(y)
    ax.set_yticklabels(df_plot["aquifer"].values)
    ax.set_xlabel("Permanent aquifer storage-capacity loss [km³] "
                  "(median with 5-95% interval)")
    ax.set_title("Top California aquifers ranked by permanent storage-capacity loss\n"
                 "(continuous InSAR-trained quantile RF)")
    ax.grid(axis="x", lw=0.3, alpha=0.5)
    fig.tight_layout()
    fig.savefig(FIG_DIR / f"{out_stem}.png", dpi=200)
    fig.savefig(FIG_DIR / f"{out_stem}.pdf")
    plt.close(fig)
    return df


def run(stage="all"):
    t0 = time.time()
    print(f"[CA-UQ] backend={_BACKEND}, stage={stage}")
    X, y, meta = load_ca_stack()
    print(f"[CA-UQ] training pixels: {len(y)} (CA grid {meta['ref_shape']}, "
          f"valid-feature pixels {int(meta['grid_valid_mask'].sum())})")

    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.3, random_state=567)
    model = _QRF(n_estimators=300, max_depth=16, min_samples_split=5,
                 n_jobs=-1, random_state=42)
    model.fit(X_tr.values, y_tr)
    if _BACKEND == "quantile_forest":
        q_te = model.predict(X_te.values, quantiles=QUANTILES)
        lo, mid, hi = q_te[:, 0], q_te[:, 1], q_te[:, 2]
    else:
        lo  = model.predict(X_te.values, q=0.05)
        mid = model.predict(X_te.values, q=0.50)
        hi  = model.predict(X_te.values, q=0.95)
    cov = float(np.mean((y_te >= lo) & (y_te <= hi)))
    print(f"[CA-UQ] held-out 5-95% coverage: {cov:.1%}")

    if stage in ("calibration", "all"):
        fig_calibration(y_te, lo, mid, hi, cov, len(X_tr),
                        "uq_CA_continuous_calibration")
        print("[CA-UQ] wrote calibration figures")
        if stage == "calibration":
            return

    print("[CA-UQ] predicting full CA quantile cube")
    q_cube = predict_quantile_raster(model, meta["full_df"],
                                     meta["grid_valid_mask"], meta,
                                     meta["feature_names"])

    if stage in ("storage", "all"):
        losses = fig_storage_loss_map(q_cube, meta,
                                      "uq_CA_continuous_storage_loss")
        totals = {q: float(np.nansum(L)) for q, L in zip(["q05", "q50", "q95"],
                                                          losses)}
        print(f"[CA-UQ] storage totals km^3: {totals}")
        if stage == "storage":
            return

    if stage in ("hotspots", "all"):
        df = fig_hotspots(losses, q_cube, meta, "uq_CA_continuous_hotspots")
        print("[CA-UQ] hotspot table:")
        print(df.to_string(index=False))
        (FIG_DIR / "uq_CA_continuous_summary.json").write_text(json.dumps({
            "backend": _BACKEND,
            "n_train": len(X_tr), "n_test": len(X_te),
            "coverage_5_95": cov,
            "valid_pixel_pct": float(meta["grid_valid_mask"].sum()) /
                                np.prod(meta["ref_shape"]),
            "training_pixel_pct_of_grid": len(y) / np.prod(meta["ref_shape"]),
            "hotspots": df.to_dict(orient="records"),
            "runtime_sec": time.time() - t0,
        }, indent=2))


if __name__ == "__main__":
    stage = sys.argv[1] if len(sys.argv) > 1 else "all"
    run(stage=stage)
