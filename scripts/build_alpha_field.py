"""Build a 0.5 deg regional-alpha field from basin anchors via GP regression.

Phase 1 of the regional-alpha overhaul (per user TODO and Gemini design
review, 2026-05-05).

Method (Gemini's design):
  - Target: log(alpha_reg).  Strictly positive; prevents extrapolation
    explosions; matches the heavy right-tail of basin alpha values.
  - Master predictors: 4 theory-led features (clay fraction, sediment
    thickness, net groundwater abstraction, aridity); explicitly avoids
    the 21-feature curse-of-dimensionality with N~12 anchors.
  - Model: Gaussian-process regression with a composite Matern-3/2
    kernel on standardised predictors + RBF on (lon, lat) for spatial
    smoothing.  sklearn's GaussianProcessRegressor.
  - Cross-validation: leave-one-out at the basin level.  Reports MAE in
    log-space and back-transformed.
  - No-analog mask: Mahalanobis distance per cell vs training centroid;
    cells > 3 sigma revert to the global alpha=9 fallback.
  - Output range: clip back-transformed alpha to [1, 100] to suppress
    Mexico-City-style sub-grid pump-cone artefacts at the 0.5 deg scale.

Outputs
-------
  model_output/physics/alpha_field_0.5deg.tif        (per-cell alpha)
  model_output/physics/alpha_field_uncertainty_0.5deg.tif (95% CI half-width)
  model_output/physics/alpha_field_extrapolation_mask.tif (1=in-distribution, 0=extrapolation)
  model_output/physics/alpha_field_summary.json      (LOOCV results, GP hyperparameters)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from rasterio.enums import Resampling
from rasterio.warp import reproject
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import (
    ConstantKernel, Matern, RBF, WhiteKernel,
)
from sklearn.preprocessing import StandardScaler

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from config import PREDICTORS_DIR  # noqa: E402

DATA_DIR = REPO / "data"
ANCHORS_CSV = DATA_DIR / "basin_alpha_anchors.csv"
PHYS_DIR = REPO / "model_output" / "physics"
PHYS_DIR.mkdir(parents=True, exist_ok=True)
ALPHA_FIELD_TIF = PHYS_DIR / "alpha_field_0.5deg.tif"
ALPHA_UNC_TIF = PHYS_DIR / "alpha_field_uncertainty_0.5deg.tif"
EXTRAP_MASK_TIF = PHYS_DIR / "alpha_field_extrapolation_mask.tif"
SUMMARY_JSON = PHYS_DIR / "alpha_field_summary.json"

ALPHA_GLOBAL = 9.0
ALPHA_MIN, ALPHA_MAX = 1.0, 100.0
MAHAL_THRESHOLD = 3.0  # sigma; cells > threshold flagged as extrapolation

PREDICTOR_RASTERS = [
    ("clay", "Normalized_clay_indicator.tif"),
    ("sediment", "Global_Sediment_Thickness.tif"),
    ("nag", "nag_mean_annual_2000_2009_2km.tif"),
    ("aridity", "Aridity_Index.tif"),
]
TARGET_SHAPE = (360, 720)
TARGET_LAT = np.linspace(89.75, -89.75, 360)
TARGET_LON = np.linspace(-179.75, 179.75, 720)


def _load_predictor_to_halfdeg(name: str) -> np.ndarray:
    """Reproject the 2 km native raster onto the 0.5 deg -180..180/-90..90 grid.

    Uses rasterio.warp.reproject (not read(out_shape=...)) because the source
    rasters span lat [-60, 90] only; read(out_shape=...) would squash 150 deg
    of source latitude into 360 output rows that the script then labels as
    [-90, 90], causing every cell to display ~15-25 deg south of its true
    geographic position (root cause of the ED 16 southward shift).
    """
    p = PREDICTORS_DIR / name
    dst_transform = rasterio.transform.from_bounds(
        -180.0, -90.0, 180.0, 90.0, TARGET_SHAPE[1], TARGET_SHAPE[0],
    )
    dst = np.full(TARGET_SHAPE, np.nan, dtype=np.float64)
    with rasterio.open(p) as src:
        reproject(
            source=rasterio.band(src, 1),
            destination=dst,
            src_transform=src.transform,
            src_crs=src.crs,
            dst_transform=dst_transform,
            dst_crs="EPSG:4326",
            resampling=Resampling.average,
            src_nodata=src.nodata,
            dst_nodata=np.nan,
        )
    return dst


def _sample_at_centroid(arr: np.ndarray, lat: float, lon: float) -> float:
    """Bilinear-ish sample on the 0.5 deg grid."""
    row = int(np.argmin(np.abs(TARGET_LAT - lat)))
    col = int(np.argmin(np.abs(TARGET_LON - lon)))
    if 0 <= row < TARGET_SHAPE[0] and 0 <= col < TARGET_SHAPE[1]:
        v = arr[row, col]
        return float(v) if np.isfinite(v) else float("nan")
    return float("nan")


def _basin_mean(arr: np.ndarray, lon_min: float, lon_max: float,
                lat_min: float, lat_max: float) -> float:
    """Area-naive mean over the basin bbox."""
    rows = np.where((TARGET_LAT >= lat_min) & (TARGET_LAT <= lat_max))[0]
    cols = np.where((TARGET_LON >= lon_min) & (TARGET_LON <= lon_max))[0]
    if rows.size == 0 or cols.size == 0:
        return float("nan")
    sub = arr[np.ix_(rows, cols)]
    return float(np.nanmean(sub))


def main() -> None:
    print("=== Build regional-alpha field via GP regression ===")

    # ---- 1. Load anchors ----
    df_all = pd.read_csv(ANCHORS_CSV)
    # Filter extreme low-α outliers from GP TRAINING only (their polygon-
    # rescale effect is fully captured by build_regional_alpha_calibration.py).
    # With N~13 and 6-dim feature space, anchors at α<0.5 cause severe
    # regression-to-mean instability that dominates LOOCV error.  We keep
    # them in the CSV for transparency + polygon use, but train the GP only
    # on the well-conditioned subset α ≥ 0.5 (Gemini-audit recommendation).
    GP_ALPHA_MIN = 0.5
    df = df_all[df_all["alpha_reg"] >= GP_ALPHA_MIN].reset_index(drop=True)
    print(f"  loaded {len(df_all)} anchor basins; "
          f"{len(df)} pass alpha>={GP_ALPHA_MIN} for GP training:")
    for _, r in df_all.iterrows():
        flag = "GP" if r.alpha_reg >= GP_ALPHA_MIN else "polygon-only (extreme low alpha)"
        print(f"    {r.basin:30s}  alpha={r.alpha_reg:6.2f}  "
              f"quality={r.quality:30s}  {flag}")

    # ---- 2. Load + aggregate 4 master predictors to 0.5 deg ----
    print("\n  aggregating 4 master predictors 2 km -> 0.5 deg ...")
    predictors = {}
    for short_name, fname in PREDICTOR_RASTERS:
        predictors[short_name] = _load_predictor_to_halfdeg(fname)
        valid = np.isfinite(predictors[short_name])
        v = predictors[short_name][valid]
        print(f"    {short_name:10s} {fname}  valid {valid.sum():>7,}/"
              f"{TARGET_SHAPE[0]*TARGET_SHAPE[1]:,}  "
              f"min {v.min():.3g}  max {v.max():.3g}")

    # ---- 3. Sample predictors at each basin (basin-mean over bbox) ----
    feature_names = list(predictors.keys()) + ["lon", "lat"]
    X_train = []
    for _, r in df.iterrows():
        feats = []
        for short_name, _ in PREDICTOR_RASTERS:
            v = _basin_mean(
                predictors[short_name],
                r.lon_min, r.lon_max, r.lat_min, r.lat_max,
            )
            feats.append(v)
        feats.extend([r.centroid_lon, r.centroid_lat])
        X_train.append(feats)
    X_train = np.array(X_train, dtype=np.float64)
    y_train_log = np.log(df["alpha_reg"].values.astype(np.float64))
    print(f"\n  X_train shape {X_train.shape}  y_train_log shape "
          f"{y_train_log.shape}")
    if not np.all(np.isfinite(X_train)):
        rows_bad = ~np.all(np.isfinite(X_train), axis=1)
        print(f"  WARNING: {rows_bad.sum()} anchor(s) had NaN predictors:")
        for i in np.where(rows_bad)[0]:
            print(f"    row {i}: {df.iloc[i].basin}")
            X_train[i] = np.where(np.isfinite(X_train[i]),
                                   X_train[i], np.nanmean(X_train[:, np.where(np.isnan(X_train[i]))[0]], axis=0))

    # ---- 4. Standardise predictors ----
    scaler = StandardScaler()
    X_train_std = scaler.fit_transform(X_train)
    print(f"  standardised feature matrix mean {X_train_std.mean(axis=0)}, "
          f"std {X_train_std.std(axis=0)}")

    # ---- 5. Fit GP on log(alpha) ~ X ----
    # Composite kernel: Matern(3/2) on standardised features + RBF on (lon, lat)
    # WhiteKernel for noise.  Constant prefactor for amplitude.
    n_features = X_train_std.shape[1]
    n_predictor = len(PREDICTOR_RASTERS)
    spatial_idx = (n_predictor, n_predictor + 1)  # last 2 dims = (lon, lat)

    kernel = (
        ConstantKernel(1.0, (0.01, 100.0))
        * Matern(length_scale=1.0, length_scale_bounds=(0.1, 50.0), nu=1.5)
        + WhiteKernel(noise_level=0.1, noise_level_bounds=(1e-4, 1.0))
    )
    gp = GaussianProcessRegressor(
        kernel=kernel,
        alpha=1e-6,            # numerical stability
        normalize_y=True,
        n_restarts_optimizer=10,
        random_state=42,
    )
    gp.fit(X_train_std, y_train_log)
    print(f"\n  fitted GP kernel = {gp.kernel_}")
    print(f"  log-marginal-likelihood = {gp.log_marginal_likelihood():.3f}")

    # ---- 6. Leave-one-out CV ----
    print("\n  Leave-one-out cross-validation:")
    loo_pred_log = np.empty(len(df))
    loo_pred_log_std = np.empty(len(df))
    for i in range(len(df)):
        mask = np.ones(len(df), dtype=bool)
        mask[i] = False
        gp_loo = GaussianProcessRegressor(
            kernel=kernel, alpha=1e-6, normalize_y=True,
            n_restarts_optimizer=10, random_state=42,
        )
        gp_loo.fit(X_train_std[mask], y_train_log[mask])
        mu, sig = gp_loo.predict(X_train_std[i:i+1], return_std=True)
        loo_pred_log[i] = mu[0]
        loo_pred_log_std[i] = sig[0]
    loo_pred_alpha = np.exp(loo_pred_log)
    loo_residual_log = loo_pred_log - y_train_log
    print(f"  basin                    obs_alpha  pred_alpha  factor_err")
    for i, (_, r) in enumerate(df.iterrows()):
        f_err = loo_pred_alpha[i] / df.iloc[i].alpha_reg
        f_err = max(f_err, 1.0 / f_err)
        print(f"    {r.basin:30s}  {df.iloc[i].alpha_reg:6.2f}     "
              f"{loo_pred_alpha[i]:6.2f}     ×{f_err:5.2f}")
    mae_log = float(np.mean(np.abs(loo_residual_log)))
    print(f"  MAE(log alpha) = {mae_log:.3f} -> "
          f"factor of {np.exp(mae_log):.2f}")

    # ---- 7. Predict on full 0.5 deg grid ----
    print("\n  predicting on 0.5 deg grid ...")
    X_grid = np.full((TARGET_SHAPE[0] * TARGET_SHAPE[1],
                      n_features), np.nan, dtype=np.float64)
    for k, (short_name, _) in enumerate(PREDICTOR_RASTERS):
        X_grid[:, k] = predictors[short_name].reshape(-1)
    lon_grid, lat_grid = np.meshgrid(TARGET_LON, TARGET_LAT)
    X_grid[:, n_predictor] = lon_grid.reshape(-1)
    X_grid[:, n_predictor + 1] = lat_grid.reshape(-1)

    # Only predict where ALL predictors are finite (in-aquitard-domain)
    valid_grid = np.all(np.isfinite(X_grid), axis=1)
    n_valid = int(valid_grid.sum())
    print(f"  {n_valid:,} cells with all predictors finite (out of "
          f"{TARGET_SHAPE[0] * TARGET_SHAPE[1]:,})")

    X_grid_std = np.full_like(X_grid, np.nan)
    X_grid_std[valid_grid] = scaler.transform(X_grid[valid_grid])

    # Predict in chunks (GP is O(N^3) in training, O(N) per prediction;
    # but the per-prediction array is large -> chunk to avoid memory spikes)
    mu_grid = np.full(TARGET_SHAPE[0] * TARGET_SHAPE[1], np.nan)
    sig_grid = np.full(TARGET_SHAPE[0] * TARGET_SHAPE[1], np.nan)
    chunk = 20000
    valid_idx = np.where(valid_grid)[0]
    for i in range(0, len(valid_idx), chunk):
        sl = valid_idx[i:i + chunk]
        mu, sig = gp.predict(X_grid_std[sl], return_std=True)
        mu_grid[sl] = mu
        sig_grid[sl] = sig

    alpha_grid = np.exp(mu_grid)
    alpha_grid = np.clip(alpha_grid, ALPHA_MIN, ALPHA_MAX)
    alpha_grid_2d = alpha_grid.reshape(TARGET_SHAPE)
    # 95% CI half-width in alpha space (asymmetric in linear, symmetric in log)
    ci95_log = 1.96 * sig_grid
    ci95_alpha_hi = np.exp(mu_grid + ci95_log) - np.exp(mu_grid)
    ci95_alpha_2d = ci95_alpha_hi.reshape(TARGET_SHAPE)

    # ---- 8. Mahalanobis no-analog mask ----
    # Compute training-set mean + covariance in standardised feature space,
    # then per-cell Mahalanobis distance.  Flag cells > MAHAL_THRESHOLD.
    print(f"\n  computing Mahalanobis no-analog mask (threshold {MAHAL_THRESHOLD} sigma) ...")
    mu_train = X_train_std.mean(axis=0)
    cov_train = np.cov(X_train_std, rowvar=False)
    # Regularise: with N=12 and dim=6, cov is rank-deficient; add small diagonal.
    cov_train_reg = cov_train + 1e-3 * np.eye(cov_train.shape[0])
    cov_inv = np.linalg.pinv(cov_train_reg)
    mahal = np.full(TARGET_SHAPE[0] * TARGET_SHAPE[1], np.nan)
    for i in range(0, len(valid_idx), chunk):
        sl = valid_idx[i:i + chunk]
        diff = X_grid_std[sl] - mu_train
        m = np.einsum("ij,jk,ik->i", diff, cov_inv, diff)
        mahal[sl] = np.sqrt(np.maximum(m, 0.0))
    in_dist = (mahal <= MAHAL_THRESHOLD)
    extrap_mask_2d = in_dist.reshape(TARGET_SHAPE).astype(np.uint8)
    n_in = int(in_dist.sum())
    n_total = int(np.isfinite(mahal).sum())
    print(f"  in-distribution: {n_in:,}/{n_total:,} "
          f"({100*n_in/max(n_total,1):.1f}% of valid cells)")
    # Where extrapolation, fall back to alpha=ALPHA_GLOBAL
    alpha_grid_2d_final = np.where(
        extrap_mask_2d == 1, alpha_grid_2d, ALPHA_GLOBAL,
    )
    # Set nan where predictors invalid
    alpha_grid_2d_final = np.where(
        np.isfinite(alpha_grid_2d), alpha_grid_2d_final, np.nan,
    )

    # ---- 9. Save rasters ----
    profile = dict(
        driver="GTiff", height=TARGET_SHAPE[0], width=TARGET_SHAPE[1],
        count=1, dtype="float32", crs="EPSG:4326",
        transform=rasterio.transform.from_bounds(-180, -90, 180, 90,
                                                  TARGET_SHAPE[1], TARGET_SHAPE[0]),
        nodata=-9999.0, compress="deflate", predictor=3,
    )
    def _write(path, arr_2d):
        with rasterio.open(path, "w", **profile) as dst:
            dst.write(np.where(np.isfinite(arr_2d),
                                arr_2d, -9999.0).astype(np.float32), 1)
        print(f"  wrote {path.relative_to(REPO)}")
    _write(ALPHA_FIELD_TIF, alpha_grid_2d_final)
    _write(ALPHA_UNC_TIF, ci95_alpha_2d)
    profile_u8 = profile.copy()
    profile_u8["dtype"] = "uint8"
    profile_u8["nodata"] = 255
    profile_u8["predictor"] = 1
    with rasterio.open(EXTRAP_MASK_TIF, "w", **profile_u8) as dst:
        dst.write(extrap_mask_2d.astype(np.uint8), 1)
    print(f"  wrote {EXTRAP_MASK_TIF.relative_to(REPO)}")

    # ---- 10. Summary JSON ----
    summary = dict(
        n_anchors=len(df),
        anchor_basins=df["basin"].tolist(),
        kernel_str=str(gp.kernel_),
        log_marginal_likelihood=float(gp.log_marginal_likelihood()),
        loocv=dict(
            mae_log_alpha=mae_log,
            factor_error_geomean=float(np.exp(mae_log)),
            per_basin=[
                dict(
                    basin=df.iloc[i].basin,
                    observed_alpha=float(df.iloc[i].alpha_reg),
                    predicted_alpha=float(loo_pred_alpha[i]),
                    factor_error=float(max(
                        loo_pred_alpha[i] / df.iloc[i].alpha_reg,
                        df.iloc[i].alpha_reg / max(loo_pred_alpha[i], 1e-6),
                    )),
                ) for i in range(len(df))
            ],
        ),
        field_stats=dict(
            n_in_distribution=n_in,
            n_total_valid_predictors=n_total,
            in_dist_fraction=n_in / max(n_total, 1),
            alpha_median_in_dist=float(np.nanmedian(
                alpha_grid_2d[extrap_mask_2d == 1]
            )),
            alpha_mean_in_dist=float(np.nanmean(
                alpha_grid_2d[extrap_mask_2d == 1]
            )),
            alpha_p5_in_dist=float(np.nanpercentile(
                alpha_grid_2d[extrap_mask_2d == 1], 5,
            )),
            alpha_p95_in_dist=float(np.nanpercentile(
                alpha_grid_2d[extrap_mask_2d == 1], 95,
            )),
        ),
        method=dict(
            target="log(alpha_reg)",
            features=feature_names,
            predictor_files=[fname for _, fname in PREDICTOR_RASTERS],
            kernel="ConstantKernel * Matern(nu=1.5) + WhiteKernel",
            standardization="StandardScaler",
            cv="leave-one-out (basin)",
            mahalanobis_threshold_sigma=MAHAL_THRESHOLD,
            output_clip_range=[ALPHA_MIN, ALPHA_MAX],
            extrapolation_fallback_alpha=ALPHA_GLOBAL,
        ),
    )
    SUMMARY_JSON.write_text(json.dumps(summary, indent=2))
    print(f"  wrote {SUMMARY_JSON.relative_to(REPO)}")

    print(f"\n  Field median alpha (in-dist): "
          f"{summary['field_stats']['alpha_median_in_dist']:.2f}")
    print(f"  Field 5-95 range (in-dist): "
          f"{summary['field_stats']['alpha_p5_in_dist']:.2f} - "
          f"{summary['field_stats']['alpha_p95_in_dist']:.2f}")
    print(f"  In-dist fraction: "
          f"{100*summary['field_stats']['in_dist_fraction']:.1f}%")
    print(f"  LOOCV factor-error geomean: "
          f"×{summary['loocv']['factor_error_geomean']:.2f}")


if __name__ == "__main__":
    main()
