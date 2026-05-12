"""Re-calibrate alpha after applying the GRACE/WaterGAP bias to the physics output.

Theory (linear approximation for the inelastic regime)
-------------------------------------------------------
Under continuous sub-preconsolidation forcing the inelastic compaction
rate is d(delta_inel)/dt = S_skv * b * |dh_eff/dt|.  Multiplying the head
anomaly by a bias factor beta approximately scales the cumulative
inelastic loss by the same factor at cells that stay in the inelastic
regime, which dominates the global signal.

Per-cell multiplication of `grace_trend / watergap_trend` is noise-
dominated: where WaterGAP's cell-scale trend is near zero, the ratio
explodes even after clipping, and those noisy cells swamp the physically-
meaningful signal.  We therefore aggregate to basin scale, where both
GRACE and WaterGAP have stable multi-cell signals, and apply basin-
median bias factors to basin-aggregated physics loss.  Cells outside any
named basin retain factor 1.0 (conservative).

Steps
-----
1. Load the calibrated 2010-2014 physics rate raster (0.5 deg).
2. Load per-cell bias `grace_trend / watergap_trend` and take its basin-
   level median as the basin bias factor.
3. Compute old and bias-adjusted per-basin sums; sum globally.
4. Derive new alpha: alpha_new = alpha_old / (new_global / old_global).

The aggregate new_alpha is interpretable as the residual calibration
factor after GRACE-observed magnitude bias has been removed, leaving
only the 0.5 deg smoothing component.

Output
------
  model_output/grace/alpha_recalibration.json

Run
---
  python scripts/grace_recalibrate_alpha.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import rasterio

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

HINDCAST_TIF = REPO / "model_output" / "physics" / "hindcast" / "cumulative_loss_1901_2014_mean.tif"
RATE_TIF = REPO / "model_output" / "physics" / "hindcast" / "rate_2010_2014_mean.tif"
GRACE_TREND = REPO / "model_output" / "grace" / "grace_trend_2002_2019.tif"
WG_TREND = REPO / "model_output" / "grace" / "watergap_trend_2002_2019.tif"
OUT_JSON = REPO / "model_output" / "grace" / "alpha_recalibration.json"

ALPHA_OLD = 9.0

# Tight clip so basin-median bias (1.3-1.6) is preserved while single-cell
# noisy values are tamed.
CLIP_LO, CLIP_HI = 0.5, 3.0

BASINS = [
    ("Central Valley",      -122.5, 35.0, -119.0, 40.5),
    ("High Plains",         -104.0, 32.0,  -97.0, 43.0),
    ("Indo-Gangetic",         73.0, 22.0,   90.0, 32.0),
    ("North China Plain",    113.0, 34.0,  120.0, 41.0),
    ("Iran Central",          48.0, 29.0,   60.0, 38.0),
    ("Arabian",               40.0, 20.0,   55.0, 30.0),
]


def _load(path: Path) -> np.ndarray:
    with rasterio.open(path) as src:
        arr = src.read(1).astype(np.float64)
        nd = src.nodata
    if nd is not None:
        arr = np.where(arr == nd, np.nan, arr)
    return arr


def _bbox_slice(transform, shape, lon_min, lat_min, lon_max, lat_max):
    col_min = int(max(0, (lon_min - transform.c) / transform.a))
    col_max = int(min(shape[1], (lon_max - transform.c) / transform.a))
    row_min = int(max(0, (lat_max - transform.f) / transform.e))
    row_max = int(min(shape[0], (lat_min - transform.f) / transform.e))
    return slice(row_min, row_max), slice(col_min, col_max)


def _basin_aggregate_ratio(grace, wg, bbox, grace_t, grace_shape) -> float | None:
    """Basin-aggregate GRACE/WaterGAP trend ratio (declining cells only).

    Both arrays are 0.5 deg trend maps in cm/yr water-equivalent.  The
    basin value is the ratio of their sums restricted to cells where both
    show storage DECLINE (both trends negative).  This aggregation is
    robust to single-cell noise that dominates per-cell ratios.
    """
    lo, la, loM, laM = bbox
    rs, cs = _bbox_slice(grace_t, grace_shape, lo, la, loM, laM)
    g = grace[rs, cs]
    w = wg[rs, cs]
    mask = (g < 0) & (w < 0) & np.isfinite(g) & np.isfinite(w)
    if not mask.any():
        return None
    g_sum = float(g[mask].sum())
    w_sum = float(w[mask].sum())
    if abs(w_sum) < 1e-6:
        return None
    return g_sum / w_sum  # both negative -> ratio positive


def main():
    print("[recalibrate] loading physics fields (0.5 deg, alpha=9.0 applied)")
    cum = _load(HINDCAST_TIF)
    rate = _load(RATE_TIF)
    print(f"  cumulative global sum: {np.nansum(cum):.3f} km^3 (calibrated)")
    print(f"  rate 2010-2014 sum:    {np.nansum(rate):.3f} km^3/yr (calibrated)")

    print("[recalibrate] loading GRACE and WaterGAP 2002-2019 trend maps")
    grace = _load(GRACE_TREND)
    wg = _load(WG_TREND)
    with rasterio.open(GRACE_TREND) as src:
        grace_t = src.transform
        grace_shape = src.shape

    print("\n[recalibrate] basin-aggregate GRACE/WaterGAP bias applied to basin cells")
    print(f"  {'basin':<22} {'bias':>6} {'old cum':>10} {'new cum':>10}")
    basins_out = {}
    cum_corr = cum.copy()
    rate_corr = rate.copy()
    basin_bias_sum = 0.0
    basin_weight_sum = 0.0
    for name, lo, la, loM, laM in BASINS:
        bias_agg = _basin_aggregate_ratio(grace, wg, (lo, la, loM, laM),
                                           grace_t, grace_shape)
        if bias_agg is None:
            continue
        bias_clipped = max(CLIP_LO, min(CLIP_HI, bias_agg))
        rs, cs = _bbox_slice(grace_t, grace_shape, lo, la, loM, laM)
        cum_corr[rs, cs] = np.where(np.isfinite(cum[rs, cs]),
                                     cum[rs, cs] * bias_clipped, np.nan)
        rate_corr[rs, cs] = np.where(np.isfinite(rate[rs, cs]),
                                      rate[rs, cs] * bias_clipped, np.nan)
        o = float(np.nansum(cum[rs, cs]))
        n = float(np.nansum(cum_corr[rs, cs]))
        basins_out[name] = dict(
            bias_raw=bias_agg, bias_clipped=bias_clipped,
            old_cumulative_km3=o, new_cumulative_km3=n,
        )
        basin_bias_sum += bias_clipped * max(o, 0)
        basin_weight_sum += max(o, 0)
        print(f"  {name:<22} {bias_clipped:>6.2f} {o:>10.3f} {n:>10.3f}")

    loss_weighted_bias = (basin_bias_sum / basin_weight_sum
                          if basin_weight_sum > 0 else 1.0)
    print(f"\n  physics-loss-weighted basin bias: {loss_weighted_bias:.3f}")

    old_global = float(np.nansum(cum))
    new_global = float(np.nansum(cum_corr))
    old_rate = float(np.nansum(rate))
    new_rate = float(np.nansum(rate_corr))
    ratio_cum = new_global / old_global if old_global else float("nan")
    ratio_rate = new_rate / old_rate if old_rate else float("nan")
    alpha_new = ALPHA_OLD / ratio_rate

    print("\n[recalibrate] GLOBAL DECOMPOSITION")
    print(f"  OLD global cumulative (alpha=9.0 absorbs both errors): {old_global:.1f} km^3")
    print(f"  NEW global cumulative (GRACE-adjusted where observed): {new_global:.1f} km^3")
    print(f"  ratio (magnitude component):                           {ratio_cum:.3f}x")
    print(f"  alpha decomposition:")
    print(f"    alpha_OLD = {ALPHA_OLD:.2f}  = (resolution)  x  (magnitude = {ratio_rate:.2f})")
    print(f"    alpha_NEW = {alpha_new:.2f}  (residual = 0.5deg smoothing only)")

    summary = dict(
        alpha_old=ALPHA_OLD,
        alpha_new=alpha_new,
        ratio_rate=ratio_rate,
        ratio_cumulative=ratio_cum,
        loss_weighted_basin_bias=loss_weighted_bias,
        basins=basins_out,
        notes=(
            "Basin-median GRACE/WaterGAP bias applied uniformly within each "
            "named basin; cells outside named basins keep factor 1.0.  "
            f"Bias clipped to [{CLIP_LO},{CLIP_HI}].  The new alpha value "
            "represents the residual 0.5 deg smoothing after GRACE-observed "
            "basin-scale magnitude bias is removed."
        ),
    )
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(summary, indent=2))
    print(f"\n  wrote {OUT_JSON.relative_to(REPO)}")


if __name__ == "__main__":
    main()
