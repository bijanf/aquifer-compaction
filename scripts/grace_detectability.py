"""Can GRACE mascons resolve the modelled capacity-loss signal?

Averages capacity-loss fields (1 degree static map, consolidation-model field)
within JPL RL06.3 mascons, fits per-mascon trends and trend uncertainties, and
repeats the 1 degree blind-spot rule with different GRACE trend definitions.
Inputs: JPL mascon file, stored capacity-loss and GRACE rasters. Output: grace_detectability.json.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import regionmask
import xarray as xr
from shapely.geometry import Point

import capacity_common as cc

START, END = np.datetime64("2002-04-01"), np.datetime64("2020-01-01")
THRESHOLDS = (0.1, 0.2, 0.5, 1.0)
FLOOR_CM_YR, HOTSPOT_CM_YR = 0.1, 0.02


def to_model_grid(a: np.ndarray) -> np.ndarray:
    """Mascon-file grid (south to north, 0..360) to the project grid (north to south, -180..180)."""
    return np.roll(a[..., ::-1, :], -360, axis=-1)


def load_mascons() -> dict:
    """Time series of one cell per mascon, plus the gridded mascon fields."""
    with xr.open_dataset(cc.GRACE_NC) as ds:
        t = ds["time"].values
        sel = (t >= START) & (t < END)
        mid = to_model_grid(ds["mascon_ID"].values).astype(int)
        land = to_model_grid(ds["land_mask"].values)
        scale = to_model_grid(ds["scale_factor"].values)
        lwe = ds["lwe_thickness"].isel(time=sel).values
        unc = ds["uncertainty"].isel(time=sel).values
    lwe, unc = to_model_grid(lwe), to_model_grid(unc)
    ids, first = np.unique(mid.ravel(), return_index=True)
    rows, cols = np.unravel_index(first, mid.shape)
    return {
        "time": t[sel],
        "mid": mid,
        "land": land,
        "scale": scale,
        "ids": ids,
        "series": lwe[:, rows, cols],
        "sigma": unc[:, rows, cols],
        "row": rows,
        "col": cols,
        "lwe_t0": lwe[0],
    }


def design(time_yr: np.ndarray) -> np.ndarray:
    w = 2 * np.pi * (time_yr - time_yr.mean())
    return np.column_stack(
        [
            np.ones_like(w),
            time_yr - time_yr.mean(),
            np.sin(w),
            np.cos(w),
            np.sin(2 * w),
            np.cos(2 * w),
        ]
    )


def fit_trend(time_yr, y, sigma) -> tuple:
    """Trend (cm/yr) and two standard errors: AR(1)-inflated residual and product-based."""
    ok = np.isfinite(y)
    x, y, s = design(time_yr)[ok], y[ok], sigma[ok]
    coef, *_ = np.linalg.lstsq(x, y, rcond=None)
    res = y - x @ coef
    n, p = x.shape
    cov_unit = np.linalg.inv(x.T @ x)[1, 1]
    se_resid = np.sqrt(res @ res / (n - p) * cov_unit)
    r1 = (res[1:] @ res[:-1]) / (res @ res)
    n_eff = n * (1 - r1) / (1 + r1) if r1 > 0 else n
    se_infl = se_resid * np.sqrt(n / n_eff)
    w = 1.0 / s**2
    se_prod = np.sqrt(np.linalg.inv((x * w[:, None]).T @ x)[1, 1])
    return coef[1], se_resid, se_infl, se_prod, r1


def mascon_trends(m: dict) -> dict:
    """Fit every mascon; returns arrays indexed like m['ids']."""
    time_yr = m["time"].astype("datetime64[D]").astype(float) / 365.25 + 1970.0
    out = np.array(
        [fit_trend(time_yr, m["series"][:, i], m["sigma"][:, i]) for i in range(m["ids"].size)]
    )
    return {
        "trend": out[:, 0],
        "se_resid": out[:, 1],
        "se_inflated": out[:, 2],
        "se_product": out[:, 3],
        "r1": out[:, 4],
    }


def mascon_sum(field: np.ndarray, mid: np.ndarray, ids: np.ndarray) -> np.ndarray:
    idx = np.searchsorted(ids, mid.ravel())
    return np.bincount(idx, weights=field.ravel(), minlength=ids.size)


def pct(a: np.ndarray, qs=(5, 50, 95)) -> dict:
    return {f"p{q}": float(np.nanpercentile(a, q)) for q in qs}


def signal_distribution(loss_km3, area, m, tr) -> tuple:
    """Mascon-mean signal statistics and detectability shares for one loss field."""
    ids, mid = m["ids"], m["mid"]
    vol = mascon_sum(loss_km3, mid, ids)
    marea = mascon_sum(area, mid, ids)
    land_frac = mascon_sum(area * (m["land"] == 1), mid, ids) / marea
    signal = vol * 1e9 / marea * 100.0
    has = vol > 0
    total = vol.sum()
    dist = {
        "n_mascons_with_loss": int(has.sum()),
        "total_loss_km3_yr": float(total),
        "max": float(signal.max()),
        "p99": float(np.percentile(signal[has], 99)),
        "p95": float(np.percentile(signal[has], 95)),
        "p50": float(np.percentile(signal[has], 50)),
    }
    dist["share_of_loss_in_mascons_below_cm_yr"] = {
        str(t): float(vol[signal < t].sum() / total) for t in THRESHOLDS
    }
    det = {}
    for name in ("se_inflated", "se_product"):
        det[f"signal_below_2sigma_{name}"] = float(vol[signal < 2 * tr[name]].sum() / total)
    det["signal_below_2sigma_se_resid"] = float(vol[signal < 2 * tr["se_resid"]].sum() / total)
    det["signal_below_10pct_abs_trend"] = float(
        vol[signal < 0.1 * np.abs(tr["trend"])].sum() / total
    )
    det["signal_below_10pct_abs_trend_declining_only"] = float(
        vol[(signal < 0.1 * np.abs(tr["trend"])) & (tr["trend"] < 0)].sum() / total
    )
    dist["detectability_share_of_loss"] = det
    return dist, {"vol": vol, "signal": signal, "area": marea, "land_frac": land_frac}


def country_names(lat, lon) -> list:
    """Country at each point; nearest country polygon for points over water."""
    countries = regionmask.defined_regions.natural_earth_v5_0_0.countries_110
    names = []
    for la, lo in zip(lat, lon):
        hit = float(countries.mask(np.array([lo]), np.array([la])).values[0, 0])
        if np.isfinite(hit):
            names.append(countries.names[int(hit)])
            continue
        pt = Point(lo, la)
        dist = [(g.distance(pt), n) for g, n in zip(countries.polygons, countries.names)]
        names.append(f"{min(dist)[1]} (nearest, offshore)")
    return names


def top_mascons(loss_km3, m, tr, stats, n=15, by_ratio=False) -> list:
    """The n mascons with the largest loss, with centre, signal, trend and uncertainty."""
    ids, mid = m["ids"], m["mid"]
    lat = np.repeat(cc.halfdeg_lat()[:, None], 720, axis=1)
    lon = np.repeat(cc.halfdeg_lon()[None, :], 360, axis=0)
    key = stats["signal"] / (2 * tr["se_inflated"]) if by_ratio else stats["vol"]
    order = np.argsort(np.where(stats["vol"] > 0, key, -np.inf))[::-1][:n]
    rows = []
    for k in order:
        cells = mid == ids[k]
        la, lo = lat[cells], lon[cells]
        centre = (
            float(la.mean()),
            float(
                np.degrees(np.arctan2(np.sin(np.radians(lo)).mean(), np.cos(np.radians(lo)).mean()))
            ),
        )
        heavy = np.argmax(np.where(cells, loss_km3, -1.0))
        r, c = np.unravel_index(heavy, loss_km3.shape)
        rows.append(
            {
                "mascon_id": int(ids[k]),
                "centre_lat": centre[0],
                "centre_lon": centre[1],
                "largest_loss_cell_lat": float(lat[r, c]),
                "largest_loss_cell_lon": float(lon[r, c]),
                "loss_km3_yr": float(stats["vol"][k]),
                "mascon_mean_signal_cm_yr": float(stats["signal"][k]),
                "grace_trend_cm_yr": float(tr["trend"][k]),
                "two_sigma_trend_inflated_cm_yr": float(2 * tr["se_inflated"][k]),
                "two_sigma_trend_product_cm_yr": float(2 * tr["se_product"][k]),
                "signal_over_2sigma_inflated": float(
                    stats["signal"][k] / (2 * tr["se_inflated"][k])
                ),
                "signal_over_abs_trend": float(stats["signal"][k] / abs(tr["trend"][k])),
            }
        )
    names = country_names(
        [r["largest_loss_cell_lat"] for r in rows], [r["largest_loss_cell_lon"] for r in rows]
    )
    for r, nm in zip(rows, names):
        r["place_from_largest_loss_cell"] = nm
    return rows


def blind_spot(cap_cm, grace_cm, area1_m2) -> dict:
    """Blind-spot rule of the irreversibility-fraction analysis on 1 degree grids."""
    vol = np.where(np.isfinite(cap_cm), cap_cm * 1e-2 * area1_m2 * 1e-9, 0.0)
    blind = (
        np.isfinite(cap_cm)
        & (cap_cm > HOTSPOT_CM_YR)
        & np.isfinite(grace_cm)
        & (np.abs(grace_cm) < FLOOR_CM_YR)
    )
    return {
        "n_cells": int(blind.sum()),
        "blind_km3_yr": float(vol[blind].sum()),
        "total_km3_yr": float(vol.sum()),
        "share": float(vol[blind].sum() / vol.sum()),
    }


def blind_spot_variants(m, tr, out_files) -> dict:
    """Blind-spot share for stored, mascon-native and scale-factor-adjusted trends."""
    area1 = cc.cell_area_m2(1.0)
    trend_cell = tr["trend"][np.searchsorted(m["ids"], m["mid"].ravel())].reshape(m["mid"].shape)
    grace = {
        "stored_grace_trend_1deg.tif": cc.read_raster(cc.GRACE_DIR / "grace_trend_1deg.tif"),
        "mascon_native_harmonic_trend": cc.block_mean(trend_cell),
        "mascon_trend_times_scale_factor": cc.block_mean(trend_cell * m["scale"]),
    }
    res = {}
    for fname in out_files:
        cap = cc.read_raster(cc.GRACE_DIR / fname)
        res[fname] = {k: blind_spot(cap, g, area1) for k, g in grace.items()}
    return res


def trend_agreement(m, tr) -> dict:
    """Compare the harmonic mascon trend with the stored plain-OLS 2002-2019 trend."""
    stored = cc.read_raster(cc.GRACE_DIR / "grace_trend_2002_2019.tif")
    mine = tr["trend"][np.searchsorted(m["ids"], m["mid"].ravel())].reshape(m["mid"].shape)
    ok = np.isfinite(stored) & np.isfinite(mine)
    land = ok & (m["land"] == 1)
    cell_rows, cell_cols = m["row"], m["col"]
    first_cell_stored = stored[cell_rows, cell_cols]
    both = np.isfinite(first_cell_stored)
    nonconst = (
        np.abs(
            m["lwe_t0"]
            - m["lwe_t0"][cell_rows, cell_cols][
                np.searchsorted(m["ids"], m["mid"].ravel()).reshape(m["mid"].shape)
            ]
        )
        > 1e-9
    )
    return {
        "correlation_all_cells": float(np.corrcoef(stored[ok], mine[ok])[0, 1]),
        "correlation_land_cells": float(np.corrcoef(stored[land], mine[land])[0, 1]),
        "median_abs_difference_land_cm_yr": float(np.median(np.abs(stored[land] - mine[land]))),
        "share_of_cells_whose_value_differs_from_first_mascon_cell_at_first_month": float(
            nonconst.mean()
        ),
        "correlation_first_cell_stored_vs_harmonic_per_mascon": float(
            np.corrcoef(first_cell_stored[both], tr["trend"][both])[0, 1]
        ),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default=str(cc.DEFAULT_OUT))
    args = ap.parse_args()
    out = Path(args.out)
    t0 = time.time()
    area = cc.cell_area_m2(0.5)
    m = load_mascons()
    tr = mascon_trends(m)
    n_months = int(m["time"].size)
    land_frac = mascon_sum(area * (m["land"] == 1), m["mid"], m["ids"]) / mascon_sum(
        area, m["mid"], m["ids"]
    )
    land = land_frac >= 0.5
    result = {
        "n_months": n_months,
        "n_mascons": int(m["ids"].size),
        "n_land_mascons_land_fraction_ge_0.5": int(land.sum()),
        "period": "2002-04 to 2019-12",
        "trend_agreement_with_stored": trend_agreement(m, tr),
    }
    result["trend_uncertainty_2sigma_cm_yr_land_mascons"] = {
        "residual_ar1_inflated": {
            "median": float(np.median(2 * tr["se_inflated"][land])),
            **{k: v for k, v in pct(2 * tr["se_inflated"][land], (5, 95)).items()},
        },
        "residual_not_inflated": {
            "median": float(np.median(2 * tr["se_resid"][land])),
            **pct(2 * tr["se_resid"][land], (5, 95)),
        },
        "product_uncertainty_independent_errors": {
            "median": float(np.median(2 * tr["se_product"][land])),
            **pct(2 * tr["se_product"][land], (5, 95)),
        },
        "median_lag1_autocorrelation": float(np.median(tr["r1"][land])),
        "median_abs_trend": float(np.median(np.abs(tr["trend"][land]))),
    }
    cap1 = cc.read_raster(cc.GRACE_DIR / "capacity_loss_1deg_global_alpha9.tif")
    cap_half = np.nan_to_num(np.kron(cap1, np.ones((2, 2))))
    fields = {
        "static_1deg_reference_raster": cap_half * 1e-2 * area * 1e-9,
        "consolidation_pattern_2010_2014": cc.consolidation_fields(out)["pattern_2010_2014"],
    }
    result["forward_test"] = {}
    for name, loss in fields.items():
        dist, stats = signal_distribution(loss, area, m, tr)
        dist["top_15_mascons"] = top_mascons(loss, m, tr, stats)
        result["forward_test"][name] = dist
    result["forward_test_labels"] = {
        "forward_test": "static_1deg_reference_raster: classifier-based map (includes the porosity "
        "and inelastic-share prefactor); consolidation_pattern_2010_2014: cumulative-pattern proxy"
    }
    result["forward_test_per_cell_2010_2014"] = {}
    for name, loss in cc.cell_fields_2010_2014(out).items():
        dist, stats = signal_distribution(loss, area, m, tr)
        if name.startswith("watergap"):
            dist["top_10_by_signal_over_2sigma_inflated"] = top_mascons(
                loss, m, tr, stats, 10, by_ratio=True
            )
        result["forward_test_per_cell_2010_2014"][name] = dist
    result["blind_spot"] = blind_spot_variants(
        m,
        tr,
        [
            "capacity_loss_1deg.tif",
            "capacity_loss_1deg_global_alpha9.tif",
            "capacity_loss_1deg_regional.tif",
            "capacity_loss_1deg_regional_v17.tif",
        ],
    )
    stored = json.loads((cc.GRACE_DIR / "irreversibility_fraction_summary.json").read_text())
    result["stored_summary"] = {
        k: stored[k]
        for k in (
            "global_modelled_capacity_loss_km3_per_yr",
            "grace_invisible_capacity_loss_km3_per_yr",
            "grace_invisible_fraction",
            "n_cells_with_ir_frac",
        )
    }
    result["runtime_s"] = round(time.time() - t0, 1)
    out.mkdir(parents=True, exist_ok=True)
    (out / "grace_detectability.json").write_text(json.dumps(result, indent=2))
    print(f"wrote {out / 'grace_detectability.json'} in {result['runtime_s']} s")


if __name__ == "__main__":
    main()
