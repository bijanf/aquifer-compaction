"""Ratio of aquitard capacity-loss rate to modelled groundwater-storage decline.

Compaction expels water that belongs to the groundwater-storage decline of the
same cell, so loss / decline should lie between 0 and 1. Inputs: ISIMIP3b
groundwstor (WaterGAP2-2e, CWatM), the stored consolidation-model and 1 degree
capacity-loss rasters, and the stored GRACE trend. Output: capacity_loss_mass_balance.json.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import xarray as xr
from scipy.stats import spearmanr

import capacity_common as cc

PERIODS = {
    "2002_2014": (2002, 2014),
    "1991_2014": (1991, 2014),
    "1901_2014": (1901, 2014),
    "2010_2014": (2010, 2014),
}
CLIP_KG_M2 = {"watergap": 1.0e4, "cwatm": 1.0e5}
HEADS_SUBDIR = {"watergap": "heads", "cwatm": "heads_cwatm"}
PERCENTILES = (10, 25, 50, 75, 90)


def ols_slope(values: np.ndarray, years: np.ndarray) -> np.ndarray:
    """Slope along axis 0; NaN where any value in the window is missing."""
    t = years - years.mean()
    mean = values.mean(axis=0)
    slope = ((values - mean) * t[:, None, None]).sum(axis=0) / (t**2).sum()
    return np.where(np.isfinite(values).all(axis=0), slope, np.nan)


def groundwater_trends(ghm: str) -> dict:
    """Ensemble-mean groundwstor trend (cm water per year) for each period."""
    sums = {p: [] for p in PERIODS}
    for gcm in cc.GCMS:
        path = cc.HEADS_ROOT / HEADS_SUBDIR[ghm] / gcm / "historical_groundwstor_yearly.nc"
        with xr.open_dataset(path, decode_times=False) as ds:
            stor = ds["groundwstor"].values.astype(np.float64)
        years = 1901 + np.arange(stor.shape[0])
        stor = np.where(np.isfinite(stor) & (np.abs(stor) < CLIP_KG_M2[ghm]), stor, np.nan)
        stor_cm = stor / 1000.0 * 100.0
        for name, (y0, y1) in PERIODS.items():
            sel = (years >= y0) & (years <= y1)
            sums[name].append(ols_slope(stor_cm[sel], years[sel].astype(float)))
    with np.errstate(all="ignore"):
        return {p: np.nanmean(np.stack(s), axis=0) for p, s in sums.items()}


def km3(trend_cm: np.ndarray, area_m2: np.ndarray) -> np.ndarray:
    """cm/yr over area_m2 as km3/yr."""
    return trend_cm * 1e-2 * area_m2 * 1e-9


def depletion_totals(trend_cm, area, elig_area) -> dict:
    """Global storage-change totals (km3/yr; negative is decline)."""
    ok = np.isfinite(trend_cm)
    tr = np.where(ok, trend_cm, 0.0)
    e = elig_area > 0
    return {
        "n_land_cells": int(ok.sum()),
        "net_all_land": float(km3(tr, area).sum()),
        "declining_cells_only": float(km3(np.where(tr < 0, tr, 0.0), area).sum()),
        "n_eligible_cells_with_trend": int((ok & e).sum()),
        "eligible_cells_total_cell_area": float(km3(tr[e], area[e]).sum()),
        "eligible_cells_declining_total_cell_area": float(km3(np.minimum(tr[e], 0), area[e]).sum()),
        "eligible_cells_scaled_by_eligible_area": float(km3(tr[e], elig_area[e]).sum()),
        "eligible_cells_declining_scaled_by_eligible_area": float(
            km3(np.minimum(tr[e], 0), elig_area[e]).sum()
        ),
    }


def ratio_stats(loss_km3, decline_km3, mask) -> dict:
    """Per-cell and aggregate statistics of loss / decline on the cells in mask."""
    loss, dec = loss_km3[mask], decline_km3[mask]
    r = loss / dec
    out = {
        "n_cells": int(mask.sum()),
        "mean": float(r.mean()),
        "share_cells_ratio_gt_1": float((r > 1).mean()),
        "share_of_loss_in_cells_ratio_gt_1": float(loss[r > 1].sum() / loss.sum()),
        "sum_loss_km3_yr": float(loss.sum()),
        "sum_decline_km3_yr": float(dec.sum()),
        "aggregate_ratio": float(loss.sum() / dec.sum()),
    }
    out.update({f"p{q}": float(np.percentile(r, q)) for q in PERCENTILES})
    return out


def cell_ratio_block(loss_km3, trend_cm, area, elig_area, label_loss_total) -> dict:
    """Statistics for one loss field and one groundwater trend field."""
    ok = np.isfinite(trend_cm)
    tr = np.where(ok, trend_cm, 0.0)
    decline = km3(-np.minimum(tr, 0.0), area)
    decline_elig = km3(-np.minimum(tr, 0.0), elig_area)
    e = elig_area > 0
    declining = ok & (tr < 0)
    pos = declining & (loss_km3 > 0)
    res = {
        "loss_total_km3_yr": float(loss_km3.sum()),
        "declining_and_positive_loss": ratio_stats(loss_km3, decline, pos),
        "declining_and_positive_loss_decline_scaled_by_eligible_share": ratio_stats(
            loss_km3, decline_elig, pos
        ),
    }
    res["aggregate_all_eligible_cells"] = {
        "loss_km3_yr": float(loss_km3[e].sum()),
        "decline_km3_yr_total_cell_area": float(decline[e].sum()),
        "decline_km3_yr_eligible_area": float(decline_elig[e].sum()),
        "ratio_total_cell_area": float(loss_km3[e].sum() / decline[e].sum()),
        "ratio_eligible_area": float(loss_km3[e].sum() / decline_elig[e].sum()),
        "ratio_vs_net_change_total_cell_area": float(
            loss_km3[e].sum() / -km3(tr[e], area[e]).sum()
        ),
    }
    res["aggregate_all_land"] = {
        "loss_km3_yr": float(loss_km3.sum()),
        "decline_km3_yr": float(decline.sum()),
        "ratio": float(loss_km3.sum() / decline.sum()),
        "ratio_vs_net_change": float(loss_km3.sum() / -km3(tr, area).sum()),
    }
    res["calibrated_global_rate_vs_global_depletion"] = {
        "loss_km3_yr": label_loss_total,
        "gross_decline_km3_yr": float(decline.sum()),
        "ratio_gross": float(label_loss_total / decline.sum()),
        "net_change_km3_yr": float(km3(tr, area).sum()),
        "ratio_net": float(label_loss_total / -km3(tr, area).sum()),
    }
    return res


def basin_ratios(loss1_km3, gw1_cm, grace1_cm, area1) -> dict:
    """Aggregate loss / decline per basin box on the 1 degree grid, declining cells only."""
    out = {}
    for name, box in cc.BASINS.items():
        sl = cc.box_slices(box)
        entry = {}
        for key, trend, thr in (("groundwater", gw1_cm, 0.0), ("grace_tws", grace1_cm, -0.1)):
            t, lo, a = trend[sl], loss1_km3[sl], area1[sl]
            m = np.isfinite(t) & (t < thr) & (lo > 0)
            dec = km3(-t[m], a[m]).sum()
            entry[key] = {
                "n_cells": int(m.sum()),
                "loss_km3_yr": float(lo[m].sum()),
                "decline_km3_yr": float(dec),
                "aggregate_ratio": float(lo[m].sum() / dec) if m.any() else None,
                "median_ratio": float(np.median(lo[m] / km3(-t[m], a[m]))) if m.any() else None,
            }
        out[name] = entry
    return out


def reference_raster_block(gw_cm_1deg, grace_cm_1deg, label) -> dict:
    """1 degree capacity-loss raster against groundwater and GRACE trends."""
    cap_path = cc.GRACE_DIR / "capacity_loss_1deg_global_alpha9.tif"
    cap = cc.read_raster(cap_path)
    area1 = cc.cell_area_m2(1.0)
    loss = np.where(np.isfinite(cap) & (cap > 0), km3(cap, area1), 0.0)
    res = {
        "capacity_loss_file": str(cap_path.name),
        "total_loss_km3_yr": float(loss.sum()),
        "groundwater_trend_used": label,
    }
    for thr in (0.0, -0.1):
        for key, trend in (("groundwater", gw_cm_1deg), ("grace_tws", grace_cm_1deg)):
            ok = np.isfinite(trend)
            tr = np.where(ok, trend, 0.0)
            m = ok & (tr < thr) & (loss > 0)
            res[f"{key}_trend_below_{thr}"] = ratio_stats(loss, km3(-np.minimum(tr, 0), area1), m)
    res["basins"] = basin_ratios(loss, gw_cm_1deg, grace_cm_1deg, area1)
    return res


def verify_stored_watergap_trend(gw_trends_2002_2014: dict) -> dict:
    """Compare the stored watergap_trend_2002_2019.tif with a recomputation."""
    stored = cc.read_raster(cc.GRACE_DIR / "watergap_trend_2002_2019.tif")
    mine = gw_trends_2002_2014
    both = np.isfinite(stored) & np.isfinite(mine)
    return {
        "n_both": int(both.sum()),
        "correlation_with_2002_2014_recomputed": float(np.corrcoef(stored[both], mine[both])[0, 1]),
        "max_abs_difference_cm_yr": float(np.abs(stored[both] - mine[both]).max()),
        "stored_sum_cm_yr": float(np.nansum(stored)),
    }


EXTRA_REGIONS = {
    "High Plains": (-104.0, 32.0, -97.0, 43.0),
    "Iran Central": (48.0, 29.0, 60.0, 38.0),
    "Arabian Shield": (40.0, 20.0, 55.0, 30.0),
    "Murray-Darling": (140.0, -37.0, 150.0, -29.0),
    "NW Sahara": (1.0, 28.0, 12.0, 35.0),
}


def field_block(loss, trend, area, elig) -> dict:
    """Statistics of loss / groundwater decline on eligible-area and whole-cell-area bases."""
    ok = np.isfinite(trend)
    tr = np.where(ok, trend, 0.0)
    e = elig > 0
    dec_cell = km3(-np.minimum(tr, 0.0), area)
    dec_elig = km3(-np.minimum(tr, 0.0), elig)
    declining = ok & (tr < 0)
    loss_cells = loss > 0
    nondecl = loss_cells & ~declining
    out = {
        "cells_with_loss": int(loss_cells.sum()),
        "cells_with_loss_but_nondeclining_storage": int(nondecl.sum()),
        "loss_share_in_nondeclining_cells": float(loss[nondecl].sum() / loss.sum()),
        "global_ratio_17_over_gross_decline_all_declining_land_cells": float(
            loss.sum() / dec_cell.sum()
        ),
        "gross_decline_all_declining_land_cells_km3_yr": float(dec_cell.sum()),
    }
    for key, dec in (("whole_cell_area", dec_cell), ("eligible_area", dec_elig)):
        m = declining & loss_cells & e
        out[key] = ratio_stats(loss, dec, m)
    return out


def region_masks(shape=(360, 720)) -> dict:
    """Boolean masks per region box on the 0.5 degree grid; first matching box wins."""
    taken = np.zeros(shape, bool)
    masks = {}
    for name, box in {**cc.BASINS, **EXTRA_REGIONS}.items():
        m = np.zeros(shape, bool)
        m[cc.box_slices(box, 0.5)] = True
        masks[name] = m & ~taken
        taken |= m
    masks["Rest of world"] = ~taken
    return masks


def regional_breakdown(fields: dict) -> dict:
    masks = region_masks()
    return {
        name: {
            k: {"km3_yr": float(f[m].sum()), "percent_of_17": float(100 * f[m].sum() / f.sum())}
            for k, f in fields.items()
        }
        for name, m in masks.items()
    }


def top_share(f, q=0.05) -> float:
    v = np.sort(f[f > 0])[::-1]
    return float(v[: max(1, round(q * v.size))].sum() / v.sum())


def field_agreement(fields: dict) -> dict:
    """Spearman correlation and loss overlap between fields over eligible cells."""
    names = list(fields)
    e = np.zeros(next(iter(fields.values())).shape, bool)
    for f in fields.values():
        e |= f > 0
    out = {
        "n_cells_union_with_loss": int(e.sum()),
        "top5pct_cells_share_of_loss": {k: top_share(f) for k, f in fields.items()},
        "spearman": {},
        "share_of_loss_a_where_b_below_1pct_of_b_cell_max": {},
    }
    for i, a in enumerate(names):
        for b in names:
            if a == b:
                continue
            frac = fields[a][e & (fields[b] < 0.01 * fields[b].max())].sum() / fields[a].sum()
            out["share_of_loss_a_where_b_below_1pct_of_b_cell_max"][f"{a}|{b}"] = float(frac)
            if names.index(b) > i:
                out["spearman"][f"{a}|{b}"] = float(spearmanr(fields[a][e], fields[b][e])[0])
    return out


def per_cell_2010_2014_block(trends: dict, out_dir, area, elig) -> dict:
    """Per-cell 2010-2014 consolidation fields against each model's own groundwater trend."""
    fields = cc.cell_fields_2010_2014(out_dir)
    res = {
        "note": "per-cell 2010-2014 rate fields from consolidation_cell_fields.npz; denominator is "
        "the groundwater trend of the same hydrological model as the field",
        "ratio": {},
    }
    for name, loss in fields.items():
        model = name.split("_")[0]
        res["ratio"][name] = {
            p: field_block(loss, trends[model][p], area, elig) for p in ("2002_2014", "2010_2014")
        }
    res["regional_breakdown_2010_2014"] = regional_breakdown(fields)
    res["agreement_between_fields"] = field_agreement(fields)
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default=str(cc.DEFAULT_OUT))
    args = ap.parse_args()
    out = Path(args.out)
    t0 = time.time()
    area = cc.cell_area_m2(0.5)
    fields = cc.consolidation_fields(out)
    elig = fields["eligible_area_m2"]
    result = {
        "eligible_cells": int((elig > 0).sum()),
        "eligible_area_km2": float(elig.sum() * 1e-6),
        "alpha": cc.calibrated_alpha(),
    }
    result["consolidation_fields"] = {
        "mean_1901_2014_total_km3_yr": float(fields["mean_1901_2014"].sum()),
        "pattern_2010_2014_total_km3_yr": float(fields["pattern_2010_2014"].sum()),
        "cumulative_1901_2014_total_km3": float(fields["cumulative_km3"].sum()),
    }
    result["groundwater_trends"], result["ratio_consolidation"] = {}, {}
    all_trends = {}
    for ghm in ("watergap", "cwatm"):
        try:
            tr = groundwater_trends(ghm)
        except Exception as exc:
            result["groundwater_trends"][ghm] = f"failed: {exc}"
            continue
        all_trends[ghm] = tr
        result["groundwater_trends"][ghm] = {
            p: depletion_totals(t, area, elig) for p, t in tr.items()
        }
        if ghm == "watergap":
            result["stored_watergap_trend_check"] = verify_stored_watergap_trend(tr["2002_2014"])
            gw_wg = tr
        result["ratio_consolidation"][ghm] = {
            "mean_1901_2014_field_vs_1901_2014_trend": cell_ratio_block(
                fields["mean_1901_2014"],
                tr["1901_2014"],
                area,
                elig,
                float(fields["mean_1901_2014"].sum()),
            ),
            "pattern_2010_2014_field_vs_2002_2014_trend": cell_ratio_block(
                fields["pattern_2010_2014"], tr["2002_2014"], area, elig, cc.CALIBRATED_RATE_KM3_YR
            ),
            "pattern_2010_2014_field_vs_1991_2014_trend": cell_ratio_block(
                fields["pattern_2010_2014"], tr["1991_2014"], area, elig, cc.CALIBRATED_RATE_KM3_YR
            ),
        }
    result["consolidation_per_cell_2010_2014"] = per_cell_2010_2014_block(
        all_trends, out, area, elig
    )
    result["labels"] = {
        "ratio_consolidation": "cumulative-pattern proxy (superseded by consolidation_per_cell_2010_2014)",
        "reference_1deg_raster_*": "classifier-based map (includes the porosity and inelastic-share prefactor)",
    }
    stored_wg = cc.read_raster(cc.GRACE_DIR / "watergap_trend_2002_2019.tif")
    stored_gr = cc.read_raster(cc.GRACE_DIR / "grace_trend_2002_2019.tif")
    gr1 = cc.read_raster(cc.GRACE_DIR / "grace_trend_1deg.tif")
    result["reference_1deg_raster_stored_trends"] = reference_raster_block(
        cc.block_mean(stored_wg), gr1, "watergap_trend_2002_2019.tif (block mean to 1 degree)"
    )
    result["reference_1deg_raster_recomputed_2002_2014_trend"] = reference_raster_block(
        cc.block_mean(gw_wg["2002_2014"]), gr1, "ensemble-mean 2002-2014 groundwstor trend"
    )
    result["stored_grace_trend_1deg_vs_block_mean_of_0.5deg_max_abs_diff"] = float(
        np.nanmax(np.abs(gr1 - cc.block_mean(stored_gr)))
    )
    result["runtime_s"] = round(time.time() - t0, 1)
    out.mkdir(parents=True, exist_ok=True)
    (out / "capacity_loss_mass_balance.json").write_text(json.dumps(result, indent=2))
    print(f"wrote {out / 'capacity_loss_mass_balance.json'} in {result['runtime_s']} s")


if __name__ == "__main__":
    main()
