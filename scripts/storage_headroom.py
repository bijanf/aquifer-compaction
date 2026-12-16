"""Storage headroom V = (h_eff - h_pc) * S_y * cell area over unbreached cells of the ensemble-mean
2014 state, for several specific yields, with regional shares, head-margin percentiles and a
comparison with the stored country table. Inputs: stored 2014 states, continuation_crossing_masks.npz (from threshold_crossing.py). Output: storage_headroom.json."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

import common as c
from threshold_crossing import REGION_RULES, region_label

SY_VALUES = [0.05, 0.06, 0.08, 0.10, 0.12, 0.15, 0.18, 0.20, 0.25]
EARTH_R_M = 6_371_000.0


def cell_area() -> np.ndarray:
    phi = np.deg2rad(c.LAT)
    d = np.deg2rad(0.5)
    a = EARTH_R_M**2 * d * (np.sin(phi + d / 2) - np.sin(phi - d / 2))
    return np.broadcast_to(a[:, None], (360, 720))


def pct(x: np.ndarray) -> dict:
    return dict(
        median=float(np.median(x)),
        p05=float(np.percentile(x, 5)),
        p95=float(np.percentile(x, 95)),
        mean=float(x.mean()),
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=c.DEFAULT_OUT)
    args = ap.parse_args()
    st = c.load_states("watergap", ("h_eff", "h_pc", "delta_inel", "delta_elas"))
    mean = {
        k: np.nanmean(np.stack([s[k] for s in st.values()]), axis=0)
        for k in next(iter(st.values()))
    }
    responsive = (np.abs(mean["delta_elas"]) > 1e-6) | (np.abs(mean["delta_inel"]) > 1e-6)
    breached = mean["delta_inel"] > 1e-6
    dh = mean["h_eff"] - mean["h_pc"]
    unbreached = responsive & ~breached & (dh > 0)
    eligible = c.eligible_area_m2(args.out) > 0
    area = cell_area()
    lon2, lat2 = np.meshgrid(c.LON, c.LAT)
    labels = region_label(lat2, lon2)
    masks = {"all_unbreached": unbreached, "eligible_10857_unbreached": unbreached & eligible}
    res = {
        "definition": "unbreached = responsive (|elastic| or |inelastic| > 1e-6 m in the ensemble mean) and "
        "ensemble-mean inelastic <= 1e-6 m and h_eff - h_pc > 0",
        "n_responsive_cells": int(responsive.sum()),
        "n_responsive_and_eligible": int((responsive & eligible).sum()),
    }
    for name, m in masks.items():
        v12 = dh[m] * 0.12 * area[m] / 1e9
        regions = {}
        for r in [n for n, _ in REGION_RULES] + ["Other"]:
            rm = m & (labels == r)
            regions[r] = dict(
                n=int(rm.sum()), share=float((dh[rm] * area[rm]).sum() / (dh[m] * area[m]).sum())
            )
        res[name] = dict(
            n_cells=int(m.sum()),
            total_km3_by_sy={str(s): float((dh[m] * s * area[m]).sum() / 1e9) for s in SY_VALUES},
            head_margin_m=pct(dh[m]),
            regional_share_at_any_sy=regions,
            largest_cell_share_at_sy_0_12=float(v12.max() / v12.sum()),
        )
    union = np.any([x["delta_inel"] > 1e-4 for x in st.values()], axis=0)
    not_crossed = eligible & ~union
    res["overlap_with_headline_breach_rule"] = dict(
        n_unbreached=int(unbreached.sum()),
        unbreached_as_share_of_10857=float(unbreached.sum() / eligible.sum()),
        n_eligible_not_crossed_raw_1e4_any_model=int(not_crossed.sum()),
        n_unbreached_inside_not_crossed=int((unbreached & not_crossed).sum()),
        n_unbreached_inside_crossed=int((unbreached & union).sum()),
        n_not_crossed_with_nonpositive_margin_or_breached_by_1e6=int(
            (not_crossed & ~unbreached).sum()
        ),
    )
    v12 = np.where(unbreached, dh * 0.12 * area / 1e9, 0.0)
    masks = np.load(args.out / "continuation_crossing_masks.npz")
    pops = {
        "i_positive_margin_ensemble_mean": unbreached,
        "ii_of_i_not_crossed_by_2014_at_least_1_of_5_stored_rule_raw_1e-4": unbreached & ~union,
        "ii_of_i_not_crossed_by_2014_at_least_1_of_5_rerun_0.9mm": unbreached
        & masks["watergap_not_crossed_by_2014_k1"],
        "iii_of_i_not_crossed_by_2100_at_least_1_of_5_0.9mm": unbreached
        & masks["watergap_not_crossed_by_2100_k1"],
    }
    res["populations_sy_0.12"] = {
        k: dict(n_cells=int(m.sum()), volume_km3=float(v12[m].sum())) for k, m in pops.items()
    }
    res["top_ten_cells_share_of_population_i"] = float(
        np.sort(v12[unbreached])[::-1][:10].sum() / v12[unbreached].sum()
    )
    csv = pd.read_csv(c.PHYS / "safe_budget" / "safe_budget_country.csv")
    res["stored_country_table"] = dict(
        n_countries=len(csv),
        n_cells=int(csv.n_cells.sum()),
        sum_km3_sy_0_12=float(csv.safe_pumping_km3.sum()),
        sum_km3_sy_0_06=float(csv.safe_pumping_km3_low.sum()),
        sum_km3_sy_0_18=float(csv.safe_pumping_km3_high.sum()),
    )
    share = np.cumsum(np.sort(csv.safe_pumping_km3.values)[::-1]) / csv.safe_pumping_km3.sum()
    res["stored_country_table"].update(
        n_countries_for_50_percent=int((share < 0.5).sum() + 1),
        n_countries_for_90_percent=int((share < 0.9).sum() + 1),
    )
    c.write_json(args.out / "storage_headroom.json", res)


if __name__ == "__main__":
    main()
