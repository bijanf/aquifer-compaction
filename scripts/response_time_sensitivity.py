"""Sensitivity of the consolidation hindcast and the pumping pathways to the aquitard drainage time and the head-response time.

For each hydrological model and drainage-time scale s (tau_b multiplied by s) the 1901-2014 hindcast is rerun for the
five climate models, then the 2015-2100 SSP3-7.0 continuation is run from the rerun state for the business-as-usual,
2 %/yr and halt pathways at several head-response times. Inputs are the stored heads and aquitard fields; outputs are
response_time_sensitivity.json and response_time_sensitivity_pathways.csv in the output folder.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import xarray as xr  # noqa: E402

from config import OUTPUT_DIR  # noqa: E402
from scripts.physics_hindcast import (  # noqa: E402
    GCMS,
    _effective_storage_coef,
    _ensemble_hpc,
    _load_head_series,
    aggregate_aquitard_to_halfdeg,
)
from scripts.physics_ssp_projection import _historical_baseline, _load_ssp_head_series  # noqa: E402
from src.consolidation import ConsolidationState, step_compaction  # noqa: E402

HINDCAST_SUBDIR = {"watergap": "hindcast", "cwatm": "hindcast_cwatm"}
TARGET_RATE_KM3_YR = 17.0
THRESHOLD_MM = 0.9
HINDCAST_YEARS = np.arange(1901, 2015)
SSP_YEARS = np.arange(2015, 2101)
REDUCTION_START = 2025
PATHWAYS = {"BAU": 0.0, "reduce_2pct": 0.02, "halt": 1.0}

SITES = [
    ("Pixley CA", 35.97, -119.29),
    ("Santa Clara Valley CA", 37.35, -121.90),
    ("Antelope Valley CA", 34.70, -118.14),
    ("Las Vegas", 36.17, -115.14),
    ("Eloy AZ", 32.75, -111.55),
    ("Houston", 29.76, -95.37),
    ("Mexico City", 19.43, -99.13),
    ("Venice", 45.44, 12.33),
    ("Ravenna", 44.42, 12.20),
    ("Lorca Spain", 37.67, -1.70),
    ("Konya Turkey", 37.87, 32.48),
    ("Tehran plain", 35.60, 51.20),
    ("Rafsanjan Iran", 30.40, 56.00),
    ("Kolkata", 22.57, 88.36),
    ("Dhaka", 23.80, 90.40),
    ("Bangkok", 13.75, 100.50),
    ("Ho Chi Minh City", 10.80, 106.65),
    ("Hanoi", 21.03, 105.85),
    ("Jakarta", -6.20, 106.85),
    ("Taipei", 25.03, 121.56),
    ("Shanghai", 31.23, 121.47),
    ("Tianjin", 39.13, 117.20),
    ("Cangzhou", 38.30, 116.84),
    ("Beijing", 39.90, 116.40),
    ("Tokyo", 35.68, 139.77),
    ("Osaka", 34.69, 135.50),
]


def modulate_head(head, p, tau_response, reduction_start=REDUCTION_START, year0=2015):
    """Scale the head anomaly relative to the start-year head by f_eff (head shape (T, cells))."""
    if p <= 0.0:
        return head
    years = np.arange(head.shape[0]) + year0
    i0 = reduction_start - year0
    ref = head[i0].copy()
    dt = np.maximum(years - reduction_start, 0).astype(np.float32)
    f_pump = np.power(max(1.0 - p, 0.0), dt).astype(np.float32)
    f_eff = 1.0 + (f_pump - 1.0) * (1.0 - np.exp(-dt / float(tau_response)))
    mult = np.ones(head.shape[0], dtype=np.float32)
    mult[i0:] = f_eff[i0:]
    out = head.copy()
    out[i0:] = (ref[None] + (head - ref[None]) * mult[:, None])[i0:]
    return out


def run_series(state, head, params, keep_traj=False):
    """Advance the state over a head series; return final state, annual raw loss (km3/yr), per-year compaction."""
    b, sskv, sske, tau, area = params
    annual = np.zeros(head.shape[0])
    traj = np.zeros(head.shape, dtype=np.float32) if keep_traj else None
    for t in range(head.shape[0]):
        h_t = np.where(np.isfinite(head[t]), head[t], state.h_eff)
        res = step_compaction(state, h_t, 1.0, b, sskv, sske, tau)
        state = res.state
        annual[t] = np.nansum(res.d_delta_inel * area) / 1.0e9
        if keep_traj:
            traj[t] = state.delta_inel
    return state, annual, traj


def run_hindcast(heads, h_pc, params):
    """Hindcast from the project initial condition; annual loss and per-year cumulative compaction per climate model."""
    states, annuals, trajs = [], [], []
    for head in heads:
        h0 = np.where(np.isfinite(head[0]), head[0], 0.0).astype(np.float32)
        h_pc0 = np.where(np.isfinite(h_pc), h_pc, h0).astype(np.float32)
        state = ConsolidationState(
            h_eff=np.minimum(h0, h_pc0),
            h_pc=h_pc0.copy(),
            delta_inel=np.zeros_like(h0),
            delta_elas=np.zeros_like(h0),
        )
        annual = np.zeros(head.shape[0])
        traj = np.zeros(head.shape, dtype=np.float32)
        for t in range(1, head.shape[0]):
            state, a, _ = run_series(state, head[t : t + 1], params)
            annual[t] = a[0]
            traj[t] = state.delta_inel
        states.append(state)
        annuals.append(annual)
        trajs.append(traj)
    return states, np.stack(annuals), np.stack(trajs)


def as_stored(state):
    """Round-trip a state through float32, as when written to and read from the stored state files."""
    return ConsolidationState(
        *[
            a.astype(np.float32).astype(np.float64)
            for a in (state.h_eff, state.h_pc, state.delta_inel, state.delta_elas)
        ]
    )


def stored_state_difference(state, gcm, ghm, valid):
    ds = xr.open_dataset(OUTPUT_DIR / "physics" / HINDCAST_SUBDIR[ghm] / "state_2014" / f"{gcm}.nc")
    diffs = {}
    for name in ("h_eff", "h_pc", "delta_inel", "delta_elas"):
        stored = np.nan_to_num(ds[name].values)[valid].astype(np.float64)
        diffs[name] = float(np.max(np.abs(getattr(state, name).astype(np.float64) - stored)))
    ds.close()
    return diffs


def crossing_statistics(traj, threshold_m):
    """Threshold crossing by 2014 and first-crossing year distributions; traj is (gcm, year, cell)."""
    n_gcm, _, n_cell = traj.shape
    above = traj > threshold_m
    crossed = above.any(axis=1)
    first = np.where(crossed, HINDCAST_YEARS[np.argmax(above, axis=1)], np.nan)
    n_cross = crossed.sum(axis=0)
    pct = [5, 25, 50, 75, 95]
    out = {
        "n_cells": int(n_cell),
        "any_model": {
            "count": int((n_cross >= 1).sum()),
            "percent": 100.0 * float((n_cross >= 1).mean()),
        },
        "at_least_3_models": {
            "count": int((n_cross >= 3).sum()),
            "percent": 100.0 * float((n_cross >= 3).mean()),
        },
        "at_least_2_models": {
            "count": int((n_cross >= 2).sum()),
            "percent": 100.0 * float((n_cross >= 2).mean()),
        },
        "all_5_models": {
            "count": int((n_cross >= n_gcm).sum()),
            "percent": 100.0 * float((n_cross >= n_gcm).mean()),
        },
        "cells_by_number_of_crossing_models": [int((n_cross == k).sum()) for k in range(n_gcm + 1)],
    }
    any_c = n_cross >= 1
    with np.errstate(all="ignore"):
        earliest = np.nanmin(np.where(np.isnan(first), np.inf, first), axis=0)[any_c]
        median_of_crossing = np.nanmedian(first[:, any_c], axis=0)
        third = np.sort(np.where(np.isnan(first), np.inf, first), axis=0)[2][n_cross >= 3]
    out["first_year_earliest_model"] = {str(q): float(np.percentile(earliest, q)) for q in pct}
    out["first_year_median_of_crossing_models"] = {
        str(q): float(np.percentile(median_of_crossing, q)) for q in pct
    }
    out["first_year_third_earliest_model_cells_with_3plus"] = (
        {str(q): float(np.percentile(third, q)) for q in pct} if third.size else None
    )
    return out, first


def pathway_results(annual_by_pathway, tau_responses):
    """Cumulative 2025-2100 loss, avoided and remaining shares from raw annual losses (gcm, year)."""
    i0 = REDUCTION_START - SSP_YEARS[0]
    bau = annual_by_pathway[("BAU", None)]
    alpha_path = TARGET_RATE_KM3_YR / float(bau[:, 0].mean())
    bau_cum_g = bau[:, i0:].sum(axis=1)
    bau_cum = float(bau[:, i0:].mean(axis=0).sum())
    res = {
        "alpha_pathway": alpha_path,
        "bau_cum_km3": bau_cum * alpha_path,
        "bau_cum_km3_per_gcm": (bau_cum_g * alpha_path).tolist(),
    }
    for tau in tau_responses:
        for name in ("reduce_2pct", "halt"):
            s = annual_by_pathway[(name, tau)]
            cum_g = s[:, i0:].sum(axis=1)
            ens = float(s[:, i0:].mean(axis=0).sum())
            remaining_g = 100.0 * cum_g / bau_cum_g
            res.setdefault(f"tau_response_{tau:g}", {})[name] = {
                "cum_km3": ens * alpha_path,
                "avoided_percent": 100.0 * (1.0 - ens / bau_cum),
                "remaining_percent": 100.0 * ens / bau_cum,
                "avoided_percent_per_gcm": (100.0 - remaining_g).tolist(),
                "avoided_percent_min": float((100.0 - remaining_g).min()),
                "avoided_percent_max": float((100.0 - remaining_g).max()),
                "remaining_percent_per_gcm": remaining_g.tolist(),
                "remaining_percent_min": float(remaining_g.min()),
                "remaining_percent_max": float(remaining_g.max()),
            }
    return res, alpha_path


def site_cells(valid_index):
    """Map each site to its 0.5 degree cell (row, col) and the position among eligible cells (or None)."""
    rows = {}
    for name, lat, lon in SITES:
        r, c = int(np.floor((90.0 - lat) / 0.5)), int(np.floor((lon + 180.0) / 0.5))
        rows[name] = (r, c, valid_index.get((r, c)))
    return rows


def first_year(series_above, years):
    return int(years[np.argmax(series_above)]) if series_above.any() else None


def run_model(ghm, scales, taus, aq, s_eff, valid, params0, args, results, csv_rows):
    t_load = time.time()
    heads_full = [_load_head_series(g, s_eff, ghm=ghm) for g in GCMS]
    h_pc = _ensemble_hpc(heads_full)[valid]
    heads = [h[:, valid] for h in heads_full]
    del heads_full
    ssp_heads = []
    for g in GCMS:
        full = _load_ssp_head_series(
            g, "ssp370", s_eff, ghm=ghm, hist_baseline=_historical_baseline(g, ghm)
        )
        ssp_heads.append(full[:, valid])
    print(f"[{ghm}] heads loaded in {time.time() - t_load:.0f} s", flush=True)
    rows_cols = np.argwhere(valid)
    valid_index = {(int(r), int(c)): i for i, (r, c) in enumerate(rows_cols)}
    sites = site_cells(valid_index)
    b, sskv, sske, tau0, area = params0
    for s in scales:
        t0 = time.time()
        params = (b, sskv, sske, tau0 * s, area)
        states, annual, traj = run_hindcast(heads, h_pc, params)
        raw_rate = float(annual[:, -5:].mean())
        alpha_s = TARGET_RATE_KM3_YR / raw_rate
        cum_km3 = np.array([float(np.sum(st.delta_inel * area)) / 1.0e9 for st in states]) * alpha_s
        entry = {
            "raw_rate_2010_2014_km3_yr": raw_rate,
            "alpha_s": alpha_s,
            "calibrated_cumulative_1901_2014_km3_mean": float(cum_km3.mean()),
            "calibrated_cumulative_1901_2014_km3_per_gcm": cum_km3.tolist(),
        }
        entry["crossing_by_2014"], first = crossing_statistics(
            traj, THRESHOLD_MM * 1.0e-3 / alpha_s
        )
        if s == 1.0:
            entry["max_abs_difference_to_stored_state_2014"] = {
                g: stored_state_difference(st, g, ghm, valid) for g, st in zip(GCMS, states)
            }
        print(
            f"[{ghm} s={s:g}] hindcast {time.time() - t0:.0f} s, raw rate {raw_rate:.4f}, alpha {alpha_s:.3f}, "
            f"crossed {entry['crossing_by_2014']['any_model']['percent']:.1f} %",
            flush=True,
        )
        annual_path, bau_traj = {}, []
        bau_annual = []
        for _g, head, st in zip(GCMS, ssp_heads, states):
            _, a, tr = run_series(as_stored(st), head, params, keep_traj=True)
            bau_annual.append(a)
            bau_traj.append(tr)
        annual_path[("BAU", None)] = np.stack(bau_annual)
        bau_traj = np.stack(bau_traj)
        entry["crossing_by_2100_bau"] = {
            "any_model_count": int(
                (bau_traj[:, -1] > THRESHOLD_MM * 1e-3 / alpha_s).any(axis=0).sum()
            )
        }
        for name in ("reduce_2pct", "halt"):
            for tau in taus:
                ann = []
                for _g, head, st in zip(GCMS, ssp_heads, states):
                    _, a, _ = run_series(
                        as_stored(st), modulate_head(head, PATHWAYS[name], tau), params
                    )
                    ann.append(a)
                annual_path[(name, tau)] = np.stack(ann)
        entry["pathways"], alpha_path = pathway_results(annual_path, taus)
        for (name, tau), arr in annual_path.items():
            i0 = REDUCTION_START - SSP_YEARS[0]
            bau_g = annual_path[("BAU", None)][:, i0:].sum(axis=1)
            for gi, g in enumerate(GCMS):
                cum = float(arr[gi, i0:].sum())
                csv_rows.append(
                    dict(
                        hydrological_model=ghm,
                        s=s,
                        tau_response_yr=("" if tau is None else tau),
                        pathway=name,
                        climate_model=g,
                        cumulative_raw_km3_2025_2100=cum,
                        cumulative_calibrated_km3_2025_2100=cum * alpha_path,
                        share_of_bau_percent=100.0 * cum / float(bau_g[gi]),
                    )
                )
        thr = THRESHOLD_MM * 1.0e-3 / alpha_s
        site_out = {}
        for name, (r, c, i) in sites.items():
            if i is None:
                site_out[name] = {"eligible": False, "cell_row_col": [r, c]}
                continue
            per_gcm = {}
            for gi, g in enumerate(GCMS):
                y = first_year(traj[gi, :, i] > thr, HINDCAST_YEARS)
                y_bau = None if y is not None else first_year(bau_traj[gi, :, i] > thr, SSP_YEARS)
                per_gcm[g] = {
                    "first_crossing_year": y if y is not None else "none by 2014",
                    "first_crossing_year_bau_2015_2100": y_bau,
                    "calibrated_compaction_2014_mm": float(traj[gi, -1, i] * alpha_s * 1000.0),
                }
            site_out[name] = {
                "eligible": True,
                "cell_row_col": [r, c],
                "tau_b_yr_s1": float(tau0[i]),
                "tau_b_yr_scaled": float(tau0[i] * s),
                "per_gcm": per_gcm,
                "mean_calibrated_compaction_2014_mm": float(
                    np.mean([per_gcm[g]["calibrated_compaction_2014_mm"] for g in GCMS])
                ),
            }
        entry["sites"] = site_out
        entry["runtime_s"] = time.time() - t0
        results[ghm][f"s_{s:g}"] = entry
        pw = entry["pathways"]
        print(
            f"[{ghm} s={s:g}] pathways done {time.time() - t0:.0f} s; alpha_path {alpha_path:.3f}, "
            f"BAU {pw['bau_cum_km3']:.0f} km3",
            flush=True,
        )


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument(
        "--out", type=Path, default=Path(__file__).resolve().parents[1] / "data" / "analysis"
    )
    p.add_argument(
        "--ghm", nargs="+", default=["watergap", "cwatm"], choices=sorted(HINDCAST_SUBDIR)
    )
    p.add_argument("--scales", nargs="+", type=float, default=[1.0, 10.0, 100.0])
    p.add_argument("--tau-response", nargs="+", type=float, default=[1.0, 5.0, 10.0, 20.0, 50.0])
    p.add_argument("--tag", default="")
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    t_start = time.time()
    aq = aggregate_aquitard_to_halfdeg()
    s_eff = _effective_storage_coef(aq)
    valid = np.isfinite(aq["b"]) & (aq["area_eligible_m2"] > 0)
    print(f"eligible cells: {int(valid.sum())}", flush=True)
    params0 = tuple(
        aq[k][valid].astype(np.float64) for k in ("b", "Sskv", "Sske", "tau_b", "area_eligible_m2")
    )
    results = {
        "settings": {
            "scales": args.scales,
            "tau_response_yr": args.tau_response,
            "threshold_mm_calibrated": THRESHOLD_MM,
            "target_rate_km3_yr": TARGET_RATE_KM3_YR,
            "pathway_reduction_per_yr": PATHWAYS,
            "reduction_start": REDUCTION_START,
            "ssp": "ssp370",
            "climate_models": GCMS,
            "n_eligible_cells": int(valid.sum()),
        }
    }
    for ghm in args.ghm:
        results[ghm] = {}
    csv_rows = []
    for ghm in args.ghm:
        run_model(
            ghm, args.scales, args.tau_response, aq, s_eff, valid, params0, args, results, csv_rows
        )
    results["settings"]["total_runtime_s"] = time.time() - t_start
    tag = args.tag
    (args.out / f"response_time_sensitivity{tag}.json").write_text(json.dumps(results, indent=1))
    with open(args.out / f"response_time_sensitivity_pathways{tag}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(csv_rows[0]))
        w.writeheader()
        w.writerows(csv_rows)
    print(f"done in {time.time() - t_start:.0f} s", flush=True)


if __name__ == "__main__":
    main()
