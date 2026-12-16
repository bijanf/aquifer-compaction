"""Sensitivity of the hindcast and the pumping pathways to the initial preconsolidation head rule.

Rules: R0 project rule (median over climate models of each model's 1901-2014 minimum head); R1 and R2 each trajectory
starts at its own minimum head of 1901-1920 and 1901-1950; R3 the ensemble-mean trajectory with its own 1901-1920 minimum.
Inputs are the stored heads and aquitard fields; outputs are preconsolidation_reference_sensitivity.json and a csv of annual global series.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402

import response_time_sensitivity as rts  # noqa: E402
from scripts.physics_hindcast import (  # noqa: E402
    GCMS,
    _effective_storage_coef,
    _ensemble_hpc,
    _load_head_series,
    aggregate_aquitard_to_halfdeg,
)
from scripts.physics_ssp_projection import _historical_baseline, _load_ssp_head_series  # noqa: E402
from src.consolidation import ConsolidationState, step_compaction  # noqa: E402

RULES = {"R0": None, "R1": 20, "R2": 50, "R3": 20}
THRESHOLDS_MM = [0.9, 9.0, 90.0]
LEVELS_MM = {"1mm": 1.0, "1cm": 10.0, "10cm": 100.0, "1m": 1000.0}
WINDOWS = {
    "1921_1960": (1921, 1960),
    "1961_1990": (1961, 1990),
    "1991_2010": (1991, 2010),
    "2010_2014": (2010, 2014),
}
SINGLE_YEARS = [2000, 2005, 2010, 2014]
TAUS = [5.0, 20.0, 50.0]
PCTS = [5, 25, 50, 75, 95]


def initial_state(head, h_pc, project_rule):
    h0 = np.where(np.isfinite(head[0]), head[0], 0.0).astype(np.float32)
    h_pc0 = np.where(np.isfinite(h_pc), h_pc, h0).astype(np.float32)
    h_eff0 = np.minimum(h0, h_pc0) if project_rule else h0
    return ConsolidationState(
        h_eff=h_eff0.copy(),
        h_pc=h_pc0.copy(),
        delta_inel=np.zeros_like(h0),
        delta_elas=np.zeros_like(h0),
    )


def hindcast(heads, h_pcs, params, project_rule):
    """Return final states, annual raw loss (n, T) and cumulative compaction (n, T, cells) per trajectory."""
    b, sskv, sske, tau, area = params
    states, annuals, trajs = [], [], []
    for head, h_pc in zip(heads, h_pcs):
        st = initial_state(head, h_pc, project_rule)
        annual = np.zeros(head.shape[0])
        traj = np.zeros(head.shape, dtype=np.float32)
        for t in range(1, head.shape[0]):
            h_t = np.where(np.isfinite(head[t]), head[t], st.h_eff)
            res = step_compaction(st, h_t, 1.0, b, sskv, sske, tau)
            st = res.state
            annual[t] = np.nansum(res.d_delta_inel * area) / 1.0e9
            traj[t] = st.delta_inel
        states.append(st)
        annuals.append(annual)
        trajs.append(traj)
    return states, np.stack(annuals), np.stack(trajs)


def rule_inputs(rule, heads, project_h_pc):
    """Trajectories and their initial preconsolidation heads under a rule."""
    if rule == "R0":
        return heads, [project_h_pc] * len(heads)
    n = RULES[rule]
    if rule == "R3":
        heads = [np.nanmean(np.stack(heads), axis=0).astype(np.float32)]
    return heads, [np.nanmin(h[:n], axis=0) for h in heads]


def window_means(series):
    years = rts.HINDCAST_YEARS
    out = {
        k: float(series[..., (years >= a) & (years <= b)].mean()) for k, (a, b) in WINDOWS.items()
    }
    out.update({f"y{y}": float(series[..., years == y].mean()) for y in SINGLE_YEARS})
    return out


def crossing_table(traj, alpha, area):
    n_traj, _, n_cell = traj.shape
    out = {}
    for thr_mm in THRESHOLDS_MM:
        above = traj > thr_mm * 1.0e-3 / alpha
        crossed = above.any(axis=1)
        n_cross = crossed.sum(axis=0)
        first = np.where(crossed, rts.HINDCAST_YEARS[np.argmax(above, axis=1)], np.nan)
        e = {
            "at_least_1": float(100.0 * (n_cross >= 1).mean()),
            "at_least_3": float(100.0 * (n_cross >= min(3, n_traj)).mean()) if n_traj > 1 else None,
            "all": float(100.0 * (n_cross >= n_traj).mean()),
            "n_cells_at_least_1": int((n_cross >= 1).sum()),
        }
        if thr_mm in (0.9, 9.0):
            sel = n_cross >= min(3, n_traj)
            if sel.any():
                med = np.nanmedian(first[:, sel], axis=0)
                e["first_year_percentiles_at_least_3_median_of_crossing"] = {
                    str(q): float(np.percentile(med, q)) for q in PCTS
                }
            else:
                e["first_year_percentiles_at_least_3_median_of_crossing"] = None
        out[f"{thr_mm:g}mm"] = e
    return out


def distribution_table(traj, alpha, area):
    comp = traj[:, -1].mean(axis=0).astype(np.float64) * alpha
    loss = comp * area
    out = {}
    for name, mm in LEVELS_MM.items():
        m = comp > mm * 1.0e-3
        out[f"above_{name}"] = {
            "cell_share_percent": float(100.0 * m.mean()),
            "area_share_percent": float(100.0 * area[m].sum() / area.sum()),
        }
    order = np.argsort(loss)[::-1]
    cum = np.cumsum(loss[order]) / loss.sum()
    n = loss.size
    out["top_cells_share_of_cumulative_loss_percent"] = {
        f"top{p}pct": float(100.0 * cum[int(np.ceil(p / 100.0 * n)) - 1]) for p in (1, 5, 10)
    }
    return out


def continuation(ssp_heads, states, params, alpha_hind, rate_2014_cal):
    b, sskv, sske, tau, area = params
    ann = {}
    ann[("BAU", None)] = np.stack(
        [rts.run_series(rts.as_stored(s), h, params)[1] for h, s in zip(ssp_heads, states)]
    )
    for name in ("reduce_2pct", "halt"):
        for tau_r in TAUS:
            ann[(name, tau_r)] = np.stack(
                [
                    rts.run_series(
                        rts.as_stored(s), rts.modulate_head(h, rts.PATHWAYS[name], tau_r), params
                    )[1]
                    for h, s in zip(ssp_heads, states)
                ]
            )
    res, alpha_path = rts.pathway_results(ann, TAUS)
    bau = ann[("BAU", None)]
    i0 = rts.REDUCTION_START - rts.SSP_YEARS[0]
    ens = bau.mean(axis=0)
    peak = int(np.argmax(ens))
    res.update(
        {
            "raw_rate_2015_km3_yr": float(bau[:, 0].mean()),
            "calibrated_rate_2015_hindcast_alpha_km3_yr": float(bau[:, 0].mean() * alpha_hind),
            "rate_2015_over_rate_2014": float(bau[:, 0].mean() * alpha_hind / rate_2014_cal),
            "bau_peak_rate_hindcast_alpha_km3_yr": float(ens[peak] * alpha_hind),
            "bau_peak_year": int(rts.SSP_YEARS[peak]),
            "bau_cum_2025_2100_km3_hindcast_alpha": float(ens[i0:].sum() * alpha_hind),
            "bau_cum_2025_2100_km3_pathway_alpha": res["bau_cum_km3"],
        }
    )
    series = {k: v.mean(axis=0) for k, v in ann.items() if k[0] == "BAU"}
    return res, series[("BAU", None)]


def site_table(traj, alpha, tau0, valid_index):
    thr = 0.9e-3 / alpha
    out = {}
    for name, (_r, _c, i) in rts.site_cells(valid_index).items():
        if i is None:
            out[name] = {"eligible": False}
            continue
        fy = [
            int(rts.first_year(traj[g, :, i] > thr, rts.HINDCAST_YEARS) or 0)
            for g in range(traj.shape[0])
        ]
        cr = [y for y in fy if y > 0]
        out[name] = {
            "eligible": True,
            "tau_b_yr": float(tau0[i]),
            "n_models_crossing_0.9mm": len(cr),
            "median_first_year_of_crossing_models": float(np.median(cr)) if cr else None,
            "mean_calibrated_compaction_2014_mm": float(traj[:, -1, i].mean() * alpha * 1000.0),
        }
    return out


def cell_fields(traj, alpha, area, valid):
    """Ensemble-mean calibrated 2010-2014 rate and 2014 cumulative compaction on the 0.5 degree grid, as thickness and volume."""
    rate = (traj[:, -1].astype(np.float64) - traj[:, -6]).mean(axis=0) / 5.0 * alpha
    cum = traj[:, -1].astype(np.float64).mean(axis=0) * alpha

    def grid(v):
        g = np.full(valid.shape, np.nan)
        g[valid] = v
        return g

    return {
        "rate_2010_2014_m_per_yr": grid(rate),
        "cumulative_2014_m": grid(cum),
        "rate_2010_2014_km3_per_yr": grid(rate * area / 1.0e9),
        "cumulative_2014_km3": grid(cum * area / 1.0e9),
    }


def run(ghm, scales, rules, params0, aq, s_eff, valid, results, csv_rows, fields=None):
    heads_full = [_load_head_series(g, s_eff, ghm=ghm) for g in GCMS]
    project_h_pc = _ensemble_hpc(heads_full)[valid]
    heads = [h[:, valid] for h in heads_full]
    del heads_full
    ssp = [
        _load_ssp_head_series(
            g, "ssp370", s_eff, ghm=ghm, hist_baseline=_historical_baseline(g, ghm)
        )[:, valid]
        for g in GCMS
    ]
    valid_index = {(int(r), int(c)): i for i, (r, c) in enumerate(np.argwhere(valid))}
    b, sskv, sske, tau0, area = params0
    for s in scales:
        params = (b, sskv, sske, tau0 * s, area)
        for rule in rules:
            t0 = time.time()
            hs, hpcs = rule_inputs(rule, heads, project_h_pc)
            states, annual, traj = hindcast(hs, hpcs, params, project_rule=(rule == "R0"))
            raw_rate = float(annual[:, -5:].mean())
            alpha = rts.TARGET_RATE_KM3_YR / raw_rate
            cal = annual * alpha
            n_ref = RULES[rule]
            e = {
                "raw_rate_2010_2014_km3_yr": raw_rate,
                "alpha": alpha,
                "max_raw_compaction_in_reference_period_m": (
                    float(traj[:, n_ref - 1].max()) if n_ref else None
                ),
                "calibrated_rate_mean_km3_yr": window_means(cal.mean(axis=0)),
                "calibrated_rate_model_min_km3_yr": window_means(cal.min(axis=0)),
                "calibrated_rate_model_max_km3_yr": window_means(cal.max(axis=0)),
                "calibrated_cumulative_1901_2014_km3": float(cal.sum(axis=1).mean()),
                "calibrated_cumulative_1901_2014_km3_model_range": [
                    float(cal.sum(axis=1).min()),
                    float(cal.sum(axis=1).max()),
                ],
            }
            y = rts.HINDCAST_YEARS
            e["rate_2014_over_rate_2005"] = float(
                cal.mean(axis=0)[y == 2014][0] / cal.mean(axis=0)[y == 2005][0]
            )
            e["crossing_by_2014"] = crossing_table(traj, alpha, area)
            e["cumulative_compaction_distribution_2014"] = distribution_table(traj, alpha, area)
            ssp_in = ssp if rule != "R3" else [np.nanmean(np.stack(ssp), axis=0).astype(np.float32)]
            e["continuation"], bau_mean = continuation(
                ssp_in, states, params, alpha, float(cal.mean(axis=0)[-1])
            )
            if s == 1.0 and rule in ("R0", "R1"):
                e["sites"] = site_table(traj, alpha, tau0, valid_index)
            results[ghm][f"s_{s:g}"][rule] = e
            if fields is not None and s == 1.0 and rule in ("R0", "R1"):
                for k, v in cell_fields(traj, alpha, area, valid).items():
                    fields[f"{ghm}_s1_{rule}_{k}"] = v
                e["volume_rate_field_sum_2010_2014_km3_yr"] = float(
                    np.nansum(fields[f"{ghm}_s1_{rule}_rate_2010_2014_km3_per_yr"])
                )
            ens_cal = cal.mean(axis=0)
            for yi, yr in enumerate(y):
                csv_rows.append(
                    dict(
                        hydrological_model=ghm,
                        s=s,
                        rule=rule,
                        period="hindcast",
                        year=int(yr),
                        raw_mean_km3_yr=float(annual.mean(axis=0)[yi]),
                        calibrated_mean_km3_yr=float(ens_cal[yi]),
                        calibrated_min_km3_yr=float(cal.min(axis=0)[yi]),
                        calibrated_max_km3_yr=float(cal.max(axis=0)[yi]),
                    )
                )
            for yi, yr in enumerate(rts.SSP_YEARS):
                csv_rows.append(
                    dict(
                        hydrological_model=ghm,
                        s=s,
                        rule=rule,
                        period="bau_continuation",
                        year=int(yr),
                        raw_mean_km3_yr=float(bau_mean[yi]),
                        calibrated_mean_km3_yr=float(bau_mean[yi] * alpha),
                        calibrated_min_km3_yr="",
                        calibrated_max_km3_yr="",
                    )
                )
            e["runtime_s"] = time.time() - t0
            print(
                f"[{ghm} s={s:g} {rule}] raw {raw_rate:.4f} alpha {alpha:.2f} 2014/2005 {e['rate_2014_over_rate_2005']:.2f} "
                f"crossed {e['crossing_by_2014']['0.9mm']['at_least_1']:.1f}% ({e['runtime_s']:.0f} s)",
                flush=True,
            )


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument(
        "--out", type=Path, default=Path(__file__).resolve().parents[1] / "data" / "analysis"
    )
    p.add_argument(
        "--ghm", nargs="+", default=["watergap", "cwatm"], choices=sorted(rts.HINDCAST_SUBDIR)
    )
    p.add_argument("--scales", nargs="+", type=float, default=[1.0, 10.0, 100.0])
    p.add_argument(
        "--export-fields",
        action="store_true",
        help="write consolidation_cell_fields.npz (s = 1, rules R0 and R1)",
    )
    p.add_argument("--rules", nargs="+", default=list(RULES), choices=list(RULES))
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    t_start = time.time()
    aq = aggregate_aquitard_to_halfdeg()
    s_eff = _effective_storage_coef(aq)
    valid = np.isfinite(aq["b"]) & (aq["area_eligible_m2"] > 0)
    params0 = tuple(
        aq[k][valid].astype(np.float64) for k in ("b", "Sskv", "Sske", "tau_b", "area_eligible_m2")
    )
    results = {
        "settings": {
            "scales": args.scales,
            "rules": {k: v for k, v in RULES.items()},
            "tau_response_yr": TAUS,
            "thresholds_mm": THRESHOLDS_MM,
            "n_eligible_cells": int(valid.sum()),
        }
    }
    csv_rows = []
    fields = {} if args.export_fields else None
    for ghm in args.ghm:
        results[ghm] = {f"s_{s:g}": {} for s in args.scales}
        run(ghm, args.scales, args.rules, params0, aq, s_eff, valid, results, csv_rows, fields)
    if fields is not None:
        fields["eligible_area_km2"] = np.where(valid, aq["area_eligible_m2"] / 1.0e6, np.nan)
        fields["lat_deg_north_to_south"] = np.linspace(89.75, -89.75, 360)
        fields["lon_deg_west_to_east"] = np.linspace(-179.75, 179.75, 720)
        np.savez_compressed(args.out / "consolidation_cell_fields.npz", **fields)
    results["settings"]["total_runtime_s"] = time.time() - t_start
    (args.out / "preconsolidation_reference_sensitivity.json").write_text(
        json.dumps(results, indent=1)
    )
    with open(args.out / "preconsolidation_reference_sensitivity_annual.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(csv_rows[0]))
        w.writeheader()
        w.writerows(csv_rows)
    print(f"done in {time.time() - t_start:.0f} s", flush=True)


if __name__ == "__main__":
    main()
