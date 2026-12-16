"""Pumping pathways with a spatially distributed head-response time.

Replaces the single response time of the pathway kernel by a per-cell value drawn from a lognormal distribution (median
20 yr) and assigned at random, by rank of the aquitard drainage time, or by rank of the business-as-usual loss, then
compares the global avoided (2 %/yr) and remaining (halt) shares with the uniform case. Output: distributed_response_time.json.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
from scipy.special import ndtri  # noqa: E402

import preconsolidation_reference_sensitivity as pre  # noqa: E402
import response_time_sensitivity as rts  # noqa: E402
from scripts.physics_hindcast import (  # noqa: E402
    GCMS,
    _effective_storage_coef,
    _ensemble_hpc,
    _load_head_series,
    aggregate_aquitard_to_halfdeg,
)
from scripts.physics_ssp_projection import _historical_baseline, _load_ssp_head_series  # noqa: E402

MEDIAN_TAU = 20.0
SIGMAS = [0.5, 1.0]
N_ASSIGN = 20
I0 = rts.REDUCTION_START - rts.SSP_YEARS[0]


def modulate_head_cells(head, p, tau_cells, reduction_start=rts.REDUCTION_START, year0=2015):
    """Head anomaly relative to the start-year head scaled by f_eff with a per-cell response time (head shape (T, cells))."""
    years = np.arange(head.shape[0]) + year0
    i0 = reduction_start - year0
    ref = head[i0]
    dt = np.maximum(years - reduction_start, 0).astype(np.float32)[:, None]
    f_pump = np.power(max(1.0 - p, 0.0), dt)
    f_eff = 1.0 + (f_pump - 1.0) * (1.0 - np.exp(-dt / tau_cells[None, :].astype(np.float32)))
    out = head.copy()
    out[i0:] = (ref[None] + (head - ref[None]) * f_eff)[i0:]
    return out


def cumulative_2025_2100(ssp, states, params, tau_cells_by_gcm, p):
    return np.array(
        [
            rts.run_series(rts.as_stored(s), modulate_head_cells(h, p, t), params)[1][I0:].sum()
            for h, s, t in zip(ssp, states, tau_cells_by_gcm)
        ]
    )


def lognormal_values(sigma, n):
    return MEDIAN_TAU * np.exp(sigma * ndtri((np.arange(n) + 0.5) / n))


def evaluate(ssp, states, params, tau_by_gcm, bau_cum, bau_cell_share):
    """Ensemble-mean avoided and remaining shares and the BAU loss share in slow-response cells."""
    two = cumulative_2025_2100(ssp, states, params, tau_by_gcm, 0.02)
    halt = cumulative_2025_2100(ssp, states, params, tau_by_gcm, 1.0)
    out = {
        "avoided_2pct_percent": float(100.0 * (1.0 - two.mean() / bau_cum.mean())),
        "remaining_halt_percent": float(100.0 * halt.mean() / bau_cum.mean()),
    }
    for thr in (50, 100):
        out[f"bau_loss_share_tau_above_{thr}_percent"] = float(
            100.0 * np.mean([w[t > thr].sum() for w, t in zip(bau_cell_share, tau_by_gcm)])
        )
    return out


def summarize(runs):
    return {
        k: {
            "mean": float(np.mean([r[k] for r in runs])),
            "min": float(np.min([r[k] for r in runs])),
            "max": float(np.max([r[k] for r in runs])),
        }
        for k in runs[0]
    }


def run_case(ghm, s, rule, heads, project_h_pc, ssp, params0, results):
    t0 = time.time()
    b, sskv, sske, tau0, area = params0
    params = (b, sskv, sske, tau0 * s, area)
    hs, hpcs = pre.rule_inputs(rule, heads, project_h_pc)
    states, _, _ = pre.hindcast(hs, hpcs, params, project_rule=(rule == "R0"))
    ssp_in = ssp if rule != "R3" else [np.nanmean(np.stack(ssp), axis=0).astype(np.float32)]
    n = tau0.size
    bau_cum, cell_share = [], []
    for h, st in zip(ssp_in, states):
        _, a, traj = rts.run_series(rts.as_stored(st), h, params, keep_traj=True)
        bau_cum.append(a[I0:].sum())
        loss = (traj[-1].astype(np.float64) - traj[I0 - 1]) * area
        cell_share.append(loss / loss.sum())
    bau_cum = np.array(bau_cum)
    g = len(ssp_in)
    case = {
        "D0_uniform_20": evaluate(
            ssp_in, states, params, [np.full(n, MEDIAN_TAU)] * g, bau_cum, cell_share
        )
    }
    for sigma in SIGMAS:
        vals = lognormal_values(sigma, n)
        runs = []
        for seed in range(N_ASSIGN):
            rng = np.random.default_rng(1000 + seed)
            runs.append(
                evaluate(
                    ssp_in, states, params, [vals[rng.permutation(n)]] * g, bau_cum, cell_share
                )
            )
        case[f"D1_random_sigma_{sigma:g}"] = summarize(runs)
        tau_rank = np.empty(n)
        tau_rank[np.argsort(tau0, kind="stable")] = vals
        case[f"D2_rank_by_tau_b_sigma_{sigma:g}"] = evaluate(
            ssp_in, states, params, [tau_rank] * g, bau_cum, cell_share
        )
        by_loss = []
        for w in cell_share:
            t = np.empty(n)
            t[np.argsort(w, kind="stable")] = vals
            by_loss.append(t)
        case[f"D3_rank_by_bau_loss_sigma_{sigma:g}"] = evaluate(
            ssp_in, states, params, by_loss, bau_cum, cell_share
        )
    case["runtime_s"] = time.time() - t0
    results[ghm][f"s_{s:g}"][rule] = case
    d0 = case["D0_uniform_20"]
    print(
        f"[{ghm} s={s:g} {rule}] D0 avoided {d0['avoided_2pct_percent']:.1f} remaining {d0['remaining_halt_percent']:.1f} "
        f"({case['runtime_s']:.0f} s)",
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
    p.add_argument("--scales", nargs="+", type=float, default=[1.0, 100.0])
    p.add_argument("--rules", nargs="+", default=["R0", "R1"], choices=list(pre.RULES))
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
            "median_tau_response_yr": MEDIAN_TAU,
            "sigma_ln_tau": SIGMAS,
            "n_random_assignments": N_ASSIGN,
            "seeds": "numpy default_rng(1000 + k), k = 0..19",
            "scales": args.scales,
            "rules": args.rules,
            "lognormal_values": "quantiles ((i + 0.5) / n) of the lognormal, identical distribution in every assignment",
        }
    }
    for ghm in args.ghm:
        results[ghm] = {f"s_{s:g}": {} for s in args.scales}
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
        for s in args.scales:
            for rule in args.rules:
                run_case(ghm, s, rule, heads, project_h_pc, ssp, params0, results)
    results["settings"]["total_runtime_s"] = time.time() - t_start
    (args.out / "distributed_response_time.json").write_text(json.dumps(results, indent=1))
    print(f"done in {time.time() - t_start:.0f} s", flush=True)


if __name__ == "__main__":
    main()
