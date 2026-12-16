"""Effect of the start year of a pumping reduction on the 2025-2100 storage loss.

For each hydrological model, preconsolidation reference rule, drainage-time scale and head-response time, the 2 %/yr and halt pathways
start in 2025 to 2055 on top of SSP3-7.0; the head equals business as usual until the start year. Reports the cumulative loss,
the avoided share, the loss before the start and the added loss per decade of delay. Output: pathway_start_year.json.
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

STARTS = [2025, 2030, 2035, 2045, 2055]
DECADES = [(2025, 2035), (2035, 2045), (2045, 2055)]
I0 = 2025 - 2015


def case(ssp, states, params, tau_r, name, start):
    return np.stack(
        [
            rts.run_series(
                rts.as_stored(s),
                rts.modulate_head(h, rts.PATHWAYS[name], tau_r, reduction_start=start),
                params,
            )[1]
            for h, s in zip(ssp, states)
        ]
    )


def run(ghm, scales, rules, taus, params0, s_eff, valid, out):
    heads_full = [_load_head_series(g, s_eff, ghm=ghm) for g in GCMS]
    h_pc = _ensemble_hpc(heads_full)[valid]
    heads = [h[:, valid] for h in heads_full]
    del heads_full
    ssp = [
        _load_ssp_head_series(
            g, "ssp370", s_eff, ghm=ghm, hist_baseline=_historical_baseline(g, ghm)
        )[:, valid]
        for g in GCMS
    ]
    b, sskv, sske, tau0, area = params0
    for s in scales:
        params = (b, sskv, sske, tau0 * s, area)
        for rule in rules:
            t0 = time.time()
            hs, hpcs = pre.rule_inputs(rule, heads, h_pc)
            states, _, _ = pre.hindcast(hs, hpcs, params, project_rule=(rule == "R0"))
            bau = np.stack(
                [rts.run_series(rts.as_stored(st), h, params)[1] for h, st in zip(ssp, states)]
            )
            alpha_path = rts.TARGET_RATE_KM3_YR / float(bau[:, 0].mean())
            bau_cum_g = bau[:, I0:].sum(axis=1)
            bau_cum = float(bau[:, I0:].mean(axis=0).sum())
            res = {
                "alpha_pathway": alpha_path,
                "bau_cum_2025_2100_km3": bau_cum * alpha_path,
                "pathways": {},
            }
            for tau_r in taus:
                for name in ("reduce_2pct", "halt"):
                    cum, per_g = {}, {}
                    entry = {}
                    for start in STARTS:
                        a = case(ssp, states, params, tau_r, name, start)
                        cg = a[:, I0:].sum(axis=1)
                        ens = float(a[:, I0:].mean(axis=0).sum())
                        cum[start], per_g[start] = ens, cg
                        k = start - 2015
                        incurred = float(bau[:, I0:k].mean(axis=0).sum()) if k > I0 else 0.0
                        entry[str(start)] = {
                            "cum_km3": ens * alpha_path,
                            "percent_of_bau": 100.0 * ens / bau_cum,
                            "percent_of_bau_per_gcm": (100.0 * cg / bau_cum_g).tolist(),
                            "avoided_percent": 100.0 * (1.0 - ens / bau_cum),
                            "avoided_percent_min": float(100.0 * (1.0 - cg / bau_cum_g).min()),
                            "avoided_percent_max": float(100.0 * (1.0 - cg / bau_cum_g).max()),
                            "incurred_before_start_percent_of_bau": 100.0 * incurred / bau_cum,
                        }
                    delay = {}
                    for a0, a1 in DECADES:
                        dg = 100.0 * (per_g[a1] - per_g[a0]) / bau_cum_g
                        delay[f"{a0}_{a1}"] = {
                            "added_km3": (cum[a1] - cum[a0]) * alpha_path,
                            "added_pp_of_bau": 100.0 * (cum[a1] - cum[a0]) / bau_cum,
                            "added_pp_of_bau_per_gcm_min": float(dg.min()),
                            "added_pp_of_bau_per_gcm_max": float(dg.max()),
                        }
                    d_all = {
                        str(st): {
                            "added_km3_vs_2025": (cum[st] - cum[2025]) * alpha_path,
                            "added_pp_of_bau_vs_2025": 100.0 * (cum[st] - cum[2025]) / bau_cum,
                        }
                        for st in STARTS
                    }
                    res["pathways"][f"{name}_tau{tau_r:g}"] = {
                        "by_start": entry,
                        "cost_of_delay_per_decade": delay,
                        "cost_of_delay_vs_2025": d_all,
                    }
            out[ghm][f"s_{s:g}"][rule] = res
            print(f"[{ghm} s={s:g} {rule}] done {time.time() - t0:.0f} s", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument(
        "--out", type=Path, default=Path(__file__).resolve().parents[1] / "data" / "analysis"
    )
    p.add_argument(
        "--ghm", nargs="+", default=["watergap", "cwatm"], choices=sorted(rts.HINDCAST_SUBDIR)
    )
    p.add_argument("--scales", nargs="+", type=float, default=[1.0, 10.0, 100.0])
    p.add_argument("--rules", nargs="+", default=["R0", "R1"], choices=list(pre.RULES))
    p.add_argument("--tau-response", nargs="+", type=float, default=[5.0, 20.0, 50.0])
    args = p.parse_args()
    t_start = time.time()
    aq = aggregate_aquitard_to_halfdeg()
    s_eff = _effective_storage_coef(aq)
    valid = np.isfinite(aq["b"]) & (aq["area_eligible_m2"] > 0)
    params0 = tuple(
        aq[k][valid].astype(np.float64) for k in ("b", "Sskv", "Sske", "tau_b", "area_eligible_m2")
    )
    out = {
        "settings": {
            "start_years": STARTS,
            "scales": args.scales,
            "rules": args.rules,
            "tau_response_yr": args.tau_response,
        }
    }
    for ghm in args.ghm:
        out[ghm] = {f"s_{s:g}": {} for s in args.scales}
        run(ghm, args.scales, args.rules, args.tau_response, params0, s_eff, valid, out)
    out["settings"]["total_runtime_s"] = time.time() - t_start
    (args.out / "pathway_start_year.json").write_text(json.dumps(out, indent=1))
    print(f"done in {time.time() - t_start:.0f} s", flush=True)


if __name__ == "__main__":
    main()
