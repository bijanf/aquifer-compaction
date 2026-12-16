"""Main-effect variance partition and extremes of the avoided (2 %/yr) and remaining (halt) shares over the full design.

Reads response_time_sensitivity.json and response_time_sensitivity_pathways.csv from the output folder (hydrological model x
climate model x response time x drainage-time scale) and writes response_time_sensitivity_summary.json.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

FACTORS = ["hydrological_model", "climate_model", "tau_response_yr", "s"]


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument(
        "--out", type=Path, default=Path(__file__).resolve().parents[1] / "data" / "analysis"
    )
    args = p.parse_args()
    rows = list(csv.DictReader(open(args.out / "response_time_sensitivity_pathways.csv")))
    rows = [r for r in rows if r["pathway"] in ("reduce_2pct", "halt")]
    metrics = {
        "avoided_percent_2pct_per_yr": ("reduce_2pct", lambda v: 100.0 - v),
        "remaining_percent_halt": ("halt", lambda v: v),
    }
    levels = {
        f: sorted(
            {r[f] for r in rows}, key=lambda x: float(x) if f in ("tau_response_yr", "s") else x
        )
        for f in FACTORS
    }
    out = {"factor_levels": levels}
    for name, (path, tf) in metrics.items():
        sel = [r for r in rows if r["pathway"] == path]
        y = np.array([tf(float(r["share_of_bau_percent"])) for r in sel])
        grand = y.mean()
        total = ((y - grand) ** 2).sum()
        part = {}
        for f in FACTORS:
            idx = np.array([levels[f].index(r[f]) for r in sel])
            ss = sum(
                (idx == k).sum() * (y[idx == k].mean() - grand) ** 2 for k in range(len(levels[f]))
            )
            part[f] = float(ss / total)
        part["interactions_and_residual"] = float(1.0 - sum(part.values()))

        def combo(r):
            return {f: r[f] for f in FACTORS}

        order = np.argsort(y)
        out[name] = {
            "n_combinations": len(sel),
            "variance_fraction_main_effects": part,
            "all_combinations": {
                "min": float(y[order[0]]),
                "min_at": combo(sel[order[0]]),
                "median": float(np.median(y)),
                "max": float(y[order[-1]]),
                "max_at": combo(sel[order[-1]]),
            },
        }
    js = json.load(open(args.out / "response_time_sensitivity.json"))
    key = {
        "avoided_percent_2pct_per_yr": ("reduce_2pct", "avoided_percent"),
        "remaining_percent_halt": ("halt", "remaining_percent"),
    }
    for name, (pw, field) in key.items():
        vals, labels = [], []
        for ghm in ("watergap", "cwatm"):
            for s, e in js[ghm].items():
                for t, d in e["pathways"].items():
                    if t.startswith("tau_response_"):
                        vals.append(d[pw][field])
                        labels.append(
                            {
                                "hydrological_model": ghm,
                                "s": s[2:],
                                "tau_response_yr": t.split("_")[-1],
                            }
                        )
        vals = np.array(vals)
        o = np.argsort(vals)
        out[name]["ensemble_mean_combinations"] = {
            "n_combinations": len(vals),
            "min": float(vals[o[0]]),
            "min_at": labels[o[0]],
            "median": float(np.median(vals)),
            "max": float(vals[o[-1]]),
            "max_at": labels[o[-1]],
        }
    (args.out / "response_time_sensitivity_summary.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
