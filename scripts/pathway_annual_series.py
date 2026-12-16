"""Annual global loss of storage capacity under four pumping pathways (business as usual, 1 %/yr, 2 %/yr reduction of
drawdown from 2025, immediate halt), SSP3-7.0, head-response time 20 yr, baseline aquitard conductivity, reference rule R0.

WaterGAP2-2e: the stored annual series (pumping_scenarios/avoidable_loss_tau20.csv) reproduce the cumulative volumes of
pathway_volumes.json exactly. CWatM: no annual series are stored, so they are recomputed here with the functions of
response_time_sensitivity.py (same hindcast, same head modulation, re-anchored with alpha_pathway = 17 km3/yr / raw 2015 BAU rate).
Output: data/analysis/pathway_annual_series.csv (model, pathway, year, ensemble-mean km3/yr, min and max over five climate models).
Run: python pathway_annual_series.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import response_time_sensitivity as rts  # noqa: E402
from config import OUTPUT_DIR  # noqa: E402
from scripts.physics_hindcast import (  # noqa: E402
    GCMS,
    _effective_storage_coef,
    _ensemble_hpc,
    _load_head_series,
    aggregate_aquitard_to_halfdeg,
)
from scripts.physics_ssp_projection import _historical_baseline, _load_ssp_head_series  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "data" / "analysis"
PATHS = {"BAU": 0.0, "slow": 0.01, "fast": 0.02, "halt": 1.0}
TAU = 20.0
YEARS = np.arange(2015, 2101)


def stored_watergap() -> list:
    d = pd.read_csv(OUTPUT_DIR / "physics" / "pumping_scenarios" / "avoidable_loss_tau20.csv")
    rows = []
    for sc, g in d.groupby("scenario"):
        p = g.pivot(index="year", columns="gcm", values="calibrated_loss_km3_yr")
        for y in p.index:
            rows.append(
                ("watergap", sc, int(y), p.loc[y].mean(), p.loc[y].min(), p.loc[y].max(), "stored")
            )
    return rows


def recompute(ghm: str) -> list:
    aq = aggregate_aquitard_to_halfdeg()
    s_eff = _effective_storage_coef(aq)
    valid = np.isfinite(aq["b"]) & (aq["area_eligible_m2"] > 0)
    params = tuple(
        aq[k][valid].astype(np.float64) for k in ("b", "Sskv", "Sske", "tau_b", "area_eligible_m2")
    )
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
    states, _, _ = rts.run_hindcast(heads, h_pc, params)
    ann = {}
    for name, p in PATHS.items():
        ann[name] = np.stack(
            [
                rts.run_series(rts.as_stored(st), rts.modulate_head(h, p, TAU), params)[1]
                for h, st in zip(ssp, states)
            ]
        )
    alpha = rts.TARGET_RATE_KM3_YR / float(ann["BAU"][:, 0].mean())
    print(ghm, "alpha_pathway", alpha)
    rows = []
    for name, a in ann.items():
        a = a * alpha
        for i, y in enumerate(YEARS):
            rows.append(
                (ghm, name, int(y), a[:, i].mean(), a[:, i].min(), a[:, i].max(), "recomputed")
            )
    return rows


def main() -> None:
    rows = stored_watergap() + recompute("cwatm")
    df = pd.DataFrame(
        rows,
        columns=["model", "pathway", "year", "mean_km3_yr", "min_km3_yr", "max_km3_yr", "origin"],
    )
    df.to_csv(OUT / "pathway_annual_series.csv", index=False)
    for m, g in df.groupby("model"):
        print(m, g[g.year >= 2025].groupby("pathway").mean_km3_yr.sum().round(1).to_dict())


if __name__ == "__main__":
    main()
