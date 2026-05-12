"""Avoidable vs. unavoidable storage loss under stylised pumping-reduction pathways.

Extends ``physics_ssp_projection.py`` to run four pumping scenarios from
2025 onward on top of the SSP3-7.0 WaterGAP head trajectory:

    scenario   pumping_reduction_pct_yr   description
    --------   -------------------------   -----------
    BAU                          0.0       business-as-usual (= SSP3-7.0)
    slow                         1.0       1%/yr linear reduction from 2025
    fast                         2.0       2%/yr linear reduction from 2025
    halt                       100.0       immediate halt in 2025

Aquifer lag is modelled as a single exponential with timescale
``tau_response`` (default 20 yr) applied to the head anomaly relative
to 2024.  The scenario head series is

    h_scenario(t) = h_2024 + f_eff(t) * (h_waterGAP(t) - h_2024)
    f_eff(t) = 1 + (f_pump(t) - 1) * (1 - exp(-(t - 2025)/tau))
    f_pump(t) = (1 - X/100)^(t - 2025)      X = reduction %/yr

At t=2025 f_eff=1 (no instantaneous response).  As t grows, the heads
equilibrate to the reduced-pumping level on timescale ``tau``.

Outputs (under ``model_output/physics/pumping_scenarios/``):

    avoidable_loss.csv     per (GCM, scenario, year) annual loss km^3/yr
    avoidable_summary.csv  cumulative 2025-2100 avoided loss per scenario
    avoidable_summary.json gates and ensemble means
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.consolidation import ConsolidationState, step_compaction  # noqa: E402
from scripts.physics_hindcast import (  # noqa: E402
    GCMS,
    aggregate_aquitard_to_halfdeg,
    _effective_storage_coef,
)
from scripts.physics_ssp_projection import (  # noqa: E402
    _load_ssp_head_series,
    _load_state,
    _load_hindcast_calib,
)

BASELINE_SSP = "ssp370"
TAU_RESPONSE_YR = 20.0

SCENARIOS = [
    ("BAU", 0.0),
    ("slow", 1.0),
    ("fast", 2.0),
    ("halt", 100.0),
]

REPO = Path(__file__).resolve().parents[1]
HINDCAST_DIR = REPO / "model_output" / "physics" / "hindcast"
HINDCAST_JSON = HINDCAST_DIR / "hindcast_ensemble_summary.json"
STATE_DIR = HINDCAST_DIR / "state_2014"

OUTPUT_DIR = REPO / "model_output" / "physics" / "pumping_scenarios"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def _modulate_head(
    head: np.ndarray,         # (T=86, 360, 720) 2015..2100
    pct_per_yr: float,
    tau_yr: float,
    year0: int = 2015,
    reduction_start: int = 2025,
) -> np.ndarray:
    """Scale post-reduction-start head anomaly by scenario factor."""
    if pct_per_yr <= 0.0:
        return head
    T = head.shape[0]
    years = np.arange(T) + year0
    idx_start = reduction_start - year0
    if idx_start < 0 or idx_start >= T:
        return head
    head_ref = head[idx_start].copy()                          # h_2024-ish (at 2025 entry)
    anomaly = head - head_ref[None, :, :]                       # (T, y, x)

    dt = np.maximum(years - reduction_start, 0).astype(np.float32)
    f_pump = np.power(
        max(1.0 - pct_per_yr / 100.0, 0.0), dt
    ).astype(np.float32)
    g_lag = 1.0 - np.exp(-dt / float(tau_yr))
    f_eff = 1.0 + (f_pump - 1.0) * g_lag                        # (T,)

    # Only modify t >= idx_start.
    mult = np.ones(T, dtype=np.float32)
    mult[idx_start:] = f_eff[idx_start:]
    mod = head_ref[None, :, :] + anomaly * mult[:, None, None]
    # Pre-start years keep the WaterGAP forcing untouched.
    out = head.copy()
    out[idx_start:] = mod[idx_start:]
    return out


def _run_scenario(
    gcm: str,
    pct_per_yr: float,
    aq: dict,
    s_eff: np.ndarray,
    tau_yr: float = TAU_RESPONSE_YR,
) -> np.ndarray:
    """Return annual raw loss (km^3/yr, uncalibrated) for one (GCM, scenario)."""
    state14 = _load_state(gcm, STATE_DIR)
    head = _load_ssp_head_series(gcm, BASELINE_SSP, s_eff, ghm="watergap")
    head_mod = _modulate_head(head, pct_per_yr, tau_yr)

    valid_mask = np.isfinite(aq["b"]) & (aq["area_eligible_m2"] > 0)
    b = np.where(valid_mask, aq["b"], 0.0).astype(np.float64)
    sskv = np.where(valid_mask, aq["Sskv"], 0.0).astype(np.float64)
    sske = np.where(valid_mask, aq["Sske"], 0.0).astype(np.float64)
    tau = np.where(valid_mask, aq["tau_b"], 1.0e6).astype(np.float64)
    area = np.where(valid_mask, aq["area_eligible_m2"], 0.0).astype(np.float64)

    state = ConsolidationState(
        h_eff=state14.h_eff.copy(),
        h_pc=state14.h_pc.copy(),
        delta_inel=state14.delta_inel.copy(),
        delta_elas=state14.delta_elas.copy(),
    )
    T = head_mod.shape[0]
    annual_raw = np.zeros(T, dtype=np.float64)
    for t in range(T):
        h_t = np.where(np.isfinite(head_mod[t]), head_mod[t], state.h_eff)
        res = step_compaction(state, h_t, 1.0, b, sskv, sske, tau)
        state = res.state
        vol_m3 = np.nansum(res.d_delta_inel * area)
        annual_raw[t] = vol_m3 / 1.0e9
    return annual_raw


def main(tau_yr: float = TAU_RESPONSE_YR, output_suffix: str = "") -> dict:
    """Run all (GCM, scenario) combinations at a given tau_response.

    Returns a dict with the per-scenario cumulative loss summary so the
    caller can aggregate a tau-sensitivity table without re-loading
    data.  ``output_suffix`` is appended to filenames so different tau
    runs do not overwrite each other.
    """
    print(f"=== Pumping-reduction scenarios (tau_response = {tau_yr:.0f} yr) ===")
    _alpha_hind, ref_rate = _load_hindcast_calib(HINDCAST_JSON)
    aq = aggregate_aquitard_to_halfdeg()
    s_eff = _effective_storage_coef(aq)

    # First pass to calibrate alpha against hindcast 2014 ref_rate.
    raw_by_combo: dict[tuple[str, str], np.ndarray] = {}
    for gcm in GCMS:
        for name, pct in SCENARIOS:
            print(f"  [run] tau={tau_yr:.0f} {gcm} {name} (pct={pct})")
            raw_by_combo[(gcm, name)] = _run_scenario(gcm, pct, aq, s_eff, tau_yr=tau_yr)

    first_year_raw = float(np.nanmean([
        raw_by_combo[(g, "BAU")][0] for g in GCMS
    ]))
    alpha = ref_rate / first_year_raw if first_year_raw > 0 else 1.0
    print(f"\nCalibration: first-year BAU raw = {first_year_raw:.3f}  "
          f"ref_rate = {ref_rate:.2f}  alpha = {alpha:.3f}")

    # Write per-year CSV
    rows = []
    for (gcm, scen), raw in raw_by_combo.items():
        for t, v in enumerate(raw):
            rows.append(dict(
                gcm=gcm, scenario=scen, year=2015 + t,
                raw_loss_km3_yr=float(v),
                calibrated_loss_km3_yr=float(v * alpha),
            ))
    csv_path = OUTPUT_DIR / f"avoidable_loss{output_suffix}.csv"
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(
            f, fieldnames=["gcm", "scenario", "year",
                           "raw_loss_km3_yr", "calibrated_loss_km3_yr"],
        )
        w.writeheader()
        w.writerows(rows)
    print(f"  wrote {csv_path}")

    # Summary: cumulative 2025-2100 per scenario (ensemble mean of calibrated)
    summary_rows = []
    scen_cum: dict[str, float] = {}
    for scen_name, _pct in SCENARIOS:
        stack = np.stack(
            [raw_by_combo[(g, scen_name)] for g in GCMS], axis=0,
        ) * alpha                                                 # (N_gcm, T)
        # years: 2015..2100 → index 2025-2015=10 onward for cumulative
        ens_mean = np.nanmean(stack, axis=0)                      # (T,)
        cum_2025_2100 = float(np.nansum(ens_mean[10:]))
        rate_2081_2100 = float(np.nanmean(ens_mean[-20:]))
        scen_cum[scen_name] = cum_2025_2100
        summary_rows.append(dict(
            scenario=scen_name,
            cumulative_km3_2025_2100=cum_2025_2100,
            mean_rate_2081_2100_km3_yr=rate_2081_2100,
        ))
        print(f"  [{scen_name}] cum 2025-2100 = {cum_2025_2100:,.1f} km^3   "
              f"rate 2081-2100 = {rate_2081_2100:.2f} km^3/yr")

    summary_rows_out = []
    bau_cum = scen_cum["BAU"]
    for row in summary_rows:
        avoided = bau_cum - row["cumulative_km3_2025_2100"]
        row["avoided_vs_BAU_km3"] = avoided
        row["avoided_pct_of_BAU"] = 100.0 * avoided / bau_cum if bau_cum > 0 else np.nan
        summary_rows_out.append(row)

    sum_path = OUTPUT_DIR / f"avoidable_summary{output_suffix}.csv"
    with open(sum_path, "w", newline="") as f:
        w = csv.DictWriter(
            f, fieldnames=["scenario", "cumulative_km3_2025_2100",
                           "mean_rate_2081_2100_km3_yr",
                           "avoided_vs_BAU_km3",
                           "avoided_pct_of_BAU"],
        )
        w.writeheader()
        w.writerows(summary_rows_out)
    print(f"  wrote {sum_path}")

    # JSON with assumptions and gates.
    gates = dict(
        halt_still_geq_50pct_of_BAU=bool(
            scen_cum["halt"] / bau_cum >= 0.5 if bau_cum > 0 else False
        ),
        scenarios_monotone=bool(
            scen_cum["BAU"] >= scen_cum["slow"] >= scen_cum["fast"] >= scen_cum["halt"]
        ),
    )
    meta = dict(
        baseline_ssp=BASELINE_SSP,
        reduction_start_year=2025,
        tau_response_yr=tau_yr,
        calibration_alpha=alpha,
        calibration_ref_rate_km3_yr=ref_rate,
        scenarios={name: pct for name, pct in SCENARIOS},
        gates=gates,
    )
    json_path = OUTPUT_DIR / f"avoidable_summary{output_suffix}.json"
    json_path.write_text(json.dumps(meta, indent=2))
    print(f"  wrote {json_path}")
    return dict(
        tau_yr=tau_yr,
        alpha=alpha,
        scenarios=summary_rows_out,
    )


def run_tau_sensitivity(tau_values: list[float] | None = None) -> None:
    """Sweep tau_response across a literature-anchored range.

    Reviewer-#7 response: the avoidable-fraction heuristic is sensitive
    to the assumed aquifer-response timescale.  We rerun the BAU /
    slow / fast / halt scenarios at tau in {5, 10, 20, 50, 100} yr and
    write a single aggregator CSV for downstream plot scripts.
    """
    if tau_values is None:
        tau_values = [5.0, 10.0, 20.0, 50.0, 100.0]
    summary_rows = []
    for tau in tau_values:
        suf = f"_tau{int(tau)}"
        result = main(tau_yr=tau, output_suffix=suf)
        for srow in result["scenarios"]:
            summary_rows.append(dict(
                tau_response_yr=tau,
                scenario=srow["scenario"],
                cumulative_km3_2025_2100=srow["cumulative_km3_2025_2100"],
                avoided_vs_BAU_km3=srow["avoided_vs_BAU_km3"],
                avoided_pct_of_BAU=srow["avoided_pct_of_BAU"],
            ))
    out_csv = OUTPUT_DIR / "avoidable_loss_tau_sensitivity.csv"
    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(
            f, fieldnames=["tau_response_yr", "scenario",
                           "cumulative_km3_2025_2100",
                           "avoided_vs_BAU_km3",
                           "avoided_pct_of_BAU"],
        )
        w.writeheader()
        w.writerows(summary_rows)
    print(f"  wrote {out_csv}")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--tau-sweep", action="store_true",
        help="Run sensitivity sweep over tau_response in {5,10,20,50,100} yr."
    )
    args = parser.parse_args()
    if args.tau_sweep:
        run_tau_sensitivity()
    else:
        main()
