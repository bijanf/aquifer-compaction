"""90 m aquitard-thickness sensitivity (Reviewer #2 ask).

Runs two consolidation hindcasts back-to-back:
    BASELINE : aquitard properties as-built (median b ~ 18.6 m, p99.99 < 45 m)
    DOUBLED  : b -> clip(b * 2, 0, 90)  with tau_b recomputed consistently

Compares peak-loss year and 2010-2014 rate to quantify the b-doubling
sensitivity of the headline numbers.  All other inputs (heads, h_pc, GCM
ensemble) are held identical between the two runs.

Output: model_output/physics/hindcast_b90/sensitivity.json
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from src.consolidation import KV_DEFAULT, SECONDS_PER_YEAR, TAU_B_FLOOR_YR  # noqa: E402
from scripts.physics_hindcast import (  # noqa: E402
    GCMS,
    HASAN_RATE_KM3_YR,
    _effective_storage_coef,
    _ensemble_hpc,
    _load_head_series,
    _run_gcm_hindcast,
    aggregate_aquitard_to_halfdeg,
)

OUT_DIR = REPO / "model_output" / "physics" / "hindcast_b90"
OUT_DIR.mkdir(parents=True, exist_ok=True)

GHM = "watergap"
B_CAP_M = 90.0


def _double_b(aq: dict) -> dict:
    """Return aquitard dict with b -> clip(2b, 0, B_CAP_M) and tau_b refreshed."""
    b_new = np.where(np.isfinite(aq["b"]), np.clip(aq["b"] * 2.0, 1.0, B_CAP_M), aq["b"])
    sskv = aq["Sskv"]
    Kv = KV_DEFAULT  # baseline kv; sensitivity is on b alone
    tau_new = (b_new * b_new * sskv) / (np.pi * np.pi * Kv) / SECONDS_PER_YEAR
    tau_new = np.maximum(tau_new, TAU_B_FLOOR_YR)
    new_aq = {
        **aq,
        "b": b_new.astype(np.float32),
        "tau_b": tau_new.astype(np.float32),
    }
    return new_aq


def _run(label: str, aq: dict) -> dict:
    print(f"\n[{label}] running 5-GCM WaterGAP hindcast ...", flush=True)
    s_eff = _effective_storage_coef(aq)
    head_per_gcm = [_load_head_series(g, s_eff, ghm=GHM) for g in GCMS]
    h_pc = _ensemble_hpc(head_per_gcm)
    annuals = []
    for g, h in zip(GCMS, head_per_gcm):
        t0 = time.time()
        out = _run_gcm_hindcast(h, h_pc, aq)
        annuals.append(out["annual_loss_km3"])
        print(f"  {g:18s}  done in {time.time() - t0:.1f}s", flush=True)
    arr = np.array(annuals)  # (5, T)
    # Hasan-anchor calibration on the *baseline* run; we re-anchor each run
    # to the same 17 km^3/yr present-day rate so the peak-shift comparison
    # is between identically-anchored trajectories rather than mixing two
    # alphas.
    raw_rate_2010_2014 = float(np.nanmean(arr[:, -5:]))
    alpha = HASAN_RATE_KM3_YR / raw_rate_2010_2014 if raw_rate_2010_2014 > 0 else 1.0
    cal = arr * alpha
    ens = cal.mean(axis=0)
    years = np.arange(1901, 1901 + ens.shape[0])
    peak_idx = int(np.argmax(ens))
    cum_1901_2014 = float(np.sum(ens))
    return dict(
        label=label,
        alpha=alpha,
        raw_rate_2010_2014=raw_rate_2010_2014,
        peak_year=int(years[peak_idx]),
        peak_rate_km3_yr=float(ens[peak_idx]),
        rate_2010_2014_km3_yr=float(np.nanmean(ens[-5:])),
        cumulative_1901_2014_km3=cum_1901_2014,
        b_median_m=float(np.nanmedian(aq["b"][np.isfinite(aq["b"])])),
        b_p95_m=float(np.nanpercentile(aq["b"][np.isfinite(aq["b"])], 95)),
        tau_median_yr=float(np.nanmedian(aq["tau_b"][np.isfinite(aq["tau_b"])])),
    )


def main() -> None:
    print("Loading aquitard properties ...", flush=True)
    aq_base = aggregate_aquitard_to_halfdeg()
    aq_b90 = _double_b(aq_base)

    base = _run("baseline", aq_base)
    b90 = _run("b90_doubled", aq_b90)

    summary = {
        "baseline": base,
        "b90_doubled": b90,
        "delta": {
            "peak_year_shift_yr": b90["peak_year"] - base["peak_year"],
            "rate_2010_2014_ratio": b90["rate_2010_2014_km3_yr"] / base["rate_2010_2014_km3_yr"],
            "cumulative_1901_2014_ratio": b90["cumulative_1901_2014_km3"] / base["cumulative_1901_2014_km3"],
            "b_median_ratio": b90["b_median_m"] / base["b_median_m"],
            "tau_median_ratio": b90["tau_median_yr"] / base["tau_median_yr"],
        },
        "notes": (
            "Both runs share identical heads (5-GCM WaterGAP2-2e), h_pc "
            "(ensemble median of historical minima), and Hasan-2023 "
            "alpha-anchor at 2010-2014.  The 'doubled' run mutates b -> "
            f"clip(2b, 0, {B_CAP_M}) m and recomputes tau_b consistently.  "
            "Peak-year shift quantifies the Reviewer #2-asked sensitivity "
            "of the 'Peak Storage Loss' year to the 45 m -> 90 m clip."
        ),
    }
    out_path = OUT_DIR / "sensitivity.json"
    out_path.write_text(json.dumps(summary, indent=2))
    print(f"\nWrote {out_path}\n")
    print(json.dumps(summary["delta"], indent=2))


if __name__ == "__main__":
    main()
