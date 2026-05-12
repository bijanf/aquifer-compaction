"""Latin-hypercube uncertainty analysis for the physics projection.

Propagates parameter uncertainty in the lumped 1D Terzaghi model
through 30 LHS samples drawn from joint priors on the skeletal-storage
coefficient, aquitard thickness, vertical conductivity (which sets the
Riley drainage timescale) and the initial preconsolidation head.

Parameter priors (from Hoffmann 2003 and Freeze & Cherry 1979):

    p0: log-uniform Sskv scale       ~ U[log(0.5), log(2)]    x Sskv_base
    p1: Sske / Sskv ratio            ~ U[0.02, 0.2]
    p2: b scale                      ~ U[0.7, 1.3]            x b_base
    p3: log-uniform Kv scale         ~ U[log(0.3), log(3)]    x Kv_default
                                      (changes tau_b but not Sskv)
    p4: h_pc0 offset (m)             ~ U[-5, +5]

Pipeline per LHS sample:
    1. Mutate aquitard properties (in memory, no raster re-read).
    2. Re-run the hindcast for the five Tier-1 GCMs.
    3. Fit alpha so mean hindcast 2010-2014 rate matches the
       \\citet{hasan2023global} 17 km^3/yr reference.
    4. Run SSP climate-only projection forward 2015-2100 starting from
       the sample's hindcast 2014 state.
    5. Record annual-loss time series per (sample, GCM, SSP) and the
       2081-2100 ensemble rate.

Outputs (under ``model_output/physics/uq/``):

    uq_ensemble.csv      one row per (sample, gcm, ssp, year)
    uq_summary.json      5/50/95-percentile envelopes on per-SSP rate
                         trajectories + point estimates for SSP ratio

Usage:
    python scripts/physics_uq_lhs.py --samples 30
    python scripts/physics_uq_lhs.py --samples 10 --seed 7
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import xarray as xr

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import _CACHE  # noqa: E402
from src.consolidation import (  # noqa: E402
    KV_DEFAULT,
    ConsolidationState,
    SECONDS_PER_YEAR,
    TAU_B_FLOOR_YR,
    step_compaction,
)
from scripts.physics_hindcast import (  # noqa: E402
    GCMS,
    _effective_storage_coef,
    _heads_root,
    aggregate_aquitard_to_halfdeg,
)

# UQ baseline runs against the WaterGAP2-2e heads (the GHM behind the
# headline alpha=9.0 calibration and the SSP5-8.5/SSP1-2.6 ratio reported
# in the manuscript).  Override with the --ghm CLI flag.
HEADS_ROOT = _heads_root("watergap")

SSPS = ["ssp126", "ssp370", "ssp585"]
HASAN_RATE_KM3_YR = 17.0
RHO_W = 1000.0
HIST_REF_WINDOW_YEARS = 5      # mean of last 5 years of hindcast
SSP_LATE_WINDOW_YEARS = 20     # mean of last 20 years of SSP

OUT_DIR = Path(__file__).resolve().parents[1] / "model_output" / "physics" / "uq"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# LHS sampling (dependency-free).  Each column is a Latin sample on [0,1].
# ---------------------------------------------------------------------------
def latin_hypercube(n: int, d: int, rng: np.random.Generator) -> np.ndarray:
    cut = np.linspace(0, 1, n + 1)
    u = rng.uniform(size=(n, d))
    samples = cut[:n, None] + u * (1.0 / n)
    for j in range(d):
        rng.shuffle(samples[:, j])
    return samples


def lhs_parameters(n: int, rng: np.random.Generator) -> np.ndarray:
    """Return (n, 5) array of parameter draws in native units."""
    u = latin_hypercube(n, 5, rng)
    log_sskv_lo, log_sskv_hi = np.log(0.5), np.log(2.0)
    log_kv_lo, log_kv_hi = np.log(0.3), np.log(3.0)
    params = np.empty((n, 5), dtype=np.float64)
    params[:, 0] = np.exp(log_sskv_lo + u[:, 0] * (log_sskv_hi - log_sskv_lo))
    params[:, 1] = 0.02 + u[:, 1] * (0.2 - 0.02)
    params[:, 2] = 0.7 + u[:, 2] * (1.3 - 0.7)
    params[:, 3] = np.exp(log_kv_lo + u[:, 3] * (log_kv_hi - log_kv_lo))
    params[:, 4] = -5.0 + u[:, 4] * 10.0
    return params


# ---------------------------------------------------------------------------
# Physics runners (in-memory, no disk I/O per call).
# ---------------------------------------------------------------------------
def _load_all_heads() -> dict:
    """Preload every (GCM, scenario) head series, keyed by (gcm, scenario)."""
    out: dict = {}
    for gcm in GCMS:
        # We need s_eff (the conversion coefficient) but it depends on the
        # mutated Sskv and b -- so we defer the conversion to runtime and
        # just cache the raw storage values here.
        for scenario in ["historical", *SSPS]:
            path = HEADS_ROOT / gcm / f"{scenario}_groundwstor_yearly.nc"
            ds = xr.open_dataset(path, decode_times=False)
            stor = ds["groundwstor"].values
            ds.close()
            stor = np.where(
                np.isfinite(stor) & (np.abs(stor) < 1.0e4), stor, np.nan
            ).astype(np.float32)
            out[(gcm, scenario)] = stor
    return out


def _mutate_aq(aq: dict, p: np.ndarray) -> tuple[dict, np.ndarray]:
    """Return a mutated aquitard-properties dict and the fresh S_eff."""
    sskv_scale, sske_ratio, b_scale, kv_scale, _ = p
    Kv = KV_DEFAULT * kv_scale
    sskv = aq["Sskv"] * sskv_scale
    sske = sskv * sske_ratio
    b = np.clip(aq["b"] * b_scale, 1.0, 500.0)
    # tau_b = b^2 * sskv / (pi^2 * Kv), seconds -> years
    tau = (b * b * sskv) / (np.pi * np.pi * Kv) / SECONDS_PER_YEAR
    tau = np.maximum(tau, TAU_B_FLOOR_YR)
    new_aq = {
        **aq,
        "Sskv": sskv.astype(np.float32),
        "Sske": sske.astype(np.float32),
        "b": b.astype(np.float32),
        "tau_b": tau.astype(np.float32),
    }
    s_eff = _effective_storage_coef(new_aq)
    return new_aq, s_eff


def _storage_to_head(stor: np.ndarray, s_eff: np.ndarray) -> np.ndarray:
    return ((stor / RHO_W) / s_eff[None, :, :]).astype(np.float32)


def _build_h_pc(head_hist_per_gcm: list[np.ndarray], hpc_offset_m: float) -> np.ndarray:
    mins = np.stack([np.nanmin(h, axis=0) for h in head_hist_per_gcm], axis=0)
    with np.errstate(invalid="ignore"):
        h_pc = np.nanmedian(mins, axis=0).astype(np.float32)
    return (h_pc + hpc_offset_m).astype(np.float32)


def _run_consolidation(head_series: np.ndarray, h_pc: np.ndarray,
                      aq: dict, initial_state: ConsolidationState | None = None
                      ) -> tuple[np.ndarray, ConsolidationState]:
    """Drive the model; return (annual_loss_km3, final_state)."""
    T, H, W = head_series.shape
    valid = np.isfinite(aq["b"]) & (aq["area_eligible_m2"] > 0)
    b = np.where(valid, aq["b"], 0.0).astype(np.float64)
    sskv = np.where(valid, aq["Sskv"], 0.0).astype(np.float64)
    sske = np.where(valid, aq["Sske"], 0.0).astype(np.float64)
    tau = np.where(valid, aq["tau_b"], 1e6).astype(np.float64)
    area = np.where(valid, aq["area_eligible_m2"], 0.0).astype(np.float64)

    if initial_state is None:
        h0 = np.where(np.isfinite(head_series[0]), head_series[0], 0.0).astype(np.float32)
        h_pc0 = np.where(np.isfinite(h_pc), h_pc, h0).astype(np.float32)
        h_eff0 = np.minimum(h0, h_pc0)
        state = ConsolidationState(
            h_eff=h_eff0.copy(), h_pc=h_pc0.copy(),
            delta_inel=np.zeros_like(h0), delta_elas=np.zeros_like(h0),
        )
        t_start = 1
        annual_loss_km3 = np.zeros(T, dtype=np.float64)
    else:
        state = ConsolidationState(
            h_eff=initial_state.h_eff.copy(), h_pc=initial_state.h_pc.copy(),
            delta_inel=initial_state.delta_inel.copy(),
            delta_elas=initial_state.delta_elas.copy(),
        )
        t_start = 0
        annual_loss_km3 = np.zeros(T, dtype=np.float64)

    for t in range(t_start, T):
        h_t = np.where(np.isfinite(head_series[t]), head_series[t], state.h_eff)
        res = step_compaction(state, h_t, 1.0, b, sskv, sske, tau)
        state = res.state
        annual_loss_km3[t] = np.nansum(res.d_delta_inel * area) / 1e9
    return annual_loss_km3, state


# ---------------------------------------------------------------------------
# Per-sample pipeline
# ---------------------------------------------------------------------------
def run_sample(
    sample_idx: int,
    params: np.ndarray,
    aq_base: dict,
    stor_cache: dict,
) -> list[dict]:
    """Returns a list of per-year rows across GCMs x SSPs for this sample."""
    sskv_scale, sske_ratio, b_scale, kv_scale, hpc_offset = params
    aq, s_eff = _mutate_aq(aq_base, params)

    # Build h_pc for this sample
    head_hist = []
    for gcm in GCMS:
        head_hist.append(_storage_to_head(stor_cache[(gcm, "historical")], s_eff))
    h_pc = _build_h_pc(head_hist, hpc_offset)

    # Hindcast per GCM, cache final states for SSP hand-off
    hindcast_rates: list[np.ndarray] = []
    final_states: dict[str, ConsolidationState] = {}
    for gcm, head in zip(GCMS, head_hist):
        rates, state = _run_consolidation(head, h_pc, aq)
        hindcast_rates.append(rates)
        final_states[gcm] = state

    # Dual-alpha fit: hindcast 2010-2014 ensemble mean -> Hasan 17 km3/yr
    hind_arr = np.stack(hindcast_rates, axis=0)  # (N_gcm, T_hist)
    mean_last5 = float(np.nanmean(hind_arr[:, -HIST_REF_WINDOW_YEARS:]))
    alpha_hind = HASAN_RATE_KM3_YR / mean_last5 if mean_last5 > 0 else 1.0

    # SSP branch: normalise to same Hasan reference
    # use SSP first-year mean across GCMs & SSPs as the SSP-side anchor
    ssp_first_year: list[float] = []
    ssp_rates: dict[tuple[str, str], np.ndarray] = {}
    for gcm in GCMS:
        for ssp in SSPS:
            head_ssp = _storage_to_head(stor_cache[(gcm, ssp)], s_eff)
            rates, _ = _run_consolidation(head_ssp, h_pc, aq,
                                          initial_state=final_states[gcm])
            ssp_rates[(gcm, ssp)] = rates
            ssp_first_year.append(rates[0])
    ssp_mean_2015_raw = float(np.nanmean(ssp_first_year))
    alpha_ssp = HASAN_RATE_KM3_YR / ssp_mean_2015_raw if ssp_mean_2015_raw > 0 else 1.0

    rows: list[dict] = []
    for (gcm, ssp), rates in ssp_rates.items():
        for t, v in enumerate(rates):
            rows.append(dict(
                sample=sample_idx,
                gcm=gcm, ssp=ssp, year=2015 + t,
                calibrated_km3_yr=float(v * alpha_ssp),
                sskv_scale=float(sskv_scale),
                sske_ratio=float(sske_ratio),
                b_scale=float(b_scale),
                kv_scale=float(kv_scale),
                hpc_offset=float(hpc_offset),
                alpha_hind=float(alpha_hind),
                alpha_ssp=float(alpha_ssp),
            ))
    return rows


def run_lhs(n_samples: int, seed: int) -> None:
    rng = np.random.default_rng(seed)
    params = lhs_parameters(n_samples, rng)
    print(f"Generated {n_samples} LHS samples across 5 parameters.")
    print("  param median:", [f"{np.median(col):.3g}" for col in params.T])

    print("Loading aquitard properties + head time series ...")
    aq_base = aggregate_aquitard_to_halfdeg()
    stor_cache = _load_all_heads()
    print(f"  heads cache: {len(stor_cache)} (gcm, scenario) entries.")

    csv_path = OUT_DIR / "uq_ensemble.csv"
    fields = [
        "sample", "gcm", "ssp", "year", "calibrated_km3_yr",
        "sskv_scale", "sske_ratio", "b_scale", "kv_scale", "hpc_offset",
        "alpha_hind", "alpha_ssp",
    ]
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()

        t0 = time.time()
        for i in range(n_samples):
            p = params[i]
            tic = time.time()
            rows = run_sample(i, p, aq_base, stor_cache)
            w.writerows(rows)
            f.flush()
            dt = time.time() - tic
            print(f"  [sample {i + 1:2d}/{n_samples}]  "
                  f"sskv_s={p[0]:.2f} b_s={p[2]:.2f} kv_s={p[3]:.2f}  "
                  f"{dt:.1f} s (ETA {(n_samples - i - 1) * dt / 60:.1f} min)")
        elapsed = time.time() - t0
    print(f"Wrote {csv_path} in {elapsed / 60:.1f} min")

    summarise(csv_path)


def summarise(csv_path: Path) -> None:
    import collections
    rows = list(csv.DictReader(open(csv_path)))
    # (ssp, year) -> list of per-sample ensemble-mean rates across 5 GCMs
    per_ssp_year: dict[tuple[str, int], list[float]] = collections.defaultdict(list)
    # Sample ensemble-mean rate per SSP year
    # Step 1: per (sample, ssp, year), mean across GCMs
    per_sample_ssp_year: dict[tuple[int, str, int], list[float]] = collections.defaultdict(list)
    for r in rows:
        per_sample_ssp_year[(int(r["sample"]), r["ssp"], int(r["year"]))].append(
            float(r["calibrated_km3_yr"])
        )
    per_sample_ssp_year_mean = {
        k: float(np.mean(v)) for k, v in per_sample_ssp_year.items()
    }
    # Step 2: per (ssp, year), gather across samples
    for (sample, ssp, year), v in per_sample_ssp_year_mean.items():
        per_ssp_year[(ssp, year)].append(v)

    summary: dict = {"per_ssp": {}}
    for ssp in SSPS:
        years = sorted({y for (s, y) in per_ssp_year if s == ssp})
        mean_series, p05, p95, med = [], [], [], []
        for y in years:
            vals = np.array(per_ssp_year[(ssp, y)])
            mean_series.append(float(np.mean(vals)))
            p05.append(float(np.percentile(vals, 5)))
            p95.append(float(np.percentile(vals, 95)))
            med.append(float(np.percentile(vals, 50)))
        summary["per_ssp"][ssp] = dict(
            years=years,
            mean_km3_yr=mean_series,
            p05_km3_yr=p05,
            p95_km3_yr=p95,
            median_km3_yr=med,
            mean_rate_2081_2100_km3_yr=float(np.mean(mean_series[-SSP_LATE_WINDOW_YEARS:])),
            p05_rate_2081_2100_km3_yr=float(np.mean(p05[-SSP_LATE_WINDOW_YEARS:])),
            p95_rate_2081_2100_km3_yr=float(np.mean(p95[-SSP_LATE_WINDOW_YEARS:])),
        )

    # SSP585 / SSP126 ratio distribution across samples (at 2081-2100)
    ratios = []
    for sample in set(int(r["sample"]) for r in rows):
        r585 = np.mean([per_sample_ssp_year_mean[(sample, "ssp585", y)]
                        for y in range(2081, 2101)
                        if (sample, "ssp585", y) in per_sample_ssp_year_mean])
        r126 = np.mean([per_sample_ssp_year_mean[(sample, "ssp126", y)]
                        for y in range(2081, 2101)
                        if (sample, "ssp126", y) in per_sample_ssp_year_mean])
        if r126 > 0:
            ratios.append(r585 / r126)
    summary["ssp585_over_ssp126_ratio_2081_2100"] = dict(
        mean=float(np.mean(ratios)),
        median=float(np.median(ratios)),
        p05=float(np.percentile(ratios, 5)),
        p95=float(np.percentile(ratios, 95)),
        n_samples=len(ratios),
    )

    summary["n_samples"] = len(set(int(r["sample"]) for r in rows))

    out_path = OUT_DIR / "uq_summary.json"
    out_path.write_text(json.dumps(summary, indent=2))
    print(f"Wrote {out_path}")

    print("\nSSP5-8.5 / SSP1-2.6 rate ratio at 2081-2100 (propagated uncertainty):")
    r = summary["ssp585_over_ssp126_ratio_2081_2100"]
    print(f"  median={r['median']:.3f}  mean={r['mean']:.3f}  "
          f"5-95%=[{r['p05']:.3f}, {r['p95']:.3f}]  n={r['n_samples']}")


def main() -> None:
    global HEADS_ROOT
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--samples", type=int, default=30)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--ghm", default="watergap",
                    choices=["watergap", "cwatm", "h08"],
                    help="GHM heads to drive the LHS (default: watergap).")
    args = ap.parse_args()
    HEADS_ROOT = _heads_root(args.ghm)
    run_lhs(n_samples=args.samples, seed=args.seed)


if __name__ == "__main__":
    main()
