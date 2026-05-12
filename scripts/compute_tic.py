"""Time to Irreversible Compaction (TIC).

Per-cell year at which the lumped 1D Terzaghi model first accumulates
permanent (inelastic) compaction above a floor threshold, aggregated
across the 5 Tier-1 GCMs and 3 Tier-1 SSPs.

Inputs (no re-running of the hindcast is required):
    model_output/physics/hindcast/state_2014/<GCM>.nc
        Per-GCM 1901-2014 state saved by physics_hindcast.py.
        Cells with delta_inel_2014 > INEL_FLOOR_M are flagged "historical"
        (breached some time during 1901-2014; exact year not reconstructed
        because the hindcast writes only the final state to disk).
    <CACHE>/isimip3b/heads/<GCM>/<ssp>_groundwstor_yearly.nc
        WaterGAP2-2e ISIMIP3b 2015-2100 head forcing.

Output:
    model_output/physics/tic/tic_multi_ssp.nc
        dims (ssp, lat, lon) with 4 SSP entries:
            ssp126, ssp370, ssp585, median_envelope
        variables:
            first_breach_year : int16  1901..2100 or -1 (never)
            category          : int8   0 = historical (<= 2014)
                                       1 = 21st century (2015..2100)
                                       2 = never by 2100

The "never" category is mostly the Sahara / Antarctic / boreal regions
where WaterGAP head trajectories do not cross the preconsolidation floor
or where the aquitard column is ineligible (non-drainable lithology).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import xarray as xr

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.consolidation import ConsolidationState, step_compaction  # noqa: E402
from scripts.physics_hindcast import (  # noqa: E402
    GCMS,
    aggregate_aquitard_to_halfdeg,
    _effective_storage_coef,
    _halfdeg_grid,
    _load_head_series,  # noqa: F401  (not used; future head loader below)
)
from scripts.physics_ssp_projection import (  # noqa: E402
    SSPS,
    _load_ssp_head_series,
    _load_state,
)

OUTPUT_DIR = Path(__file__).resolve().parents[1] / "model_output" / "physics" / "tic"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

INEL_FLOOR_M = 1.0e-4        # 0.1 mm — above float noise, well below any real compaction
NEVER = np.int16(-1)
CAT_HISTORICAL = np.int8(0)
CAT_21C = np.int8(1)
CAT_NEVER = np.int8(2)


def _detect_21c_breach(
    state: ConsolidationState,
    head_series: np.ndarray,       # (T, 360, 720)
    aq: dict,
    year0: int = 2015,
) -> np.ndarray:
    """Run projection timestep-by-timestep; return first-breach-year (int16).

    Cells that never accumulate inelastic compaction > INEL_FLOOR_M
    receive NEVER (-1).  Cells already breached at t=0 are marked NEVER
    here — historical breaches are stamped on the aggregate layer by the
    caller using the 2014 delta_inel field.
    """
    T = head_series.shape[0]
    H, W = 360, 720

    valid_mask = np.isfinite(aq["b"]) & (aq["area_eligible_m2"] > 0)
    b = np.where(valid_mask, aq["b"], 0.0).astype(np.float64)
    sskv = np.where(valid_mask, aq["Sskv"], 0.0).astype(np.float64)
    sske = np.where(valid_mask, aq["Sske"], 0.0).astype(np.float64)
    tau = np.where(valid_mask, aq["tau_b"], 1.0e6).astype(np.float64)

    # Cumulative inelastic at entry; cells above floor at entry are already
    # historical-breached and will be overridden by the caller.
    accum_at_start = state.delta_inel.copy()

    first_breach = np.full((H, W), NEVER, dtype=np.int16)
    already = np.zeros((H, W), dtype=bool)  # tracks cells detected in 21C

    for t in range(T):
        h_t = np.where(np.isfinite(head_series[t]), head_series[t], state.h_eff)
        res = step_compaction(state, h_t, 1.0, b, sskv, sske, tau)
        state = res.state

        # Inelastic accumulation beyond hindcast baseline -> 21st-century breach.
        post_start_incr = state.delta_inel - accum_at_start
        just_breached = (~already) & (post_start_incr > INEL_FLOOR_M) & valid_mask
        first_breach[just_breached] = np.int16(year0 + t)
        already |= just_breached

    return first_breach


def main() -> None:
    print("=== TIC (Time to Irreversible Compaction) ===")
    aq = aggregate_aquitard_to_halfdeg()
    s_eff = _effective_storage_coef(aq)
    valid_mask = np.isfinite(aq["b"]) & (aq["area_eligible_m2"] > 0)

    # Per-GCM historical-breach mask from 2014 state file.
    hist_mask_by_gcm: dict[str, np.ndarray] = {}
    for gcm in GCMS:
        state_14 = _load_state(gcm)
        hist_mask_by_gcm[gcm] = state_14.delta_inel > INEL_FLOOR_M
        print(f"  {gcm}: historical-breached cells = "
              f"{hist_mask_by_gcm[gcm].sum():,} / {valid_mask.sum():,}")

    # Per (GCM, SSP) first-breach-year for cells not historical-breached.
    first_breach_by_combo: dict[tuple[str, str], np.ndarray] = {}
    for gcm in GCMS:
        state_14 = _load_state(gcm)
        for ssp in SSPS:
            print(f"  [project] {gcm}  {ssp} ...")
            head = _load_ssp_head_series(gcm, ssp, s_eff)
            state_init = ConsolidationState(
                h_eff=state_14.h_eff.copy(),
                h_pc=state_14.h_pc.copy(),
                delta_inel=state_14.delta_inel.copy(),
                delta_elas=state_14.delta_elas.copy(),
            )
            fb = _detect_21c_breach(state_init, head, aq, year0=2015)
            first_breach_by_combo[(gcm, ssp)] = fb
            n_new = int((fb != NEVER).sum())
            print(f"    21st-century new-breach cells: {n_new:,}")

    # Aggregate per SSP: GCM-median of 21st-century breach year; historical
    # mask = UNION of GCMs (a cell flagged if any Tier-1 GCM's hindcast
    # trajectory produces a breach by 2014).  GCM-disagreement is large:
    # per-cell majority (>=3/5) gives zero overlap because each GCM's
    # climate drives a distinct subset of cells below h_pc.  Union is the
    # physically plausible framing: once breached, always breached.
    per_ssp: dict[str, dict[str, np.ndarray]] = {}
    hist_stack = np.stack([hist_mask_by_gcm[g].astype(np.int8) for g in GCMS], axis=0)
    hist_union = hist_stack.sum(axis=0) >= 1

    for ssp in SSPS:
        fb_stack = np.stack(
            [first_breach_by_combo[(g, ssp)].astype(np.int16) for g in GCMS],
            axis=0,
        )  # (5, 360, 720)
        # GCM-median over the "breached in 21C" entries; cells where < 3 GCMs
        # breach by 2100 are treated as "never".
        breached_count = (fb_stack != NEVER).sum(axis=0)
        # Mask NEVERs before median
        masked = np.where(fb_stack == NEVER, np.int16(9999), fb_stack)
        median_yr = np.median(masked, axis=0).astype(np.int16)
        fb_agg = np.where(
            breached_count >= 3, median_yr, NEVER
        ).astype(np.int16)

        # Historical overrides 21st-century (union-of-GCMs definition).
        fb_agg = np.where(hist_union, np.int16(2014), fb_agg)

        category = np.full_like(fb_agg, CAT_NEVER, dtype=np.int8)
        category[fb_agg == 2014] = CAT_HISTORICAL
        category[(fb_agg >= 2015) & (fb_agg <= 2100)] = CAT_21C

        per_ssp[ssp] = dict(first_breach_year=fb_agg, category=category)
        n_hist = int((category == CAT_HISTORICAL).sum())
        n_21c = int((category == CAT_21C).sum())
        n_never = int(((category == CAT_NEVER) & valid_mask).sum())
        print(f"  [{ssp}] historical={n_hist:,}  21C={n_21c:,}  never(valid)={n_never:,}")

    # Median envelope across SSPs: take per-cell median of the three SSPs'
    # first-breach-year (only for cells breached in at least 2 SSPs).
    fb_all = np.stack([per_ssp[s]["first_breach_year"] for s in SSPS], axis=0)
    masked_all = np.where(fb_all == NEVER, np.int16(9999), fb_all)
    median_env = np.median(masked_all, axis=0).astype(np.int16)
    valid_env = (fb_all != NEVER).sum(axis=0) >= 2
    fb_env = np.where(valid_env, median_env, NEVER).astype(np.int16)
    cat_env = np.full_like(fb_env, CAT_NEVER, dtype=np.int8)
    cat_env[fb_env == 2014] = CAT_HISTORICAL
    cat_env[(fb_env >= 2015) & (fb_env <= 2100)] = CAT_21C

    # Assemble xarray Dataset
    lat = np.linspace(89.75, -89.75, 360)
    lon = np.linspace(-179.75, 179.75, 720)
    ssp_labels = ["ssp126", "ssp370", "ssp585", "median_envelope"]
    fb_stack_out = np.stack(
        [per_ssp["ssp126"]["first_breach_year"],
         per_ssp["ssp370"]["first_breach_year"],
         per_ssp["ssp585"]["first_breach_year"],
         fb_env],
        axis=0,
    )
    cat_stack_out = np.stack(
        [per_ssp["ssp126"]["category"],
         per_ssp["ssp370"]["category"],
         per_ssp["ssp585"]["category"],
         cat_env],
        axis=0,
    )

    ds = xr.Dataset(
        data_vars=dict(
            first_breach_year=(("ssp", "lat", "lon"), fb_stack_out),
            category=(("ssp", "lat", "lon"), cat_stack_out),
        ),
        coords=dict(
            ssp=ssp_labels,
            lat=lat,
            lon=lon,
        ),
        attrs=dict(
            description="Year of first inelastic compaction breach per cell.",
            inel_floor_m=INEL_FLOOR_M,
            never_sentinel=int(NEVER),
            category_codes="0=historical(<=2014) 1=21st-century 2=never",
            historical_definition="delta_inel_2014 > INEL_FLOOR_M for >=1/5 GCMs (union)",
            source="physics_hindcast.py state_2014/ + physics_ssp_projection.py head forcing",
        ),
    )

    out_path = OUTPUT_DIR / "tic_multi_ssp.nc"
    ds.to_netcdf(out_path)
    print(f"\nWrote {out_path}")
    print(f"  dims: ssp={len(ssp_labels)}, lat=360, lon=720")


if __name__ == "__main__":
    main()
