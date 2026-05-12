"""Unit tests for src/consolidation.py.

Analytic benchmarks:
    1.  Instantaneous equilibration (tau_b -> 0) reduces to the classic
        Terzaghi step-drawdown:  dV_inel = S_skv * b * |dh| * A.
    2.  First-order drainage delay:  h_eff(t) = h + (h0 - h) * exp(-t/tau).
    3.  Elastic rebound above h_pc: returning head to its initial value
        restores delta_elas ~ 0 and leaves delta_inel untouched.
    4.  Inelastic monotonicity:  delta_inel is non-decreasing under any
        head trajectory.
    5.  Preconsolidation monotonicity: h_pc is non-increasing.
    6.  Vectorisation equivalence: multi-cell run == per-cell runs.
    7.  Storage-loss volume aggregation units (m^3 -> km^3).
    8.  Lithology lookup endpoints and confining multiplier.
"""
from __future__ import annotations

import numpy as np
import pytest

from src.consolidation import (
    CONFINING_FACTOR,
    KV_DEFAULT,
    SECONDS_PER_YEAR,
    SSKE_CLAY,
    SSKE_SAND,
    SSKV_CLAY,
    SSKV_SAND,
    ConsolidationState,
    drainage_timescale,
    simulate,
    skeletal_storage_from_litho,
    step_compaction,
    storage_loss_volume,
)


# ---------------------------------------------------------------------------
# Lithology lookup
# ---------------------------------------------------------------------------
def test_skeletal_storage_endpoints_sand():
    clay = np.array([0.0])
    conf = np.array([0.0])
    sskv, sske = skeletal_storage_from_litho(clay, conf)
    assert sskv[0] == pytest.approx(SSKV_SAND, rel=1e-5)
    assert sske[0] == pytest.approx(SSKE_SAND, rel=1e-5)


def test_skeletal_storage_endpoints_clay():
    clay = np.array([1.0])
    conf = np.array([0.0])
    sskv, sske = skeletal_storage_from_litho(clay, conf)
    assert sskv[0] == pytest.approx(SSKV_CLAY, rel=1e-5)
    assert sske[0] == pytest.approx(SSKE_CLAY, rel=1e-5)


def test_skeletal_storage_log_interpolation():
    """Log-interpolation at clay=0.5 gives geometric mean of end-members."""
    clay = np.array([0.5])
    conf = np.array([0.0])
    sskv, _ = skeletal_storage_from_litho(clay, conf)
    assert sskv[0] == pytest.approx(np.sqrt(SSKV_SAND * SSKV_CLAY), rel=1e-5)


def test_skeletal_storage_confining_multiplier():
    clay = np.array([0.5, 0.5])
    conf = np.array([0.0, 1.0])
    sskv, sske = skeletal_storage_from_litho(clay, conf)
    assert sskv[1] / sskv[0] == pytest.approx(CONFINING_FACTOR, rel=1e-5)
    # Elastic is NOT multiplied by confining factor.
    assert sske[1] == pytest.approx(sske[0], rel=1e-5)


def test_skeletal_storage_preserves_nan():
    clay = np.array([0.3, np.nan])
    conf = np.array([1.0, 0.0])
    sskv, sske = skeletal_storage_from_litho(clay, conf)
    assert np.isnan(sskv[1]) and np.isnan(sske[1])
    assert np.isfinite(sskv[0]) and np.isfinite(sske[0])


# ---------------------------------------------------------------------------
# Drainage timescale
# ---------------------------------------------------------------------------
def test_drainage_timescale_formula():
    b = np.array([100.0])
    sskv = np.array([3.0e-3])
    tau = drainage_timescale(b, sskv, Kv=1.0e-9)
    # tau_seconds = b^2 * Sskv / (pi^2 * Kv) = 1e4 * 3e-3 / (pi^2 * 1e-9)
    expected_sec = (100.0 ** 2) * 3.0e-3 / (np.pi ** 2 * 1.0e-9)
    expected_yr = expected_sec / SECONDS_PER_YEAR
    assert tau[0] == pytest.approx(expected_yr, rel=1e-4)
    # Order-of-magnitude: ~96 years
    assert 10 < tau[0] < 1000


def test_drainage_timescale_floored():
    """Thin layer -> tiny tau; should be floored to 1/365.25 yr."""
    b = np.array([0.01])     # 1 cm
    sskv = np.array([1e-6])
    tau = drainage_timescale(b, sskv)
    assert tau[0] >= 1.0 / 365.25 - 1e-6


# ---------------------------------------------------------------------------
# Analytic step-drawdown (instantaneous equilibration)
# ---------------------------------------------------------------------------
def test_step_drawdown_instant_equilibration():
    """With tau_b ~ 0 (instantaneous), a head drop of 10 m below initial
    h_pc should produce exactly Sskv * b * 10 m of inelastic compaction."""
    b = np.array([50.0])
    sskv = np.array([1.0e-3])
    sske = np.array([1.0e-5])
    tau = np.array([1.0 / 365.25])     # floor: ~1 day in yr units
    h0 = np.array([100.0])
    # Two-step series: hold at 100, then drop to 90
    h_series = np.array([[100.0], [90.0]])
    out = simulate(h_series, b, sskv, sske, tau, dt_yr=1.0)
    # After the drop, cumulative inelastic = Sskv * b * 10 = 1e-3 * 50 * 10 = 0.5 m
    assert out["delta_inel"][-1, 0] == pytest.approx(0.5, rel=1e-3)
    # Elastic contribution is zero (head was at h_pc initially).
    assert out["delta_elas"][-1, 0] == pytest.approx(0.0, abs=1e-6)
    # h_pc should have tracked down to 90.
    assert out["h_pc"][-1, 0] == pytest.approx(90.0, abs=1e-3)


# ---------------------------------------------------------------------------
# First-order drainage delay
# ---------------------------------------------------------------------------
def test_drainage_delay_exponential_relaxation():
    """After a step change, h_eff relaxes as exp(-t/tau) toward the new
    forcing.  Check that the time constant matches tau_b."""
    tau_yr = 10.0
    b = np.array([50.0])
    sskv = np.array([1.0e-4])
    sske = np.array([1.0e-5])
    tau = np.array([tau_yr])
    # Step from 100 to 50 at t=1; then hold.
    T = 60
    h_series = np.full((T, 1), 100.0)
    h_series[1:, 0] = 50.0
    out = simulate(h_series, b, sskv, sske, tau, dt_yr=1.0)
    # h_eff[t] after t forward steps under forcing=50 and h_eff[0]=100:
    #   h_eff[t] = 50 + 50 * exp(-t / tau_yr)
    # (The step at index t uses h[t]=50 and advances state from t-1 to t.)
    for t_check in (1, 5, 10, 20, 40):
        expected = 50.0 + 50.0 * np.exp(-t_check / tau_yr)
        assert out["h_eff"][t_check, 0] == pytest.approx(expected, rel=1e-4), (
            f"t={t_check}: got {out['h_eff'][t_check, 0]}, expected {expected}"
        )


# ---------------------------------------------------------------------------
# Elastic rebound above h_pc
# ---------------------------------------------------------------------------
def test_elastic_rebound_above_hpc():
    """Rise head above initial, then return.  h_pc unchanged, delta_inel=0,
    delta_elas returns to 0."""
    b = np.array([50.0])
    sskv = np.array([1.0e-3])
    sske = np.array([1.0e-4])
    tau = np.array([1.0 / 365.25])
    h_series = np.array([[100.0], [110.0], [100.0]])
    out = simulate(h_series, b, sskv, sske, tau, dt_yr=1.0)
    # No inelastic: head never fell below initial h_pc = 100.
    assert np.max(out["delta_inel"]) == pytest.approx(0.0, abs=1e-10)
    # Elastic returns to 0.
    assert out["delta_elas"][-1, 0] == pytest.approx(0.0, abs=1e-6)
    # h_pc unchanged at 100 (never fell below).
    assert out["h_pc"][-1, 0] == pytest.approx(100.0, abs=1e-6)


def test_inelastic_is_permanent_on_rebound():
    """Head drop below h_pc then back up: inelastic compaction persists."""
    b = np.array([50.0])
    sskv = np.array([1.0e-3])
    sske = np.array([1.0e-5])
    tau = np.array([1.0 / 365.25])
    h_series = np.array([[100.0], [80.0], [100.0]])
    out = simulate(h_series, b, sskv, sske, tau, dt_yr=1.0)
    after_drop = out["delta_inel"][1, 0]
    after_rebound = out["delta_inel"][-1, 0]
    # Inelastic at t=1 should be Sskv * b * 20 = 1e-3 * 50 * 20 = 1.0 m
    assert after_drop == pytest.approx(1.0, rel=1e-3)
    # Monotone: after rebound, at least as large (no recovery of inelastic).
    assert after_rebound >= after_drop - 1e-10
    # Actually exactly equal (no further inelastic accumulation on rebound).
    assert after_rebound == pytest.approx(after_drop, rel=1e-10)


# ---------------------------------------------------------------------------
# Global invariants under random head trajectories
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("seed", [0, 1, 2, 3, 4])
def test_invariants_under_random_forcing(seed):
    """Under any head trajectory: delta_inel monotone non-decreasing,
    h_pc monotone non-increasing."""
    rng = np.random.default_rng(seed)
    T = 200
    h = 100.0 + rng.standard_normal((T, 5)).cumsum(axis=0) * 0.5
    b = np.full(5, 40.0)
    sskv = np.full(5, 1.0e-3)
    sske = np.full(5, 1.0e-5)
    tau = np.full(5, 5.0)
    out = simulate(h, b, sskv, sske, tau, dt_yr=1.0)
    # delta_inel is monotone non-decreasing along time axis
    diffs_inel = np.diff(out["delta_inel"], axis=0)
    assert np.all(diffs_inel >= -1e-10), f"inelastic not monotone: min diff {diffs_inel.min()}"
    # h_pc is monotone non-increasing
    diffs_hpc = np.diff(out["h_pc"], axis=0)
    assert np.all(diffs_hpc <= 1e-10), f"h_pc not monotone: max diff {diffs_hpc.max()}"


# ---------------------------------------------------------------------------
# Vectorisation: multi-cell == per-cell
# ---------------------------------------------------------------------------
def test_vectorisation_equivalence():
    rng = np.random.default_rng(42)
    T = 50
    N = 7
    h = 100.0 + rng.standard_normal((T, N)) * 3.0
    b = rng.uniform(10.0, 80.0, N)
    sskv = rng.uniform(5e-5, 5e-3, N)
    sske = sskv * 0.05
    tau = drainage_timescale(b, sskv)

    multi = simulate(h, b, sskv, sske, tau, dt_yr=1.0)
    for i in range(N):
        single = simulate(
            h[:, i : i + 1],
            np.array([b[i]]),
            np.array([sskv[i]]),
            np.array([sske[i]]),
            np.array([tau[i]]),
            dt_yr=1.0,
        )
        np.testing.assert_allclose(
            multi["delta_inel"][:, i], single["delta_inel"][:, 0], rtol=1e-8, atol=1e-12
        )
        np.testing.assert_allclose(
            multi["h_eff"][:, i], single["h_eff"][:, 0], rtol=1e-8, atol=1e-10
        )


# ---------------------------------------------------------------------------
# Storage-loss volume aggregation
# ---------------------------------------------------------------------------
def test_storage_loss_volume_units():
    """1 m of compaction over 1 km^2 = 1e6 m^3 = 1e-3 km^3."""
    d = np.array([[1.0]])
    A = np.array([1.0e6])  # 1 km^2 in m^2
    vol = storage_loss_volume(d, A)
    assert vol[0] == pytest.approx(1.0e-3, rel=1e-6)


def test_storage_loss_volume_time_series():
    T = 10
    N = 4
    d = np.ones((T, N)) * 0.01   # 1 cm per step per cell
    A = np.full(N, 1.0e8)         # 100 km^2 per cell
    vol = storage_loss_volume(d, A)
    # per step: 0.01 m * 1e8 m^2 * 4 cells = 4e6 m^3 = 4e-3 km^3
    assert vol.shape == (T,)
    assert vol[0] == pytest.approx(4.0e-3, rel=1e-6)


def test_storage_loss_volume_nan_handled():
    d = np.array([[1.0, np.nan, 0.5]])
    A = np.array([1.0e6, 1.0e6, 1.0e6])
    vol = storage_loss_volume(d, A)
    # Sum of finite contributions: (1 + 0.5) * 1e6 = 1.5e6 m^3 = 1.5e-3 km^3
    assert vol[0] == pytest.approx(1.5e-3, rel=1e-6)


# ---------------------------------------------------------------------------
# Dimensional sanity (Konikow 2011 order-of-magnitude smoke test)
# ---------------------------------------------------------------------------
def test_konikow_smoke_test():
    """One subsidence-prone cell, typical clay aquitard, ~1 m head drop per
    year for 50 years.  Cumulative inelastic compaction must be physically
    plausible (order 1-5 m for clay aquitards, not 100 m or 1 mm).  This
    is a gross sanity check, not a validation."""
    b = np.array([80.0])
    sskv = np.array([1.5e-3])        # mid-range Hoffmann clay
    sske = np.array([1.0e-4])
    tau = drainage_timescale(b, sskv)
    h0 = 100.0
    T = 51
    h = np.linspace(h0, h0 - 50.0, T).reshape(-1, 1)
    out = simulate(h, b, sskv, sske, tau, dt_yr=1.0)
    cumulative = out["delta_inel"][-1, 0]
    # Expect roughly Sskv * b * 50 m = 1.5e-3 * 80 * 50 = 6.0 m (modulated by tau).
    # With tau ~ 38 yr, lumped filter lags the forcing, so cumulative is lower.
    assert 0.5 < cumulative < 10.0, f"cumulative={cumulative} m outside plausible 0.5-10 m range"


# ---------------------------------------------------------------------------
# Single-step function matches simulate
# ---------------------------------------------------------------------------
def test_step_matches_simulate():
    """Calling step_compaction manually in a loop must match simulate()."""
    rng = np.random.default_rng(7)
    T = 30
    N = 3
    h = 80.0 + rng.standard_normal((T, N)) * 2.0
    b = np.full(N, 50.0)
    sskv = np.full(N, 1.0e-3)
    sske = np.full(N, 1.0e-5)
    tau = np.full(N, 5.0)

    out = simulate(h, b, sskv, sske, tau, dt_yr=1.0)

    # Manual loop
    state = ConsolidationState(
        h_eff=h[0].copy(),
        h_pc=h[0].copy(),
        delta_inel=np.zeros(N),
        delta_elas=np.zeros(N),
    )
    for t in range(1, T):
        state = step_compaction(state, h[t], 1.0, b, sskv, sske, tau).state
    np.testing.assert_allclose(state.delta_inel, out["delta_inel"][-1], rtol=1e-10)
    np.testing.assert_allclose(state.h_pc, out["h_pc"][-1], rtol=1e-10)
