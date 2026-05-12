"""Lumped 1D Terzaghi aquitard consolidation with Riley drainage delay.

Physical model (per 2 km grid cell, vectorised over cells):

    State variables
        h_eff      : effective mid-aquitard head (m)        — low-pass filter of forcing
        h_pc       : running preconsolidation head (m)      — monotone minimum of h_eff
        delta_inel : cumulative inelastic compaction (m)    — permanent subsidence
        delta_elas : cumulative elastic compaction (m)      — recoverable

    Forcing
        h(t)       : hydraulic head time series (m)

    Drainage-lag approximation (Riley 1969, linear-reservoir form of the
    Terzaghi consolidation PDE):

        tau_b       = b^2 * S_skv / (pi^2 * K_v)
        dh_eff/dt   = (h - h_eff) / tau_b

    Exact piecewise-constant-forcing update over timestep dt:

        h_eff_new   = h + (h_eff - h) * exp(-dt / tau_b)

    Compaction law (Hoffmann et al. 2003; Galloway 2011):

        inelastic_drop  = max(0, min(h_eff, h_pc) - h_eff_new)
        elastic_drop    = (h_eff - h_eff_new) - inelastic_drop
        d(delta_inel)   = S_skv * b * inelastic_drop        (>= 0, permanent)
        d(delta_elas)   = S_ske * b * elastic_drop          (signed, recoverable)
        h_pc_new        = min(h_pc, h_eff_new)              (monotone)

    Storage loss volume:

        dV_loss_km3 = d(delta_inel) * A / 1e9

    The inelastic regime activates only when head drops below both the
    previous h_eff AND the preconsolidation head h_pc.  Head rebound — even
    below h_pc — is purely elastic.  Inelastic compaction is monotone (d >= 0).

    **Known bias of the lumped form** (stated in manuscript Methods): the
    first-order delay over-estimates early compaction when tau_b is short
    and under-estimates total compaction when head rebounds within tau_b.
    Riley's approximation reproduces full 1D-PDE results within ~5-10% for
    monotonic head decline (Hoffmann 2003, Fig. 3) and is the operational
    simplification used in MODFLOW-SUB.

References
----------
Riley, F. S. (1969). Analysis of borehole extensometer data from central
    California. In *Land Subsidence*, IAHS Publ. 89, 423-431.
Terzaghi, K. (1943). *Theoretical Soil Mechanics*. Wiley.
Hoffmann, J., Leake, S. A., Galloway, D. L. & Wilson, A. M. (2003).
    MODFLOW-2000 Ground-Water Model — User Guide to the Subsidence and
    Aquifer-System Compaction (SUB) Package. USGS OFR 03-233.
Galloway, D. L. (2011). *Review of land subsidence in the United States*,
    USGS Circular.
Hughes, J. D., Leake, S. A., Galloway, D. L. & White, J. T. (2022).
    Documentation for the Skeletal Storage, Compaction, and Subsidence
    (CSUB) Package of MODFLOW 6. USGS Techniques and Methods 6-A62.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import NamedTuple

import numpy as np

# ---------------------------------------------------------------------------
# Hoffmann (2003, Table 1) skeletal-storage end-members.
# Sskv and Sske span ~3 orders of magnitude between sand- and clay-dominated
# aquitards.  Log-interpolate on clay fraction and scale up under confining
# pressure where the inelastic regime is active.
# ---------------------------------------------------------------------------
SSKV_SAND = 2.0e-5   # inelastic specific storage, sand-dominated   [1/m]
SSKV_CLAY = 3.0e-3   # inelastic specific storage, clay-dominated   [1/m]
SSKE_SAND = 5.0e-6   # elastic specific storage,   sand-dominated   [1/m]
SSKE_CLAY = 1.0e-4   # elastic specific storage,   clay-dominated   [1/m]

CONFINING_FACTOR = 1.5   # multiplier on Sskv where confining-layer flag = 1

# Default vertical hydraulic conductivity for aquitard clay (Freeze & Cherry
# 1979, Table 2.2: clay ~ 1e-11 to 1e-8 m/s; midpoint ~ 1e-9).
KV_DEFAULT = 1.0e-9  # m/s

# Seconds per year (Julian).
SECONDS_PER_YEAR = 365.25 * 24.0 * 3600.0

# Numerical floor on tau_b to avoid division by zero and to bound the
# low-pass filter coefficient.  A 1-day floor on an annual timestep gives
# exp(-dt/tau_b) ~ 0, i.e. instantaneous equilibration — correct physics.
TAU_B_FLOOR_YR = 1.0 / 365.25


# ---------------------------------------------------------------------------
# Parameter derivation from lithology
# ---------------------------------------------------------------------------
def skeletal_storage_from_litho(
    clay_frac: np.ndarray,
    confining_flag: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Map lithology to (S_skv, S_ske) per cell.

    Log-interpolate the Hoffmann 2003 end-members on the normalised clay
    indicator; multiply S_skv by CONFINING_FACTOR where the confining-layer
    flag indicates a confined aquifer system.

    Parameters
    ----------
    clay_frac : ndarray
        Normalised clay indicator in [0, 1] (predictor
        ``Normalized_clay_indicator.tif``).
    confining_flag : ndarray
        Binary 0/1 confining-layer flag (predictor ``Confining_layers.tif``).

    Returns
    -------
    (S_skv, S_ske) : tuple of float32 ndarrays, same shape as inputs.
        Units 1/m.  NaNs are preserved.
    """
    clay = np.clip(np.asarray(clay_frac, dtype=np.float64), 0.0, 1.0)
    # Log-interpolate between sand and clay end-members.
    log_sskv = np.log(SSKV_SAND) + clay * (np.log(SSKV_CLAY) - np.log(SSKV_SAND))
    log_sske = np.log(SSKE_SAND) + clay * (np.log(SSKE_CLAY) - np.log(SSKE_SAND))
    sskv = np.exp(log_sskv)
    sske = np.exp(log_sske)

    confined = np.asarray(confining_flag) > 0.5
    sskv = np.where(confined, sskv * CONFINING_FACTOR, sskv)

    nan_mask = ~np.isfinite(clay_frac) | ~np.isfinite(confining_flag)
    sskv = np.where(nan_mask, np.nan, sskv).astype(np.float32)
    sske = np.where(nan_mask, np.nan, sske).astype(np.float32)
    return sskv, sske


def drainage_timescale(
    b: np.ndarray,
    Sskv: np.ndarray,
    Kv: float | np.ndarray = KV_DEFAULT,
) -> np.ndarray:
    """Riley (1969) linear-reservoir aquitard drainage timescale, in YEARS.

    tau_b = b^2 * S_skv / (pi^2 * K_v)

    Parameters
    ----------
    b : ndarray
        Drainable aquitard thickness (m).
    Sskv : ndarray
        Inelastic specific storage (1/m).
    Kv : float or ndarray
        Vertical hydraulic conductivity (m/s).  Default ``KV_DEFAULT``.

    Returns
    -------
    ndarray of float32, shape of inputs, in **years**.  Floored at
    ``TAU_B_FLOOR_YR`` to avoid blow-up of exp(-dt/tau_b) on degenerate
    cells.
    """
    b = np.asarray(b, dtype=np.float64)
    Sskv = np.asarray(Sskv, dtype=np.float64)
    tau_seconds = (b * b) * Sskv / (np.pi * np.pi * np.asarray(Kv, dtype=np.float64))
    tau_years = tau_seconds / SECONDS_PER_YEAR
    return np.maximum(tau_years, TAU_B_FLOOR_YR).astype(np.float32)


# ---------------------------------------------------------------------------
# State container and single timestep update
# ---------------------------------------------------------------------------
@dataclass
class ConsolidationState:
    """Per-cell state for the lumped consolidation model.

    All arrays share the same shape; typically 1-D (cell index) or 2-D
    (lat, lon).  Units: metres for head and compaction.
    """
    h_eff: np.ndarray          # effective mid-aquitard head (m)
    h_pc: np.ndarray           # preconsolidation head = monotone min of h_eff (m)
    delta_inel: np.ndarray     # cumulative inelastic compaction (m)  [>= 0, monotone]
    delta_elas: np.ndarray     # cumulative elastic compaction  (m)  [signed]


class StepResult(NamedTuple):
    state: ConsolidationState
    d_delta_inel: np.ndarray   # inelastic compaction increment this step (m) [>= 0]
    d_delta_elas: np.ndarray   # elastic compaction increment this step  (m) [signed]


def step_compaction(
    state: ConsolidationState,
    h_forcing: np.ndarray,
    dt_yr: float,
    b: np.ndarray,
    Sskv: np.ndarray,
    Sske: np.ndarray,
    tau_b_yr: np.ndarray,
) -> StepResult:
    """Advance one timestep, vectorised over cells.

    Parameters
    ----------
    state : ConsolidationState
        Current state.  Arrays are read but not mutated; a new state is
        returned.
    h_forcing : ndarray
        Aquifer head at this timestep (m), same shape as state arrays.
    dt_yr : float
        Timestep length in years (e.g. 1.0 for annual).
    b, Sskv, Sske, tau_b_yr : ndarrays
        Aquitard thickness (m), specific storages (1/m), drainage timescale
        (years).  All share the state shape.

    Returns
    -------
    StepResult
        New state plus the per-step compaction increments.
    """
    # Exact low-pass-filter update for piecewise-constant forcing.
    alpha = np.exp(-dt_yr / np.asarray(tau_b_yr, dtype=np.float64))
    h_eff_new = h_forcing + (state.h_eff - h_forcing) * alpha

    # Amount of head drop that occurs below both (prior h_eff) AND h_pc.
    # This is the only regime in which inelastic (permanent) compaction accrues.
    inelastic_drop = np.maximum(
        0.0, np.minimum(state.h_eff, state.h_pc) - h_eff_new
    )
    elastic_drop = (state.h_eff - h_eff_new) - inelastic_drop  # signed

    d_delta_inel = (Sskv * b * inelastic_drop).astype(np.float64)
    d_delta_elas = (Sske * b * elastic_drop).astype(np.float64)

    new_state = ConsolidationState(
        h_eff=h_eff_new.astype(state.h_eff.dtype),
        h_pc=np.minimum(state.h_pc, h_eff_new).astype(state.h_pc.dtype),
        delta_inel=(state.delta_inel + d_delta_inel).astype(state.delta_inel.dtype),
        delta_elas=(state.delta_elas + d_delta_elas).astype(state.delta_elas.dtype),
    )
    return StepResult(
        state=new_state,
        d_delta_inel=d_delta_inel.astype(np.float32),
        d_delta_elas=d_delta_elas.astype(np.float32),
    )


# ---------------------------------------------------------------------------
# Full trajectory
# ---------------------------------------------------------------------------
def simulate(
    h_series: np.ndarray,
    b: np.ndarray,
    Sskv: np.ndarray,
    Sske: np.ndarray,
    tau_b_yr: np.ndarray,
    h_pc0: np.ndarray | None = None,
    h_eff0: np.ndarray | None = None,
    dt_yr: float = 1.0,
) -> dict:
    """Run the lumped consolidation model forward over a head time series.

    Parameters
    ----------
    h_series : ndarray
        Head forcing, shape ``(T, *cells)``.  Time on axis 0.
    b, Sskv, Sske, tau_b_yr : ndarrays
        Per-cell aquitard parameters, shape ``(*cells,)``.
    h_pc0 : ndarray, optional
        Initial preconsolidation head (m).  Default: ``h_series[0]``
        (assume system is at preconsolidation at t=0, the conservative
        choice; tightens with a longer spin-up window from hindcast).
    h_eff0 : ndarray, optional
        Initial effective head (m).  Default: ``h_series[0]`` (in
        equilibrium with forcing).
    dt_yr : float
        Timestep in years.  Default 1.0 (annual).

    Returns
    -------
    dict with keys:
        ``h_eff``      : (T, *cells) effective head trajectory (m)
        ``h_pc``       : (T, *cells) preconsolidation head trajectory (m)
        ``delta_inel`` : (T, *cells) cumulative inelastic compaction (m)
        ``delta_elas`` : (T, *cells) cumulative elastic compaction (m)
        ``d_delta_inel``: (T, *cells) per-step inelastic increment (m)
        ``d_delta_elas``: (T, *cells) per-step elastic increment (m)

    Time index 0 corresponds to the initial condition; per-step increments
    at index 0 are zero by convention.
    """
    h = np.asarray(h_series, dtype=np.float64)
    if h.ndim < 1:
        raise ValueError("h_series must have at least a time axis")
    T = h.shape[0]
    cell_shape = h.shape[1:]
    b = np.broadcast_to(np.asarray(b, dtype=np.float64), cell_shape).copy()
    Sskv = np.broadcast_to(np.asarray(Sskv, dtype=np.float64), cell_shape).copy()
    Sske = np.broadcast_to(np.asarray(Sske, dtype=np.float64), cell_shape).copy()
    tau = np.broadcast_to(np.asarray(tau_b_yr, dtype=np.float64), cell_shape).copy()

    h_pc0 = h[0].copy() if h_pc0 is None else np.broadcast_to(h_pc0, cell_shape).astype(np.float64).copy()
    h_eff0 = h[0].copy() if h_eff0 is None else np.broadcast_to(h_eff0, cell_shape).astype(np.float64).copy()

    state = ConsolidationState(
        h_eff=h_eff0,
        h_pc=h_pc0,
        delta_inel=np.zeros(cell_shape, dtype=np.float64),
        delta_elas=np.zeros(cell_shape, dtype=np.float64),
    )

    out_shape = (T,) + cell_shape
    traj_h_eff = np.empty(out_shape, dtype=np.float64)
    traj_h_pc = np.empty(out_shape, dtype=np.float64)
    traj_delta_inel = np.empty(out_shape, dtype=np.float64)
    traj_delta_elas = np.empty(out_shape, dtype=np.float64)
    traj_dinel = np.zeros(out_shape, dtype=np.float64)
    traj_delas = np.zeros(out_shape, dtype=np.float64)

    traj_h_eff[0] = state.h_eff
    traj_h_pc[0] = state.h_pc
    traj_delta_inel[0] = state.delta_inel
    traj_delta_elas[0] = state.delta_elas

    for t in range(1, T):
        res = step_compaction(state, h[t], dt_yr, b, Sskv, Sske, tau)
        state = res.state
        traj_h_eff[t] = state.h_eff
        traj_h_pc[t] = state.h_pc
        traj_delta_inel[t] = state.delta_inel
        traj_delta_elas[t] = state.delta_elas
        traj_dinel[t] = res.d_delta_inel
        traj_delas[t] = res.d_delta_elas

    return dict(
        h_eff=traj_h_eff,
        h_pc=traj_h_pc,
        delta_inel=traj_delta_inel,
        delta_elas=traj_delta_elas,
        d_delta_inel=traj_dinel,
        d_delta_elas=traj_delas,
    )


# ---------------------------------------------------------------------------
# Storage-loss aggregation
# ---------------------------------------------------------------------------
def storage_loss_volume(
    d_delta_inel: np.ndarray,
    area_m2: np.ndarray,
) -> np.ndarray:
    """Convert per-cell inelastic compaction increments to volume (km^3).

    Parameters
    ----------
    d_delta_inel : ndarray
        Inelastic compaction increment per step (m), shape ``(T, *cells)``
        or ``(*cells,)``.
    area_m2 : ndarray
        Cell area (m^2), shape ``(*cells,)``.

    Returns
    -------
    ndarray
        Storage-loss volume (km^3) per step if input is time-resolved, or a
        scalar/array otherwise.  Sums over spatial axes; preserves time.
    """
    d = np.asarray(d_delta_inel, dtype=np.float64)
    A = np.asarray(area_m2, dtype=np.float64)
    if d.shape == A.shape:
        return np.nansum(d * A) / 1.0e9
    if d.shape[1:] != A.shape:
        raise ValueError(
            f"d_delta_inel trailing dims {d.shape[1:]} must match area_m2 shape {A.shape}"
        )
    vol_m3 = np.nansum(d * A, axis=tuple(range(1, d.ndim)))
    return vol_m3 / 1.0e9
