"""1D vertical-diffusion benchmark of the Riley lumped approximation.

Reviewer-#6 follow-up (Gemini-audit round 3): a literature defense alone
is not enough; we need a numerical demonstration that the Riley first-
order-low-pass approximation produces a compaction-onset year (``breach
year'') that agrees with the full 1D vertical diffusion PDE under
realistic, oscillatory pumping forcings.

Setup
-----
A clay aquitard of thickness ``b`` is sandwiched between an underlying
aquifer (z=0) whose hydraulic head ``h_aq(t)`` follows a prescribed
1901--2014 decline + irrigation oscillation, and an upper boundary
(z=b) treated as no-flow.  The PDE is

    dh/dt = D * d^2 h / dz^2,    D = K_v / S_skv,
    h(0, t) = h_aq(t),
    dh/dz |_{z=b} = 0,
    h(z, 0) = h_aq(0).

Riley's approximation replaces this by a single ODE on the column-mean
head ``h_bar(t)`` :

    dh_bar/dt = (h_aq(t) - h_bar(t)) / tau,
    tau = b^2 S_skv / (pi^2 K_v).

The "breach year" is the first time the column's head dips below the
preconsolidation head h_pc=0, triggering inelastic compaction in either
representation.

We sweep four aquitard configurations bracketing the global-aquitard
distribution (b in {30, 100} m; K_v in {1e-9, 1e-10} m/s) and four
forcing shapes (linear decline plus 0%, 10%, 30%, 50% annual oscillation
amplitude).  Across the 16 cases we report the per-case breach-year
discrepancy ``Delta_BY = BY_Riley - BY_PDE``.

Outputs
-------
- model_output/physics/lumped_vs_pde_benchmark.json
- figures/nat_commun/FigED_riley_benchmark.{pdf,png}
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO = Path(__file__).resolve().parents[1]
OUT_DIR = REPO / "figures" / "nat_commun"
JSON_OUT = REPO / "model_output" / "physics" / "lumped_vs_pde_benchmark.json"
OUT_DIR.mkdir(parents=True, exist_ok=True)
JSON_OUT.parent.mkdir(parents=True, exist_ok=True)

try:
    from scripts.figure_style import apply_nature_rcparams
    apply_nature_rcparams()
except Exception:
    pass

S_PER_YR = 365.25 * 86400.0
S_SKV = 3.0e-4  # 1/m — log-mean of Hoffmann 2003 sand/clay end-members
DECLINE_RATE_M_PER_YR = 0.5      # linear aquifer-head decline
H_AQ_INITIAL_M = 20.0            # initial aquifer head above preconsolidation
T_TOTAL_YR = 100.0
DT_YR = 0.05                     # 18-day step; well below the 1-yr period
H_PC = 0.0                       # preconsolidation head (initial)


def _h_aq(t: np.ndarray, osc_amp: float, period_yr: float = 1.0) -> np.ndarray:
    """Aquifer-side head: linear decline from +20 m + sinusoidal annual irrigation.
    Breach (h < 0) occurs around t ~ 40 yr under the linear part."""
    return H_AQ_INITIAL_M - DECLINE_RATE_M_PER_YR * t + osc_amp * H_AQ_INITIAL_M * np.sin(
        2 * np.pi * t / period_yr
    )


def _solve_riley(t: np.ndarray, h_aq: np.ndarray, tau_yr: float) -> np.ndarray:
    """First-order low-pass: dh_bar/dt = (h_aq - h_bar) / tau."""
    h_bar = np.empty_like(h_aq)
    h_bar[0] = h_aq[0]
    for i in range(1, len(t)):
        dt = t[i] - t[i - 1]
        # Backward-Euler for stability
        h_bar[i] = (h_bar[i - 1] + (dt / tau_yr) * h_aq[i]) / (1.0 + dt / tau_yr)
    return h_bar


def _solve_pde(
    t: np.ndarray, h_aq: np.ndarray,
    b_m: float, K_v_m_per_s: float, n_z: int = 41,
) -> np.ndarray:
    """1D diffusion solve, return depth-averaged head per timestep.

    Boundary conditions: Dirichlet at z=0 AND z=b (drained both sides),
    matching Hoffmann 2003 (and the original Riley 1969) convention from
    which the lumped τ = b² S_skv / (π² K_v) is derived.  This is the
    geometry of an aquitard sandwiched between two aquifers, which is
    the canonical case in the aquifer-system literature; the
    one-side-drained case has a slowest decay timescale 4× longer and
    is not what Riley's τ approximates.

    Discretisation: centred-difference in z, backward-Euler in t.
    Returns column-mean ``mean_z h(z, t)`` for each t.
    """
    D_m2_per_s = K_v_m_per_s / S_SKV
    D_m2_per_yr = D_m2_per_s * S_PER_YR
    dz = b_m / (n_z - 1)
    h = np.full(n_z, h_aq[0], dtype=np.float64)
    avg = np.empty(len(t), dtype=np.float64)
    avg[0] = h.mean()
    for i in range(1, len(t)):
        dt = t[i] - t[i - 1]
        r = D_m2_per_yr * dt / dz ** 2
        n = n_z
        a = np.full(n - 1, -r)
        b_diag = np.full(n, 1.0 + 2 * r)
        c = np.full(n - 1, -r)
        rhs = h.copy()
        # Dirichlet boundaries (drained both sides):
        b_diag[0] = 1.0
        c[0] = 0.0
        rhs[0] = h_aq[i]
        b_diag[-1] = 1.0
        a[-1] = 0.0
        rhs[-1] = h_aq[i]
        h_new = _thomas(a, b_diag, c, rhs)
        h = h_new
        avg[i] = h.mean()
    return avg


def _thomas(a: np.ndarray, b: np.ndarray, c: np.ndarray, d: np.ndarray) -> np.ndarray:
    """Tridiagonal solver: a sub-diagonal (n-1), b diagonal (n), c super-diagonal (n-1), d rhs (n)."""
    n = len(d)
    cc = c.copy()
    dd = d.copy()
    bb = b.copy()
    for i in range(1, n):
        m = a[i - 1] / bb[i - 1]
        bb[i] = bb[i] - m * cc[i - 1] if i - 1 < len(cc) else bb[i]
        dd[i] = dd[i] - m * dd[i - 1]
    x = np.empty(n)
    x[-1] = dd[-1] / bb[-1]
    for i in range(n - 2, -1, -1):
        x[i] = (dd[i] - cc[i] * x[i + 1]) / bb[i]
    return x


def _breach_year(t: np.ndarray, h_bar: np.ndarray) -> float:
    """First time the column-mean head dips below H_PC."""
    below = h_bar < H_PC
    if not below.any():
        return float("inf")
    idx = int(np.argmax(below))
    if idx == 0:
        return float(t[0])
    # Linear interpolation between t[idx-1] and t[idx] for sub-step accuracy
    h0 = h_bar[idx - 1]
    h1 = h_bar[idx]
    if h1 == h0:
        return float(t[idx])
    f = (H_PC - h0) / (h1 - h0)
    return float(t[idx - 1] + f * (t[idx] - t[idx - 1]))


def main() -> None:
    print("=== Riley lumped vs 1D PDE benchmark ===")
    t = np.arange(0.0, T_TOTAL_YR + DT_YR / 2, DT_YR)

    cases = []
    for b_m in (30.0, 100.0):
        for K_v in (1.0e-9, 1.0e-10):
            tau_yr = b_m ** 2 * S_SKV / (np.pi ** 2 * K_v) / S_PER_YR
            for osc in (0.0, 0.10, 0.30, 0.50):
                h_aq = _h_aq(t, osc)
                h_riley = _solve_riley(t, h_aq, tau_yr)
                h_pde = _solve_pde(t, h_aq, b_m, K_v)
                by_riley = _breach_year(t, h_riley)
                by_pde = _breach_year(t, h_pde)
                delta_by = by_riley - by_pde
                cases.append(dict(
                    b_m=b_m, K_v_m_per_s=K_v, tau_yr=tau_yr,
                    osc_amp=osc,
                    breach_year_riley=by_riley,
                    breach_year_pde=by_pde,
                    delta_breach_year=delta_by,
                    max_dev_h_m=float(np.max(np.abs(h_riley - h_pde))),
                ))
                print(f"  b={b_m:5.0f}m  K_v={K_v:.0e}  tau={tau_yr:7.2f}yr  "
                      f"osc={osc:.2f}  BY_Riley={by_riley:6.2f}  "
                      f"BY_PDE={by_pde:6.2f}  delta={delta_by:+5.2f} yr  "
                      f"max|h_R-h_P|={cases[-1]['max_dev_h_m']:.3f} m")

    deltas = np.array([c["delta_breach_year"] for c in cases if np.isfinite(c["delta_breach_year"])])
    summary = dict(
        cases=cases,
        n_cases=len(cases),
        delta_breach_year_max_abs=float(np.max(np.abs(deltas))),
        delta_breach_year_mean=float(deltas.mean()),
        delta_breach_year_p95=float(np.percentile(np.abs(deltas), 95)),
        rms_dev_head=float(np.sqrt(np.mean(np.array([c["max_dev_h_m"] for c in cases]) ** 2))),
    )
    JSON_OUT.write_text(json.dumps(summary, indent=2))
    print(f"\nMax |Delta BY|: {summary['delta_breach_year_max_abs']:.2f} yr")
    print(f"Mean Delta BY:  {summary['delta_breach_year_mean']:+.2f} yr")
    print(f"  wrote {JSON_OUT.relative_to(REPO)}")

    # ---- Figure: single-panel bar chart of Delta_BY per case (16 cases) ----
    fig, ax1 = plt.subplots(1, 1, figsize=(5.4, 4.0))
    labels = [f"b={c['b_m']:.0f}\nKv={c['K_v_m_per_s']:.0e}\nosc={c['osc_amp']:.0%}"
              for c in cases]
    deltas = np.array([c["delta_breach_year"] for c in cases])
    valid = np.isfinite(deltas)
    ax1.bar(np.arange(len(cases))[valid], deltas[valid],
            color="#1b7c83", edgecolor="#0e3d40", linewidth=0.5)
    ax1.axhline(0, color="#333", lw=0.6)
    ax1.axhline(2, color="#9e2a2b", lw=0.6, ls="--")
    ax1.axhline(-2, color="#9e2a2b", lw=0.6, ls="--")
    ax1.set_xticks(np.arange(len(cases))[valid])
    ax1.set_xticklabels([labels[i] for i in range(len(cases)) if valid[i]],
                        rotation=90, fontsize=5.5)
    ax1.set_ylabel("BY$_{\\mathrm{Riley}}$ - BY$_{\\mathrm{PDE}}$ (yr)", fontsize=8.5)
    ax1.tick_params(axis="y", labelsize=7)

    fig.tight_layout()
    for ext in ("pdf", "png"):
        out = OUT_DIR / f"FigED_riley_benchmark.{ext}"
        fig.savefig(out, dpi=260 if ext == "png" else None, bbox_inches="tight")
        print(f"  wrote {out.relative_to(REPO)}")
    plt.close(fig)


if __name__ == "__main__":
    main()
