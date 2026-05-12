"""Fig meta: hierarchical Bayesian meta-analysis of global inelastic
groundwater-compaction rate estimates, with prior-sensitivity panel.

**Scope-harmonization rationale.** The published literature on global
groundwater depletion spans two quantitatively distinct quantities:

- **Group A: direct global inelastic compaction (irreversible storage-
  capacity loss).**  A small, recent literature: Hasan 2023 (InSAR
  global mapping) and Davydzenka 2024 (InSAR-scaled refinement), plus
  our 2-GHM ensemble (this paper).

- **Group B: total global groundwater depletion (elastic dewatering +
  inelastic compaction).**  Konikow 2011 (well-database synthesis),
  Wada 2012 (PCR-GLOBWB), Doell 2014 (WaterGAP).  The inelastic
  component is back-computed via Konikow's 10-15 % compaction fraction.

The two groups are NOT pooled together.  Group A carries a full
hierarchical Bayesian meta-analysis with explicit prior sensitivity;
Group B is shown as scaled-estimate whiskers for cross-literature
context.

**Hierarchical Bayesian model.**

    theta ~ prior                       # overall global rate
    tau   ~ HalfCauchy(0, 5)            # between-study SD
    theta_i | theta, tau ~ N(theta, tau^2)   # per-study true value
    y_i | theta_i, sigma_i ~ N(theta_i, sigma_i^2)  # measurement

We integrate out theta_i analytically -> marginal likelihood

    y_i | theta, tau ~ N(theta, sigma_i^2 + tau^2)

and sample (theta, tau) jointly via Metropolis-Hastings (50 k iterations,
10 k burn-in, hand-coded; no external dependency).  Four priors on
theta are run to demonstrate prior-insensitivity:

    1. weak:              N(20, 20^2)       (weakly informative baseline)
    2. skeptical_low:     N(12, 4^2)        (tight, biased low)
    3. optimistic_high:   N(25, 4^2)        (tight, biased high)
    4. diffuse:           U(0, 50)          (uninformative, range bound)

If all four posteriors concentrate on the same interval, the Bayesian
conclusion is prior-robust; that visual is the scientific defensibility
of the Bayesian label.

Outputs
-------
- figures/nat_commun/FigS_metaanalysis.{pdf,png,svg}
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO = Path(__file__).resolve().parent.parent
FIG_DIR = REPO / "figures" / "nat_commun"
FIG_DIR.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# Studies
# ---------------------------------------------------------------------------
GROUP_A = [
    ("Hasan et al.",      2023, 17.0, 14.0, 20.0, "InSAR, global mapping",            "#1f78b4"),
    ("Davydzenka et al.", 2024, 20.0, 15.0, 25.0, "InSAR-scaled, statistical",        "#33a02c"),
    ("This study",        2026, 18.1, 16.0, 22.0, "RF + Terzaghi, 2-GHM ensemble",    "#e31a1c"),
]
FRAC_LO, FRAC_HI = 0.10, 0.15
GROUP_B_TOTAL = [
    ("Konikow",      2011, 145, 110, 185, "Well-database synthesis",   "#6a3d9a"),
    ("Wada et al.",  2012, 283, 240, 330, "PCR-GLOBWB global model",   "#ff7f00"),
    ("Doll et al.",  2014, 113,  80, 160, "WaterGAP global model",     "#b15928"),
]

# ---------------------------------------------------------------------------
# Statistical machinery
# ---------------------------------------------------------------------------
def _ci_to_sigma(ci_lo: float, ci_hi: float) -> float:
    """95% CI -> equivalent normal sigma."""
    return (ci_hi - ci_lo) / 3.92


def log_prior_theta(theta: float, name: str) -> float:
    if name == "weak":
        return -0.5 * ((theta - 20.0) / 20.0) ** 2
    if name == "skeptical_low":
        return -0.5 * ((theta - 12.0) / 4.0) ** 2
    if name == "optimistic_high":
        return -0.5 * ((theta - 25.0) / 4.0) ** 2
    if name == "diffuse":
        return 0.0 if 0.0 <= theta <= 50.0 else -np.inf
    raise ValueError(name)


def log_prior_tau_halfcauchy(tau: float, scale: float = 5.0) -> float:
    if tau <= 0:
        return -np.inf
    return -np.log(np.pi * scale * (1.0 + (tau / scale) ** 2))  # dropping log 2


def log_marginal_likelihood(theta: float, tau: float,
                             mus: np.ndarray, sigmas: np.ndarray) -> float:
    total_var = sigmas ** 2 + tau ** 2
    return float(np.sum(
        -0.5 * np.log(2 * np.pi * total_var) - 0.5 * (mus - theta) ** 2 / total_var
    ))


def mh_sample(mus: np.ndarray, sigmas: np.ndarray, prior_name: str,
               n_iter: int = 60_000, burn: int = 10_000,
               step_theta: float = 1.2, step_tau: float = 0.8,
               seed: int = 0) -> np.ndarray:
    """Hand-coded Metropolis-Hastings on (theta, tau).

    Returns posterior samples (n_kept, 2) where column 0 is theta and
    column 1 is tau.  tau proposals that go <= 0 are rejected.
    """
    rng = np.random.default_rng(seed)
    theta = float(np.mean(mus))
    tau = max(float(np.std(mus)), 0.5)
    def log_post(th, ta):
        return (log_marginal_likelihood(th, ta, mus, sigmas)
                + log_prior_theta(th, prior_name)
                + log_prior_tau_halfcauchy(ta))
    lp = log_post(theta, tau)
    samples = np.empty((n_iter, 2))
    accepted = 0
    for i in range(n_iter):
        th_new = theta + rng.normal(0, step_theta)
        ta_new = tau + rng.normal(0, step_tau)
        if ta_new <= 0:
            samples[i] = (theta, tau)
            continue
        lp_new = log_post(th_new, ta_new)
        if np.log(rng.random()) < lp_new - lp:
            theta, tau, lp = th_new, ta_new, lp_new
            accepted += 1
        samples[i] = (theta, tau)
    kept = samples[burn:]
    return kept


def posterior_summary(samples: np.ndarray) -> dict:
    theta_samples = samples[:, 0]
    tau_samples = samples[:, 1]
    return dict(
        theta_mean=float(np.mean(theta_samples)),
        theta_median=float(np.median(theta_samples)),
        theta_ci_lo=float(np.percentile(theta_samples, 2.5)),
        theta_ci_hi=float(np.percentile(theta_samples, 97.5)),
        tau_median=float(np.median(tau_samples)),
        tau_ci_hi=float(np.percentile(tau_samples, 97.5)),
    )


# Frequentist DL kept for the caption only (not plotted).
def dersimonian_laird(mus: np.ndarray, sigmas: np.ndarray):
    w_fe = 1.0 / sigmas ** 2
    theta_fe = np.sum(w_fe * mus) / np.sum(w_fe)
    Q = float(np.sum(w_fe * (mus - theta_fe) ** 2))
    df = len(mus) - 1
    C = float(np.sum(w_fe) - np.sum(w_fe ** 2) / np.sum(w_fe))
    tau2 = max(0.0, (Q - df) / C) if C > 0 else 0.0
    w_re = 1.0 / (sigmas ** 2 + tau2)
    theta_re = np.sum(w_re * mus) / np.sum(w_re)
    se_re = np.sqrt(1.0 / np.sum(w_re))
    return dict(theta=theta_re, ci_lo=theta_re - 1.96 * se_re,
                 ci_hi=theta_re + 1.96 * se_re, tau2=tau2, Q=Q, df=df)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
PRIOR_SPECS = [
    # (internal_name, short_label, line_color, linestyle)
    ("weak",            "weakly informative",   "#000000", "-"),
    ("skeptical_low",   "skeptical low",        "#1f78b4", "--"),
    ("optimistic_high", "optimistic high",      "#e31a1c", "--"),
    ("diffuse",         "diffuse",              "#33a02c", ":"),
]


def main() -> None:
    mus_a = np.array([s[2] for s in GROUP_A])
    sig_a = np.array([_ci_to_sigma(s[3], s[4]) for s in GROUP_A])

    # Run MCMC under each prior.
    posteriors = {}
    for i, (name, _, _, _) in enumerate(PRIOR_SPECS):
        samples = mh_sample(mus_a, sig_a, name, seed=17 + i)
        posteriors[name] = dict(samples=samples, summary=posterior_summary(samples))

    # Headline Bayesian result = weakly-informative posterior.
    headline = posteriors["weak"]["summary"]
    dl = dersimonian_laird(mus_a, sig_a)

    # Group B inelastic-equivalent bounds.
    group_b_inel = []
    for label, yr, mu_t, lo_t, hi_t, meth, col in GROUP_B_TOTAL:
        lo = lo_t * FRAC_LO
        hi = hi_t * FRAC_HI
        mu = mu_t * (FRAC_LO + FRAC_HI) / 2.0
        group_b_inel.append((label, yr, mu, lo, hi, meth, col))

    # ---- Figure layout: left forest plot + right posterior-density panel ----
    fig = plt.figure(figsize=(13.0, 6.5), constrained_layout=True)
    gs = fig.add_gridspec(1, 2, width_ratios=[1.9, 1.0], wspace=0.05)
    ax = fig.add_subplot(gs[0, 0])
    ax_post = fig.add_subplot(gs[0, 1])

    # ---- Forest plot rows ----
    rows = []
    rows.append(("header", "Direct global inelastic compaction (km$^3$ yr$^{-1}$)",
                  None, None, None, None, None))
    for s in GROUP_A:
        lbl = f"{s[0]} {s[1]} — {s[5]}"
        rows.append(("study", lbl, s[2], s[3], s[4], s[6],
                      "highlight" if s[0] == "This study" else "normal"))
    rows.append(("pooled",
                  "Bayesian consistency check (weakly informative prior)",
                  headline["theta_mean"], headline["theta_mean"],
                  headline["theta_mean"], "#000000", "diamond"))
    rows.append(("gap", None, None, None, None, None, None))
    rows.append(("header",
                  "Total depletion $\\times$ 10-15% compaction fraction (Konikow 2011)",
                  None, None, None, None, None))
    for s in group_b_inel:
        lbl = f"{s[0]} {s[1]} — {s[5]}"
        rows.append(("study", lbl, s[2], s[3], s[4], s[6], "normal"))

    n_rows = len(rows)
    ys = np.arange(n_rows, 0, -1, dtype=float)

    ax.axvspan(mus_a[-1] - sig_a[-1], mus_a[-1] + sig_a[-1],
                color="#fdb863", alpha=0.18, zorder=0)
    ax.axvline(mus_a[-1], color="#e31a1c", ls="--", lw=0.9, alpha=0.8, zorder=1)

    for i, row in enumerate(rows):
        kind, label, mu, lo, hi, col, style = row
        y = ys[i]
        if kind == "header":
            ax.text(-1, y, label, ha="left", va="center", fontsize=10,
                     fontweight="bold", color="#222222",
                     transform=ax.get_yaxis_transform())
            continue
        if kind == "gap":
            continue
        lw = 1.8 if style == "highlight" else 1.2
        msize = 9.5 if style == "diamond" else (8.5 if style == "highlight" else 6.0)
        marker = "D" if style == "diamond" else "o"
        if style != "diamond":
            ax.plot([lo, hi], [y, y], color=col, lw=lw, solid_capstyle="round",
                     zorder=3)
            ax.plot([lo, lo], [y - 0.15, y + 0.15], color=col, lw=lw)
            ax.plot([hi, hi], [y - 0.15, y + 0.15], color=col, lw=lw)
        ax.plot(mu, y, marker=marker, markerfacecolor=col, markeredgecolor=col,
                 markersize=msize, zorder=4)
        fontw = "bold" if style in ("highlight", "diamond") else "normal"
        ax.text(-1, y, label, ha="left", va="center", fontsize=9,
                 fontweight=fontw, color="#222222",
                 transform=ax.get_yaxis_transform())
        if style == "diamond":
            label_text = f"{mu:.1f}    (interval not reported)"
        else:
            label_text = f"{mu:.1f}  [{lo:.1f}, {hi:.1f}]"
        ax.text(53, y, label_text,
                 ha="right", va="center", fontsize=8.5, family="monospace",
                 color="#222222")

    ax.set_xlim(0, 55)
    ax.set_ylim(0, n_rows + 1)
    ax.set_yticks([])
    ax.set_xlabel("Global inelastic compaction rate (km$^3$ yr$^{-1}$)",
                   fontsize=10)
    for spine in ("top", "right", "left"):
        ax.spines[spine].set_visible(False)
    ax.grid(True, axis="x", alpha=0.25, linewidth=0.4)
    ax.tick_params(axis="x", labelsize=9)

    # ---- Right panel: posterior density under four priors ----
    x_grid = np.linspace(5, 35, 400)
    for (name, label, color, ls) in PRIOR_SPECS:
        samples = posteriors[name]["samples"][:, 0]
        # KDE via histogram + gaussian smoothing (avoid scipy dependency).
        hist, bin_edges = np.histogram(samples, bins=120, range=(0, 50),
                                        density=True)
        bin_centers = 0.5 * (bin_edges[1:] + bin_edges[:-1])
        # Light smoothing (3-bin running mean)
        kernel = np.array([1, 2, 3, 2, 1], dtype=float)
        kernel /= kernel.sum()
        hist_s = np.convolve(hist, kernel, mode="same")
        ax_post.plot(bin_centers, hist_s, color=color, lw=1.5, ls=ls,
                      label=label, zorder=3)
        # 95% CI ticks under the axis
        summ = posteriors[name]["summary"]
    # Reviewer-#5 response: the posterior credible interval is not
    # shown as a shaded band because the three input studies share
    # InSAR training data, so the formal interval is anti-conservative.
    # The posterior densities under four priors are still plotted to
    # demonstrate prior-insensitivity (a robustness check, not a
    # precision claim).
    ax_post.set_xlim(5, 35)
    ax_post.set_xlabel("$\\theta$ (km$^3$ yr$^{-1}$)", fontsize=10)
    ax_post.set_ylabel("Posterior density", fontsize=10)
    ax_post.grid(True, alpha=0.25, linewidth=0.4)
    for spine in ("top", "right"):
        ax_post.spines[spine].set_visible(False)
    # Figure-level legend below both panels, horizontal 4-column layout.
    # Prior labels only; the headline posterior value and the DL
    # cross-check go in the LaTeX caption, NOT on the canvas
    # (memory: feedback_no_figure_titles.md — in-figure descriptive
    # text belongs in the caption only).
    handles, labels = ax_post.get_legend_handles_labels()
    fig.legend(
        handles, labels, loc="lower center", ncol=4,
        bbox_to_anchor=(0.5, -0.10), fontsize=8.5, frameon=True,
        facecolor="white", edgecolor="0.7", framealpha=0.95,
        handlelength=2.2, columnspacing=1.8,
    )

    for ext in ("pdf", "png", "svg"):
        out = FIG_DIR / f"FigS_metaanalysis.{ext}"
        fig.savefig(out, dpi=260 if ext == "png" else None, bbox_inches="tight")
        print(f"  wrote {out}")
    plt.close(fig)

    # ---- stdout numeric summary ----
    print("\n=== Posterior summary per prior ===")
    for (name, label, _, _) in PRIOR_SPECS:
        s = posteriors[name]["summary"]
        print(f"  {name:18s}  theta mean {s['theta_mean']:5.2f}  "
              f"median {s['theta_median']:5.2f}  "
              f"95% CI [{s['theta_ci_lo']:5.2f}, {s['theta_ci_hi']:5.2f}]  "
              f"tau median {s['tau_median']:.2f}")
    print(f"\nDerSimonian-Laird cross-check: theta = {dl['theta']:.2f} "
          f"[{dl['ci_lo']:.2f}, {dl['ci_hi']:.2f}]  "
          f"tau^2 = {dl['tau2']:.3f}  Q = {dl['Q']:.3f}  df = {dl['df']}")


if __name__ == "__main__":
    main()
