"""Threshold sensitivity of the headline 76.1% breached fraction.

The manuscript abstract reports "65--85% across the 1--10 mm threshold band".
That sensitivity is on the SAME breach criterion that produces the 76.1%
headline (compute_tic.py union-of-GCMs delta_inel > INEL_FLOOR_M), not
the strict 5 mm + q05>0 criterion of irreversibility_criterion.py (which
yields ~10 cells globally and produces the empty-looking panel a in the
prior FigS_irreversibility figure).

Here we sweep the INEL_FLOOR_M threshold over realistic literature-anchored
values (0.05, 0.1, 0.5, 1.0, 5.0, 10.0 mm of cumulative inelastic
compaction at end-of-hindcast) on the per-GCM delta_inel rasters,
compute the union-of-GCMs breach mask at each threshold, and report the
breach fraction relative to the manuscript's TOTAL_AQUITARD_ELIGIBLE
constant.

Outputs
-------
- model_output/physics/threshold_sensitivity.json
- figures/nat_commun/FigED_threshold_sensitivity.{pdf,png}
"""
from __future__ import annotations

import json
from pathlib import Path

import cartopy.crs as ccrs
import cartopy.feature as cfeature
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import xarray as xr

REPO = Path(__file__).resolve().parents[1]
PHYS_DIR = REPO / "model_output" / "physics"
STATE_DIR = PHYS_DIR / "hindcast" / "state_2014"
OUT_JSON = PHYS_DIR / "threshold_sensitivity.json"
OUT_FIG_DIR = REPO / "figures" / "nat_commun"
OUT_FIG_DIR.mkdir(parents=True, exist_ok=True)

try:
    from scripts.figure_style import apply_nature_rcparams
    apply_nature_rcparams()
except Exception:
    pass

GCMS = ["GFDL-ESM4", "IPSL-CM6A-LR", "MPI-ESM1-2-HR", "MRI-ESM2-0", "UKESM1-0-LL"]
TOTAL_AQUITARD_ELIGIBLE = 10857   # paper-text constant from make_narrative_fig1.py:79
THRESHOLDS_MM = [0.05, 0.1, 0.5, 1.0, 5.0, 10.0]
BASELINE_MM = 0.1


def _load_delta_inel_per_gcm() -> dict[str, np.ndarray]:
    out = {}
    for gcm in GCMS:
        p = STATE_DIR / f"{gcm}.nc"
        if not p.exists():
            continue
        ds = xr.open_dataset(p)
        out[gcm] = ds["delta_inel"].values
        ds.close()
    return out


def _load_aquitard_eligible() -> np.ndarray:
    mask = np.zeros((360, 720), dtype=bool)
    for gcm in GCMS:
        p = STATE_DIR / f"{gcm}.nc"
        if not p.exists():
            continue
        ds = xr.open_dataset(p)
        di = ds["delta_inel"].values
        de = ds["delta_elas"].values
        ds.close()
        m = np.isfinite(di) & np.isfinite(de) & (
            (np.abs(di) > 1e-9) | (np.abs(de) > 1e-9)
        )
        mask = mask | m
    return mask


def _classify(per_gcm: dict[str, np.ndarray], threshold_m: float,
              eligible: np.ndarray) -> np.ndarray:
    union = np.zeros(eligible.shape, dtype=bool)
    for di in per_gcm.values():
        union = union | (di > threshold_m)
    return (union & eligible).astype(np.uint8)


def main() -> None:
    print("=== Threshold-sensitivity sweep on the headline breach criterion ===")
    per_gcm = _load_delta_inel_per_gcm()
    eligible = _load_aquitard_eligible()
    n_elig = int(eligible.sum())
    print(f"  aquitard-eligible cells (union of GCMs): {n_elig:,}")
    print(f"  using denominator = {TOTAL_AQUITARD_ELIGIBLE:,} (manuscript constant)")

    results = []
    for thr_mm in THRESHOLDS_MM:
        thr_m = thr_mm * 1e-3
        binary = _classify(per_gcm, thr_m, eligible)
        n_b = int(binary.sum())
        frac = n_b / TOTAL_AQUITARD_ELIGIBLE
        results.append(dict(
            threshold_mm=thr_mm,
            n_breached=n_b,
            fraction_breached=frac,
        ))
        print(f"  threshold={thr_mm:5.2f} mm  -> {n_b:5d} breached  "
              f"({100*frac:5.1f}%)")

    n_base = int(_classify(per_gcm, BASELINE_MM * 1e-3, eligible).sum())
    frac_base = n_base / TOTAL_AQUITARD_ELIGIBLE

    # ---- Figure: single-panel bar chart.  The map of breached cells under
    # the baseline criterion is already shown in main Fig 1c (Headline
    # synthesis); a redundant world-map version added no information, so
    # we report only the threshold sensitivity here. ----
    fig, ax_bar = plt.subplots(figsize=(6.4, 4.0))
    thrs = np.array([r["threshold_mm"] for r in results])
    fracs = np.array([100 * r["fraction_breached"] for r in results])
    n_breaches = [r["n_breached"] for r in results]
    bar_y = np.arange(len(thrs))
    colors = ["#9e2a2b" if abs(t - BASELINE_MM) < 1e-9 else "#d9a56d"
              for t in thrs]
    ax_bar.barh(bar_y, fracs, color=colors, edgecolor="#333", linewidth=0.4)
    for i, (n, f) in enumerate(zip(n_breaches, fracs)):
        ax_bar.text(
            f + 1.0, i, f"{f:.0f}%  ({n:,})",
            va="center", ha="left", fontsize=7.5,
        )
    ax_bar.set_yticks(bar_y)
    ax_bar.set_yticklabels([f"{t:g} mm" for t in thrs], fontsize=8.5)
    ax_bar.set_xlabel("Breach fraction (% of aquitard-eligible cells)", fontsize=9)
    ax_bar.set_ylabel("Cumulative-inelastic-compaction threshold", fontsize=9)
    ax_bar.set_xlim(0, 100)
    ax_bar.tick_params(axis="x", labelsize=8)
    for spine in ("top", "right"):
        ax_bar.spines[spine].set_visible(False)
    fig.tight_layout()

    summary = dict(
        baseline_threshold_mm=BASELINE_MM,
        baseline_n_breached=n_base,
        baseline_fraction=frac_base,
        denominator_reference=TOTAL_AQUITARD_ELIGIBLE,
        n_aquitard_eligible_union=n_elig,
        thresholds_mm=THRESHOLDS_MM,
        sensitivity=results,
    )
    OUT_JSON.write_text(json.dumps(summary, indent=2))
    print(f"  wrote {OUT_JSON.relative_to(REPO)}")

    for ext in ("pdf", "png"):
        out = OUT_FIG_DIR / f"FigED_threshold_sensitivity.{ext}"
        fig.savefig(out, dpi=260 if ext == "png" else None, bbox_inches="tight")
        print(f"  wrote {out.relative_to(REPO)}")
    plt.close(fig)


if __name__ == "__main__":
    main()
