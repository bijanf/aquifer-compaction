"""Fraction of aquitard-eligible 0.5 degree cells crossing a compaction threshold by 2014
(cell count, total-area and eligible-area weights), agreement rules across climate models,
accounting through 2100 and a regional split. Inputs: stored 2014 states, tic_multi_ssp.nc.
Output: threshold_crossing.json."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import xarray as xr

import common as c
import response_time_sensitivity as rts

RAW_FLOOR_M = 1.0e-4
THRESHOLDS_MM = [0.45, 0.9, 2.0, 4.5, 9.0]


def weighted(mask: np.ndarray, elig: np.ndarray, a_tot: np.ndarray, a_elig: np.ndarray) -> dict:
    m = mask & elig
    return dict(
        n=int(m.sum()),
        count_fraction=float(m.sum() / elig.sum()),
        total_area_fraction=float(a_tot[m].sum() / a_tot[elig].sum()),
        eligible_area_fraction=float(a_elig[m].sum() / a_elig[elig].sum()),
    )


def region_label(lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
    """Rule-based boxes, first match wins (order listed in REGION_RULES)."""
    out = np.full(lat.shape, "Other", dtype=object)
    done = np.zeros(lat.shape, bool)
    for name, rule in REGION_RULES:
        m = rule(lat, lon) & ~done
        out[m] = name
        done |= m
    return out


REGION_RULES = [
    ("Antarctica", lambda la, lo: la < -60),
    ("North America", lambda la, lo: (lo <= -50) & ((la >= 13) | ((la >= 7) & (lo <= -77)))),
    ("South America", lambda la, lo: (lo >= -82) & (lo <= -34) & (la >= -56) & (la < 13)),
    ("Oceania", lambda la, lo: ((lo >= 110) & (la < -9)) | (lo >= 165)),
    ("Middle East", lambda la, lo: (lo >= 34.5) & (lo <= 63.5) & (la >= 12.5) & (la <= 42)),
    ("Africa", lambda la, lo: (lo >= -20) & (lo <= 52) & (la >= -36) & (la <= 37.5)),
    ("Europe", lambda la, lo: (lo >= -25) & (lo <= 40) & (la > 36)),
    ("South Asia", lambda la, lo: (lo >= 60) & (lo <= 93) & (la >= 5) & (la <= 38)),
    ("Southeast Asia", lambda la, lo: (lo >= 92) & (lo <= 141) & (la >= -10) & (la < 20)),
    ("East Asia", lambda la, lo: (lo >= 93) & (lo <= 150) & (la >= 20) & (la <= 55)),
    ("North and Central Asia", lambda la, lo: (lo >= 40) & (la > 36)),
]


REGION_BOXES = {
    "Antarctica": "lat < -60",
    "North America": "lon <= -50 and (lat >= 13 or (lat >= 7 and lon <= -77))",
    "South America": "lon -82..-34, lat -56..13",
    "Oceania": "(lon >= 110 and lat < -9) or lon >= 165",
    "Middle East": "lon 34.5..63.5, lat 12.5..42",
    "Africa": "lon -20..52, lat -36..37.5",
    "Europe": "lon -25..40, lat > 36",
    "South Asia": "lon 60..93, lat 5..38",
    "Southeast Asia": "lon 92..141, lat -10..20",
    "East Asia": "lon 93..150, lat 20..55",
    "North and Central Asia": "lon >= 40, lat > 36",
    "Other": "all remaining cells",
}


def region_counts(mask: np.ndarray, labels: np.ndarray) -> dict:
    names = [n for n, _ in REGION_RULES] + ["Other"]
    return {n: int((mask & (labels == n)).sum()) for n in names}


def crossing_by_threshold(ghm: str, elig, a_tot, a_elig) -> dict:
    states = c.load_states(ghm)
    raw = np.stack([s["delta_inel"] for s in states.values()])
    alpha = c.alpha_of(ghm)
    res = dict(
        alpha=alpha,
        baseline_raw_1e4_any_model=weighted((raw > RAW_FLOOR_M).any(0), elig, a_tot, a_elig),
    )
    res["thresholds_mm_calibrated"] = {
        str(t): weighted((alpha * raw > t * 1e-3).any(0), elig, a_tot, a_elig)
        for t in THRESHOLDS_MM
    }
    thr = 0.9e-3
    agree = {}
    n_models = (alpha * raw > thr).sum(0)
    for k in range(1, 6):
        agree[f">={k}_of_5"] = weighted(n_models >= k, elig, a_tot, a_elig)
    agree["ensemble_mean_state"] = weighted(alpha * raw.mean(0) > thr, elig, a_tot, a_elig)
    res["agreement_at_0.9mm_calibrated"] = agree
    return res


def tic_accounting(tic_path: Path, elig, a_tot, labels) -> dict:
    ds = xr.open_dataset(tic_path)
    out = {}
    for i, ssp in enumerate(ds["ssp"].values if "ssp" in ds.coords else range(ds.sizes["ssp"])):
        cat = ds["category"].isel(ssp=i).values
        n = int(elig.sum())
        d = {}
        for name, code in (
            ("crossed_by_2014", 0),
            ("crossing_2015_2100", 1),
            ("not_crossed_by_2100", 2),
        ):
            m = (cat == code) & elig
            d[name] = dict(
                n=int(m.sum()), percent=100.0 * m.sum() / n, regions=region_counts(m, labels)
            )
        d["crossed_by_2100_regions"] = region_counts(((cat == 0) | (cat == 1)) & elig, labels)
        d["category_counts_outside_eligible_mask"] = {
            str(k): int(((cat == k) & ~elig).sum()) for k in (0, 1, 2)
        }
        out[str(ssp)] = d
    ds.close()
    return out


def continuation_counts(
    ghm: str, aq: dict, valid: np.ndarray
) -> tuple[np.ndarray, np.ndarray, float]:
    """Number of climate models above 0.9 mm calibrated cumulative compaction at 2014 and at 2100
    (SSP3-7.0 business as usual continued from the rerun hindcast state), per eligible cell."""
    s_eff = rts._effective_storage_coef(aq)
    heads = [rts._load_head_series(g, s_eff, ghm=ghm)[:, valid] for g in rts.GCMS]
    h_pc = rts._ensemble_hpc([rts._load_head_series(g, s_eff, ghm=ghm) for g in rts.GCMS])[valid]
    params = tuple(
        aq[k][valid].astype(np.float64) for k in ("b", "Sskv", "Sske", "tau_b", "area_eligible_m2")
    )
    states, annual, traj = rts.run_hindcast(heads, h_pc, params)
    alpha = rts.TARGET_RATE_KM3_YR / float(annual[:, -5:].mean())
    thr = rts.THRESHOLD_MM * 1e-3 / alpha
    n14 = (traj[:, -1] > thr).sum(axis=0)
    n2100 = np.zeros_like(n14)
    for g, st in zip(rts.GCMS, states):
        ssp = rts._load_ssp_head_series(
            g, "ssp370", s_eff, ghm=ghm, hist_baseline=rts._historical_baseline(g, ghm)
        )[:, valid]
        end, _, _ = rts.run_series(rts.as_stored(st), ssp, params)
        n2100 += end.delta_inel > thr
    return n14, n2100, alpha


def continuation_accounting(out_dir: Path) -> dict:
    """Accounting to 2100 under one rule for both hydrological models; masks are cached for other scripts."""
    aq = rts.aggregate_aquitard_to_halfdeg()
    valid = np.isfinite(aq["b"]) & (aq["area_eligible_m2"] > 0)
    res = {
        "rule": "calibrated cumulative compaction above 0.9 mm in at least k of the five climate-model "
        "trajectories; SSP3-7.0 business as usual continued from the rerun 2014 state"
    }
    masks = {}
    for ghm in ("watergap", "cwatm"):
        n14, n2100, alpha = continuation_counts(ghm, aq, valid)
        n = int(valid.sum())
        res[ghm] = {"alpha": alpha, "n_eligible": n}
        for k in (1, 2):
            a, b = n14 >= k, n2100 >= k
            d = {
                "crossed_by_2014": int(a.sum()),
                "crossing_2015_2100": int((b & ~a).sum()),
                "not_crossed_by_2100": int((~b).sum()),
            }
            d.update({f"{key}_percent": 100.0 * v / n for key, v in list(d.items())})
            res[ghm][f"at_least_{k}_of_5"] = d
            full = np.zeros(valid.shape, bool)
            full[valid] = ~b
            masks[f"{ghm}_not_crossed_by_2100_k{k}"] = full
            full = np.zeros(valid.shape, bool)
            full[valid] = ~a
            masks[f"{ghm}_not_crossed_by_2014_k{k}"] = full
    np.savez_compressed(out_dir / "continuation_crossing_masks.npz", **masks)
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=c.DEFAULT_OUT)
    args = ap.parse_args()
    a_elig = c.eligible_area_m2(args.out)
    elig = a_elig > 0
    a_tot = c.cell_area_m2()
    lon2, lat2 = np.meshgrid(c.LON, c.LAT)
    labels = region_label(lat2, lon2)
    res = {
        "n_eligible": int(elig.sum()),
        "region_rules_order": [n for n, _ in REGION_RULES],
        "region_boxes": REGION_BOXES,
    }
    for ghm in ("watergap", "cwatm"):
        res[ghm] = crossing_by_threshold(ghm, elig, a_tot, a_elig)
    ws = c.load_states("watergap")
    res["baseline_crossed_by_2014_regions"] = region_counts(
        np.any([s["delta_inel"] > RAW_FLOOR_M for s in ws.values()], 0) & elig, labels
    )
    res["baseline_not_crossed_by_2014_regions"] = region_counts(
        ~np.any([s["delta_inel"] > RAW_FLOOR_M for s in ws.values()], 0) & elig, labels
    )
    res["tic_multi_ssp"] = tic_accounting(c.PHYS / "tic" / "tic_multi_ssp.nc", elig, a_tot, labels)
    res["tic_rule"] = (
        "2014: raw delta_inel > 1e-4 m in at least one of 5 WaterGAP2-2e climate models; "
        "2015-2100: median year over climate models, needs at least 3 models with new "
        "raw increment > 1e-4 m; historical cells override"
    )
    res["tic_multi_ssp_rule"] = res["tic_rule"]
    res["continuation_accounting_to_2100"] = continuation_accounting(args.out)
    c.write_json(args.out / "threshold_crossing.json", res)


if __name__ == "__main__":
    main()
