"""Pumping-pathway volumes per hydrological model (business-as-usual total, cumulative, avoided
volume and share for each pathway and response time), per-climate-model range, and a main-effect
variance partition. Input: stored pathway summary (--pathways). Output: pathway_volumes.json."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

import common as c

PATHWAYS = {"slow_1pct": "slow", "fast_2pct": "fast", "halt": "halt"}
TAUS = [5, 10, 20, 50, 100]


def main_effects(arr: np.ndarray) -> dict:
    """Main-effect sums of squares as fractions of the total for a full
    factorial array with axes (model, climate model, tau), one value per cell."""
    grand = arr.mean()
    total = ((arr - grand) ** 2).sum()
    out = {}
    for ax, name in enumerate(("hydrological_model", "climate_model", "response_time")):
        other = tuple(i for i in range(3) if i != ax)
        means = arr.mean(axis=other)
        out[name] = float((arr.size / arr.shape[ax]) * ((means - grand) ** 2).sum() / total)
    out["interactions_and_residual"] = 1.0 - sum(out.values())
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=c.DEFAULT_OUT)
    ap.add_argument("--pathways", type=Path, required=True, help="pathway summary JSON")
    args = ap.parse_args()
    data = json.loads(args.pathways.read_text())
    models = ["watergap", "cwatm"]
    res = {
        "calibration": "absolute volumes use alpha_pathway = 17 km3/yr divided by the ensemble-mean raw "
        "BAU loss of 2015 (not the hindcast calibration factor)"
    }
    for m in models:
        p = data[m]["pathways"]
        bau = p["bau_cum_2025_2100_km3"]
        res[m] = dict(alpha_pathway=p["alpha_pathway"], bau_cum_2025_2100_km3=bau, tables={})
        for label, key in PATHWAYS.items():
            rows = {}
            for tau in TAUS:
                d = p[f"tau{tau}"][key]
                per = [100.0 - x for x in d["per_gcm_remaining_pct"]]
                rows[str(tau)] = dict(
                    cum_km3=d["cum_km3"],
                    avoided_km3=bau - d["cum_km3"],
                    avoided_share_pct=d["avoided_pct"],
                    remaining_share_pct=d["remaining_pct"],
                    per_gcm_avoided_pct=per,
                    per_gcm_avoided_min=min(per),
                    per_gcm_avoided_max=max(per),
                )
            res[m]["tables"][label] = rows
    cube = {}
    for label, key, field in (
        ("fast_2pct_avoided_share", "fast", "avoided"),
        ("halt_remaining_share", "halt", "remaining"),
    ):
        arr = np.zeros((2, 5, len(TAUS)))
        for i, m in enumerate(models):
            for k, tau in enumerate(TAUS):
                d = data[m]["pathways"][f"tau{tau}"][key]
                rem = np.array(d["per_gcm_remaining_pct"])
                arr[i, :, k] = (100.0 - rem) if field == "avoided" else rem
        cube[label] = main_effects(arr)
    res["variance_partition"] = dict(
        method=(
            "Full factorial of 2 hydrological models x 5 climate models x 5 response times (per-climate-model "
            "percentages); each main effect is n_cells/n_levels times the sum of squared deviations of level "
            "means from the grand mean, divided by the total sum of squares."
        ),
        results=cube,
    )
    c.write_json(args.out / "pathway_volumes.json", res)


if __name__ == "__main__":
    main()
