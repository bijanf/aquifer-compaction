"""Sensitivity of the calibrated hindcast to the present-day anchor (11.5, 17, 22 km3/yr) per
hydrological model: calibration factor, cumulative loss 1901-2014, period-mean rates, sea-level
equivalent and per-climate-model spread. Input: hindcast_annual_loss_km3.csv files.
Output: anchor_sensitivity.json."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

import common as c

ANCHORS = [11.5, 17.0, 22.0]
KM3_PER_MM_SLE = 361.8
PERIODS = {"1961-1990": (1961, 1990), "1991-2010": (1991, 2010), "2010-2014": (2010, 2014)}


def mean_rate(raw: pd.DataFrame, lo: int, hi: int) -> float:
    """Ensemble-mean raw rate over years lo..hi inclusive (km3/yr)."""
    s = raw[(raw.year >= lo) & (raw.year <= hi)]
    return float(s.groupby("gcm").raw_loss_km3_yr.mean().mean())


def one_model(ghm: str) -> dict:
    df = pd.read_csv(c.PHYS / c.HINDCAST_DIR[ghm] / "hindcast_annual_loss_km3.csv")
    raw_cum = float(df.groupby("gcm").raw_loss_km3_yr.sum().mean())
    raw_rate = mean_rate(df, 2010, 2014)
    per_gcm_raw = df[(df.year >= 2010) & (df.year <= 2014)].groupby("gcm").raw_loss_km3_yr.mean()
    out = dict(raw_cumulative_1901_2014_km3=raw_cum, raw_rate_2010_2014_km3_yr=raw_rate, anchors={})
    for a in ANCHORS:
        alpha = a / raw_rate
        pg = alpha * per_gcm_raw
        rates = {k: alpha * mean_rate(df, *v) for k, v in PERIODS.items()}
        out["anchors"][str(a)] = dict(
            alpha=alpha,
            cumulative_1901_2014_km3=alpha * raw_cum,
            mean_rate_km3_yr=rates,
            sea_level_mm_yr_2010_2014=rates["2010-2014"] / KM3_PER_MM_SLE,
            per_gcm_rate_2010_2014_km3_yr=pg.to_dict(),
            per_gcm_min=float(pg.min()),
            per_gcm_max=float(pg.max()),
            per_gcm_std=float(pg.std(ddof=1)),
            per_gcm_max_over_min=float(pg.max() / pg.min()),
        )
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=c.DEFAULT_OUT)
    args = ap.parse_args()
    res = {ghm: one_model(ghm) for ghm in ("watergap", "cwatm", "h08")}
    ratios = {}
    for a in ANCHORS:
        cum = {g: res[g]["anchors"][str(a)]["cumulative_1901_2014_km3"] for g in res}
        ratios[str(a)] = dict(
            cwatm_over_watergap=cum["cwatm"] / cum["watergap"],
            h08_over_watergap=cum["h08"] / cum["watergap"],
            h08_over_cwatm=cum["h08"] / cum["cwatm"],
        )
    res["cumulative_ratio_between_models"] = ratios
    c.write_json(args.out / "anchor_sensitivity.json", res)


if __name__ == "__main__":
    main()
