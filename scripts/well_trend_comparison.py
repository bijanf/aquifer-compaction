"""Compare observed groundwater-level trends with the forcing of the consolidation model.

Inputs : annual depth-to-water and water-level elevation compilations (config data cache,
         public_ggmn/), two global hydrological models (isimip3b heads), aquitard properties.
Outputs: well_trend_comparison.json, well_trend_comparison_cells.csv and
         well_trend_comparison_wells.csv.gz (per-well trends, used by well_classifier_check.py).
Usage  : python well_trend_comparison.py --out data/analysis
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from config import _CACHE  # noqa: E402

WELL_DIR = _CACHE / "public_ggmn"
DEFAULT_OUT = Path(__file__).resolve().parent.parent / "data" / "analysis"
WINDOWS = {"2000_2014": (2000, 2014), "1990_2014": (1990, 2014)}
GHMS = ["watergap", "cwatm"]
MIN_VALUES = 10
N_BOOT = 2000
SEED = 20240611
BOXES = {  # lon_min, lon_max, lat_min, lat_max
    "Central Valley": (-122.5, -118.5, 35.0, 40.5),
    "High Plains": (-104.0, -96.0, 32.0, 43.0),
    "Indo-Gangetic": (70.0, 88.0, 24.0, 32.0),
    "North China Plain": (113.0, 119.0, 34.0, 40.0),
    "Iran Central": (48.0, 60.0, 29.0, 37.0),
    "Arabian": (38.0, 50.0, 18.0, 30.0),
    "Bengal Delta": (88.0, 92.0, 21.0, 25.5),
    "Mexico Valley": (-99.5, -98.7, 19.0, 20.0),
    "Murray-Darling": (140.0, 152.0, -37.0, -25.0),
    "Mekong delta": (104.5, 107.0, 8.5, 11.5),
    "Nile Delta": (29.5, 32.5, 30.0, 31.6),
    "Java": (106.0, 113.0, -8.0, -6.0),
}


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def cell_index(lat, lon):
    """Row and column on the 0.5 degree grid (north to south, -180..180)."""
    row = np.clip(np.floor((90.0 - np.asarray(lat)) / 0.5).astype(int), 0, 359)
    col = np.clip(np.floor((np.asarray(lon) + 180.0) / 0.5).astype(int), 0, 719)
    return row, col


def cell_center(row, col):
    return 89.75 - 0.5 * np.asarray(row), -179.75 + 0.5 * np.asarray(col)


def in_box(lat, lon, box):
    lon0, lon1, lat0, lat1 = box
    return (lon >= lon0) & (lon <= lon1) & (lat >= lat0) & (lat <= lat1)


def jsonable(obj):
    if isinstance(obj, dict):
        return {str(k): jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [jsonable(v) for v in obj]
    if isinstance(obj, (np.floating, float)):
        return None if not np.isfinite(obj) else float(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    return obj


def load_wells() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Long tables of annual values: water-level change variable (m, up = rising)."""
    dep = pd.read_csv(WELL_DIR / "AnnualDepthToGroundwater.csv")
    ele = pd.read_csv(WELL_DIR / "AnnualGroundwaterElevation.csv")
    dep = dep.rename(columns={"StnID": "id", "Lat": "lat", "Lon": "lon", "IntegerYear": "year"})
    ele = ele.rename(columns={"StnID": "id", "Lat": "lat", "Lon": "lon", "IntegerYear": "year"})
    dep["level"] = -dep["DepthToWater_m"]
    ele["level"] = ele["GroundwaterElevation_masl"]
    dep["src"] = "depth"
    ele["src"] = "elevation"
    return dep[["id", "lat", "lon", "year", "level", "DepthToWater_m", "src"]], ele[
        ["id", "lat", "lon", "year", "level", "src"]
    ]


def combine_sources(dep: pd.DataFrame, ele: pd.DataFrame) -> pd.DataFrame:
    """Depth records for all depth stations plus elevation records of stations not in the depth file."""
    extra = ele[~ele["id"].isin(dep["id"].unique())].copy()
    extra["DepthToWater_m"] = np.nan
    return pd.concat([dep, extra], ignore_index=True)


def country_lookup():
    from cartopy.io import shapereader
    from shapely import STRtree

    recs = list(
        shapereader.Reader(
            shapereader.natural_earth("50m", "cultural", "admin_0_countries")
        ).records()
    )
    geoms = [r.geometry for r in recs]
    names = [r.attributes["ADMIN"] for r in recs]
    conts = [r.attributes["CONTINENT"] for r in recs]
    return STRtree(geoms), geoms, names, conts


def assign_country(lat, lon, lookup, max_dist=0.5):
    """Country and continent of each point; points offshore are matched to the nearest country within max_dist degrees."""
    from shapely import points

    tree, geoms, names, conts = lookup
    pts = points(np.asarray(lon), np.asarray(lat))
    idx = np.full(len(pts), -1)
    hit = tree.query(pts, predicate="within")
    idx[hit[0]] = hit[1]
    miss = np.where(idx < 0)[0]
    if len(miss):
        near, dist = tree.query_nearest(pts[miss], return_distance=True, all_matches=False)
        ok = dist < max_dist
        idx[miss[near[0][ok]]] = near[1][ok]
    ctry = np.array([names[i] if i >= 0 else "" for i in idx])
    cont = np.array([conts[i] if i >= 0 else "" for i in idx])
    return ctry, cont


def station_table(df: pd.DataFrame) -> pd.DataFrame:
    g = df.groupby("id")
    st = g.agg(
        lat=("lat", "first"),
        lon=("lon", "first"),
        n=("year", "size"),
        first=("year", "min"),
        last=("year", "max"),
        src=("src", "first"),
    )
    st["n_pre2015"] = (
        df[df["year"] <= 2014].groupby("id").size().reindex(st.index).fillna(0).astype(int)
    )
    st["n_2000_2014"] = (
        df[(df["year"] >= 2000) & (df["year"] <= 2014)]
        .groupby("id")
        .size()
        .reindex(st.index)
        .fillna(0)
        .astype(int)
    )
    return st


def inventory(dep, ele, lookup) -> dict:
    out = {}
    for name, d in (("depth_file", dep), ("elevation_file", ele)):
        st = station_table(d.assign(src=name))
        ctry, _ = assign_country(st["lat"].values, st["lon"].values, lookup)
        out[name] = dict(
            rows=int(len(d)),
            stations=int(len(st)),
            year_min=int(d["year"].min()),
            year_max=int(d["year"].max()),
            values_per_station_median=float(st["n"].median()),
            values_per_station_max=int(st["n"].max()),
            stations_ge10=int((st["n"] >= 10).sum()),
            stations_ge30=int((st["n"] >= 30).sum()),
            stations_ge50=int((st["n"] >= 50).sum()),
            duplicate_station_years=int(d.duplicated(["id", "year"]).sum()),
            countries_by_location=int(len(set(ctry) - {""})),
            share_of_values_2000_2014=float(((d["year"] >= 2000) & (d["year"] <= 2014)).mean()),
        )
    out["depth_file"]["depth_to_water_m_quantiles_1_50_99"] = [
        float(v) for v in dep["DepthToWater_m"].quantile([0.01, 0.5, 0.99])
    ]
    out["stations_in_both_files"] = int(len(set(dep["id"]) & set(ele["id"])))
    out["elevation_only_stations"] = int(len(set(ele["id"]) - set(dep["id"])))
    wells = pd.read_csv(WELL_DIR / "ggmn_wells.csv")
    out["ggmn_wells_csv"] = dict(
        rows=int(len(wells)),
        columns=list(wells.columns),
        countries=wells["country"].value_counts().to_dict(),
        aquifer_type_non_missing=int(wells["aquifer_type"].notna().sum()),
        year_of_drilling_non_missing=int(wells["year_of_drilling"].notna().sum()),
        groundwater_level_non_missing=int(wells["groundwater_level"].notna().sum()),
    )
    table = pd.read_excel(WELL_DIR / "Supplementary_Table_01.xlsx", header=None)
    names = table[0].dropna().astype(str)
    last = names[names.str.startswith("Vietnam")].index[0]
    out["supplementary_table_01_data_rows"] = int(len(names.loc[:last]))
    return out


def reproduce_count(dep, ele, lookup) -> dict:
    """Station counts under alternative readings of the published selection."""
    target = 4864
    rows = []
    for name, d in (
        ("depth_file", dep),
        ("elevation_file", ele),
        (
            "union",
            pd.concat(
                [dep[["id", "lat", "lon", "year"]], ele[["id", "lat", "lon", "year"]]]
            ).drop_duplicates(["id", "year"]),
        ),
    ):
        st = station_table(d.assign(src=name))
        win = (
            d[(d["year"] >= 2013) & (d["year"] <= 2019)]
            .groupby("id")
            .size()
            .reindex(st.index)
            .fillna(0)
        )
        rules = {
            "n_total>=50": st["n"] >= 50,
            "n_total>=50 & any value 2013-2019": (st["n"] >= 50) & (win >= 1),
            "n_total>=50 & first<=2013 & last>=2019": (st["n"] >= 50)
            & (st["first"] <= 2013)
            & (st["last"] >= 2019),
            "n_total>=50 & value in all 7 years 2013-2019": (st["n"] >= 50) & (win >= 7),
            "n_total>=50 & last>=2013": (st["n"] >= 50) & (st["last"] >= 2013),
            "n_in_2013-2019>=50": win >= 50,
            "n_total>=49": st["n"] >= 49,
            "n_total>=51": st["n"] >= 51,
            "n_pre2015>=50": st["n_pre2015"] >= 50,
        }
        for rule, m in rules.items():
            sel = st[m]
            ctry, _ = (
                assign_country(sel["lat"].values, sel["lon"].values, lookup)
                if len(sel)
                else ([], [])
            )
            rows.append(
                dict(
                    dataset=name,
                    rule=rule,
                    wells=int(len(sel)),
                    countries=int(len(set(ctry) - {""})),
                    diff_to_4864=int(len(sel) - target),
                )
            )
    rows.sort(key=lambda r: abs(r["diff_to_4864"]))
    return dict(target_wells=target, target_countries=64, readings=rows)


def window_trends(df: pd.DataFrame, y0: int, y1: int) -> pd.DataFrame:
    """OLS and Theil-Sen slope (m/yr) per station from annual values in [y0, y1]."""
    d = df[(df["year"] >= y0) & (df["year"] <= y1)].sort_values(["id", "year"])
    n = d.groupby("id")["year"].transform("size")
    d = d[n >= MIN_VALUES]
    # vectorised by record length
    sizes = d.groupby("id").size()
    out_ols, out_ts = {}, {}
    for n_val, ids_n in sizes.groupby(sizes).groups.items():
        sub = d[d["id"].isin(ids_n)]
        x = sub["year"].values.reshape(-1, n_val).astype(float)
        y = sub["level"].values.reshape(-1, n_val).astype(float)
        ids_arr = sub["id"].values.reshape(-1, n_val)[:, 0]
        xm, ym = x.mean(1, keepdims=True), y.mean(1, keepdims=True)
        ols = ((x - xm) * (y - ym)).sum(1) / ((x - xm) ** 2).sum(1)
        i, j = np.triu_indices(n_val, 1)
        ts = np.median((y[:, j] - y[:, i]) / (x[:, j] - x[:, i]), axis=1)
        for sid, a, b in zip(ids_arr, ols, ts):
            out_ols[sid], out_ts[sid] = a, b
    tr = pd.DataFrame({"ols": pd.Series(out_ols), "ts": pd.Series(out_ts)})
    tr["n_win"] = sizes.reindex(tr.index)
    tr.index.name = "id"
    return tr


def aquitard_fields(out: Path) -> tuple[np.ndarray, np.ndarray]:
    """Effective storage coefficient and eligible-area mask on the 0.5 degree grid (cached)."""
    cache = out / "well_trend_comparison_seff_cache.npz"
    if cache.exists():
        z = np.load(cache)
        return z["s_eff"], z["eligible"]
    from scripts.physics_hindcast import _effective_storage_coef, aggregate_aquitard_to_halfdeg

    aq = aggregate_aquitard_to_halfdeg()
    s_eff = _effective_storage_coef(aq)
    eligible = aq["area_eligible_m2"] > 0
    np.savez_compressed(cache, s_eff=s_eff, eligible=eligible)
    return s_eff, eligible


def model_head_ensemble(ghm: str, s_eff: np.ndarray) -> np.ndarray:
    """Ensemble-mean head-equivalent series (114, 360, 720), 1901-2014, in m."""
    from scripts.physics_hindcast import GCMS, _load_head_series

    total, count = None, None
    for gcm in GCMS:
        h = _load_head_series(gcm, s_eff, ghm)
        ok = np.isfinite(h)
        total = np.where(ok, h, 0.0) if total is None else total + np.where(ok, h, 0.0)
        count = ok.astype(np.int16) if count is None else count + ok
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(count > 0, total / np.maximum(count, 1), np.nan).astype(np.float32)


def grid_ols(series: np.ndarray, years: np.ndarray) -> np.ndarray:
    """Least-squares slope per grid cell of a (T, 360, 720) array against years."""
    ok = np.isfinite(series)
    x = years.astype(float)[:, None, None]
    n = ok.sum(0)
    xm = np.where(ok, x, 0).sum(0) / np.maximum(n, 1)
    ym = np.where(ok, series, 0).sum(0) / np.maximum(n, 1)
    sxx = np.where(ok, (x - xm) ** 2, 0).sum(0)
    sxy = np.where(ok, (x - xm) * (series - ym), 0).sum(0)
    with np.errstate(invalid="ignore", divide="ignore"):
        slope = sxy / sxx
    return np.where(n >= 10, slope, np.nan)


def model_fields(s_eff: np.ndarray) -> tuple[dict, dict]:
    """Per GHM window trends of head (m/yr) and storage (mm/yr) plus the head series."""
    trends, series = {}, {}
    years = np.arange(1901, 2015)
    for ghm in GHMS:
        log(f"model {ghm}")
        head = model_head_ensemble(ghm, s_eff)
        series[ghm] = head
        for w, (y0, y1) in WINDOWS.items():
            sel = (years >= y0) & (years <= y1)
            h_tr = grid_ols(head[sel], years[sel])
            trends[(ghm, w)] = dict(head=h_tr, storage=h_tr * s_eff * 1000.0)
    return trends, series


def agreement(obs: np.ndarray, mod: np.ndarray) -> dict:
    ok = np.isfinite(obs) & np.isfinite(mod) & (obs != 0) & (mod != 0)
    if ok.sum() < 3:
        return dict(n_sign=int(ok.sum()))
    o, m = obs[ok] > 0, mod[ok] > 0
    po = float((o == m).mean())
    pe = float(o.mean() * m.mean() + (1 - o.mean()) * (1 - m.mean()))
    kappa = (po - pe) / (1 - pe) if pe < 1 else np.nan
    return dict(
        n_sign=int(ok.sum()),
        agree=po,
        agree_chance=pe,
        kappa=kappa,
        obs_rising_share=float(o.mean()),
        model_rising_share=float(m.mean()),
    )


def spearman_boot(x: np.ndarray, y: np.ndarray, n_boot: int = N_BOOT, seed: int = SEED) -> dict:
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    if len(x) < 5:
        return dict(n=int(len(x)))
    rho = float(stats.spearmanr(x, y)[0])
    if n_boot == 0:
        return dict(n=int(len(x)), rho=rho)
    rng = np.random.default_rng(seed)
    draws = np.empty(n_boot)
    for b in range(n_boot):
        k = rng.integers(0, len(x), len(x))
        draws[b] = stats.spearmanr(x[k], y[k])[0]
    lo, hi = np.nanpercentile(draws, [2.5, 97.5])
    return dict(n=int(len(x)), rho=rho, ci95=[float(lo), float(hi)])


def ratio_stats(obs: np.ndarray, mod_head: np.ndarray) -> dict:
    ok = np.isfinite(obs) & np.isfinite(mod_head) & (obs < 0) & (mod_head < 0)
    if ok.sum() < 3:
        return dict(n=int(ok.sum()))
    r = mod_head[ok] / obs[ok]
    p10, p50, p90 = np.percentile(r, [10, 50, 90])
    return dict(n=int(ok.sum()), median=float(p50), p10=float(p10), p90=float(p90))


def compare(obs: np.ndarray, mod: dict, mask: np.ndarray, ci: bool = True) -> dict:
    """Sign agreement, rank correlation and amplitude ratio over the cells in mask."""
    o = np.where(mask, obs, np.nan)
    res = {"n_cells": int((np.isfinite(o)).sum())}
    for q in ("head", "storage"):
        m = np.where(mask, mod[q], np.nan)
        res[q] = dict(sign=agreement(o, m))
        res[q]["spearman"] = spearman_boot(o, m, n_boot=N_BOOT if ci else 0)
    res["ratio_model_head_to_observed_both_declining"] = ratio_stats(
        o, np.where(mask, mod["head"], np.nan)
    )
    return res


def cell_obs(wells: pd.DataFrame, col: str, min_wells: int) -> np.ndarray:
    """Median well trend per 0.5 degree cell (NaN with fewer than min_wells wells)."""
    grid = np.full((360, 720), np.nan)
    g = wells.groupby(["row", "col"])[col].agg(["median", "size"])
    g = g[g["size"] >= min_wells]
    grid[g.index.get_level_values(0), g.index.get_level_values(1)] = g["median"].values
    return grid


def cell_counts(wells: pd.DataFrame) -> np.ndarray:
    grid = np.zeros((360, 720), dtype=int)
    g = wells.groupby(["row", "col"]).size()
    grid[g.index.get_level_values(0), g.index.get_level_values(1)] = g.values
    return grid


def coverage(st: pd.DataFrame, eligible: np.ndarray) -> dict:
    """Coverage of stations with at least 10 annual values in 2000-2014."""
    w = st[st["n_2000_2014"] >= MIN_VALUES]
    cells = set(zip(w["row"], w["col"]))
    elig = [c for c in cells if eligible[c]]
    out = dict(
        wells=int(len(w)),
        countries=int(w["country"].replace("", np.nan).nunique()),
        cells=len(cells),
        cells_eligible=len(elig),
        eligible_cells_total=int(eligible.sum()),
        by_continent=w["continent"].value_counts().to_dict(),
        by_country_top15=w["country"].value_counts().head(15).to_dict(),
        by_source=w["src"].value_counts().to_dict(),
        wells_with_30_or_more_values_before_2015=int((w["n_pre2015"] >= 30).sum()),
        wells_in_dataset_with_30_or_more_values_before_2015=int((st["n_pre2015"] >= 30).sum()),
        record_start_hist=hist_years(w["first"]),
        record_end_hist=hist_years(w["last"]),
    )
    out["boxes"] = {}
    for name, box in BOXES.items():
        m = in_box(w["lat"], w["lon"], box)
        bc = set(zip(w.loc[m, "row"], w.loc[m, "col"]))
        out["boxes"][name] = dict(
            wells=int(m.sum()), cells=len(bc), cells_eligible=sum(1 for c in bc if eligible[c])
        )
    return out


def hist_years(s: pd.Series) -> dict:
    bins = list(range(1800, 2030, 10))
    c = pd.cut(s, bins=bins, right=False).value_counts().sort_index()
    return {f"{int(i.left)}-{int(i.right) - 1}": int(v) for i, v in c.items() if v > 0}


def trend_comparison(cells: dict, trends: dict, eligible: np.ndarray, lat_g, lon_g) -> dict:
    """All sign, rank and amplitude statistics, global, eligible, fast decline and per box."""
    out = {}
    for w in WINDOWS:
        for ghm in GHMS:
            mod = trends[(ghm, w)]
            for min_w in (1, 3, 10):
                for est in ("ts", "ols"):
                    obs = cells[(w, est, min_w)]
                    do_ci = (min_w == 3) or (est == "ts")
                    key = f"{w}|{ghm}|min_wells={min_w}|{est}"
                    fin = np.isfinite(obs)
                    subsets = {
                        "all": fin,
                        "eligible": fin & eligible,
                        "obs_decline_gt_0.1": fin & (obs < -0.1),
                        "eligible_obs_decline_gt_0.1": fin & eligible & (obs < -0.1),
                    }
                    out[key] = {
                        s: compare(
                            obs, mod, m, ci=do_ci and (est == "ts" or s in ("all", "eligible"))
                        )
                        for s, m in subsets.items()
                    }
                    if est == "ts" and min_w in (1, 3):
                        out[key]["boxes"] = {}
                        for name, box in BOXES.items():
                            bm = fin & in_box(lat_g, lon_g, box)
                            if bm.sum() >= 10:
                                res = compare(obs, mod, bm, ci=True)
                                res["n_cells_eligible"] = int((bm & eligible).sum())
                                out[key]["boxes"][name] = res
                            else:
                                out[key]["boxes"][name] = dict(n_cells=int(bm.sum()))
    return out


def depth_proxy(wells: pd.DataFrame, trends: dict, eligible: np.ndarray) -> dict:
    """Sign agreement and rank correlation for wells grouped by mean depth to water (2000-2014 trend wells)."""
    w = wells[np.isfinite(wells["mean_depth"])].copy()
    classes = {
        "<10 m": w["mean_depth"] < 10,
        "10-50 m": (w["mean_depth"] >= 10) & (w["mean_depth"] <= 50),
        ">50 m": w["mean_depth"] > 50,
    }
    out = {"n_wells_with_depth": int(len(w))}
    for cname, m in classes.items():
        sub = w[m]
        res = {"wells": int(len(sub)), "median_depth_m": float(sub["mean_depth"].median())}
        for ghm in GHMS:
            mod = trends[(ghm, "2000_2014")]["head"]
            mv = mod[sub["row"].values, sub["col"].values]
            res[ghm] = dict(
                well_level=dict(
                    sign=agreement(sub["ts"].values, mv),
                    spearman=dict(
                        n=int(np.isfinite(mv).sum()),
                        rho=float(
                            stats.spearmanr(sub["ts"].values[np.isfinite(mv)], mv[np.isfinite(mv)])[
                                0
                            ]
                        ),
                    ),
                )
            )
            for min_w in (1, 3):
                cell = cell_obs(sub, "ts", min_w)
                fin = np.isfinite(cell)
                res[ghm][f"cell_level_min_wells={min_w}"] = dict(
                    all=compare(cell, trends[(ghm, "2000_2014")], fin, ci=True),
                    eligible=compare(cell, trends[(ghm, "2000_2014")], fin & eligible, ci=True),
                )
        out[cname] = res
    return out


def observed_series(dep_long: pd.DataFrame) -> pd.DataFrame:
    """Per cell and year median anomaly (m) of stations with at least 30 values in 1950-2014."""
    d = dep_long[(dep_long["year"] >= 1950) & (dep_long["year"] <= 2014)]
    n = d.groupby("id")["year"].transform("size")
    d = d[n >= 30].copy()
    d["anom"] = d["level"] - d.groupby("id")["level"].transform("mean")
    d["row"], d["col"] = cell_index(d["lat"].values, d["lon"].values)
    nw = d.groupby(["row", "col"])["id"].nunique().rename("n_wells")
    g = d.groupby(["row", "col", "year"])["anom"].agg(["median", "size"]).reset_index()
    g = g.merge(nw.reset_index(), on=["row", "col"])
    return g[g["size"] >= np.ceil(g["n_wells"] / 2.0)]


def record_stats(years: np.ndarray, vals: np.ndarray) -> tuple[float, float]:
    """Year of lowest level and first year below the minimum of the first ten years."""
    lowest = float(years[int(np.argmin(vals))])
    ref = vals[:10].min()
    later = np.where(vals[10:] < ref)[0]
    return lowest, (float(years[10 + later[0]]) if len(later) else np.nan)


def timing(obs: pd.DataFrame, series: dict, eligible: np.ndarray) -> tuple[dict, pd.DataFrame]:
    """Timing of lowest level and first new low: observation versus modelled ensemble mean."""
    rows = []
    for (r, c), g in obs.groupby(["row", "col"]):
        if len(g) < 20:
            continue
        g = g.sort_values("year")
        yrs, ov = g["year"].values, g["median"].values
        rec = dict(
            row=r,
            col=c,
            n_wells=int(g["n_wells"].iloc[0]),
            n_years=len(g),
            obs_lowest=record_stats(yrs, ov)[0],
            obs_first_low=record_stats(yrs, ov)[1],
        )
        for ghm in GHMS:
            mv = series[ghm][yrs - 1901, r, c]
            if not np.all(np.isfinite(mv)):
                rec[f"{ghm}_lowest"], rec[f"{ghm}_first_low"] = np.nan, np.nan
                continue
            rec[f"{ghm}_lowest"], rec[f"{ghm}_first_low"] = record_stats(yrs, mv)
        rows.append(rec)
    t = pd.DataFrame(rows)
    t["lat"], t["lon"] = cell_center(t["row"], t["col"])
    t["eligible"] = eligible[t["row"].values, t["col"].values]
    out = dict(
        cells=int(len(t)),
        cells_eligible=int(t["eligible"].sum()),
        obs_lowest_in_last_5_years_share=float((t["obs_lowest"] >= 2010).mean()),
    )
    rng = np.random.default_rng(SEED)
    for ghm in GHMS:
        res = {}
        for stat in ("lowest", "first_low"):
            d = t[f"{ghm}_{stat}"] - t[f"obs_{stat}"]
            ok = d.notna()
            both = t.loc[ok]
            shuffled = [
                (
                    np.abs(
                        rng.permutation(both[f"{ghm}_{stat}"].values) - both[f"obs_{stat}"].values
                    )
                    <= 10
                ).mean()
                for _ in range(500)
            ]
            res[stat] = dict(
                n_cells=int(ok.sum()),
                n_cells_eligible=int((ok & t["eligible"]).sum()),
                median_diff=float(d[ok].median()),
                q25=float(d[ok].quantile(0.25)),
                q75=float(d[ok].quantile(0.75)),
                share_within_10yr=float((d[ok].abs() <= 10).mean()),
                share_within_10yr_cells_shuffled_mean=float(np.mean(shuffled)),
                model_lowest_median_year=float(both[f"{ghm}_{stat}"].median()),
                obs_median_year=float(both[f"obs_{stat}"].median()),
                n_eligible_share_within_10yr=float((d[ok & t["eligible"]].abs() <= 10).mean())
                if (ok & t["eligible"]).sum()
                else None,
            )
        out[ghm] = res
    lat, lon = t["lat"].values, t["lon"].values
    out["boxes"] = {}
    for name, box in BOXES.items():
        sub = t[in_box(lat, lon, box)]
        rec = dict(cells=int(len(sub)), cells_eligible=int(sub["eligible"].sum()))
        if len(sub):
            for stat in ("lowest", "first_low"):
                rec[f"obs_{stat}_median"] = float(sub[f"obs_{stat}"].median())
                for ghm in GHMS:
                    rec[f"{ghm}_{stat}_median"] = float(sub[f"{ghm}_{stat}"].median())
                    rec[f"{ghm}_{stat}_diff_median"] = float(
                        (sub[f"{ghm}_{stat}"] - sub[f"obs_{stat}"]).median()
                    )
        out["boxes"][name] = rec
    return out, t


def timing_nulls(obs: pd.DataFrame, series: dict, eligible: np.ndarray, n_perm: int = 200) -> dict:
    """Window-preserving nulls for the timing statistics.

    Each observed cell keeps its own observed year mask. The model series is replaced by
    (a) the series of a random other cell, (b) a random other cell in the same 5 degree box,
    (c) its own series with the values permuted in time within the mask.
    """
    cells = []
    for (r, c), g in obs.groupby(["row", "col"]):
        if len(g) >= 20:
            g = g.sort_values("year")
            cells.append((r, c, g["year"].values - 1901, g["median"].values))
    rc = np.array([(r, c) for r, c, _, _ in cells])
    elig = eligible[rc[:, 0], rc[:, 1]]
    box = (rc[:, 0] // 10) * 1000 + rc[:, 1] // 10
    obs_stats = np.array([record_stats(i + 1901, v) for _, _, i, v in cells])
    first_after = np.array([(record_stats(i + 1901, v)[1] - (i[0] + 1901)) for _, _, i, v in cells])
    out = dict(
        cells=len(cells),
        obs_first_low_years_after_record_start=dict(
            n=int(np.isfinite(first_after).sum()),
            median=float(np.nanmedian(first_after)),
            q25=float(np.nanpercentile(first_after, 25)),
            q75=float(np.nanpercentile(first_after, 75)),
        ),
        definition="model sampled only on the observed years of the cell; first new low = first valid "
        "year after the first 10 valid years with a value below the minimum of those 10",
    )
    rng = np.random.default_rng(SEED)

    def metrics(model_stats: np.ndarray, mask: np.ndarray) -> dict:
        res = {}
        for k, name in enumerate(("lowest", "first_low")):
            d = (model_stats[:, k] - obs_stats[:, k])[mask]
            d = d[np.isfinite(d)]
            res[name] = (float((np.abs(d) <= 10).mean()), float(np.median(np.abs(d))))
        return res

    for ghm in GHMS:
        full = np.array([series[ghm][:, r, c] for r, c, _, _ in cells])
        good = np.isfinite(full).all(1)

        def stats_for(source: np.ndarray) -> np.ndarray:
            return np.array(
                [
                    record_stats(i + 1901, source[k][i])
                    if np.isfinite(source[k][i]).all()
                    else (np.nan, np.nan)
                    for k, (_, _, i, _) in enumerate(cells)
                ]
            )

        subsets = {"all": np.ones(len(cells), bool), "eligible": elig}
        res = {"actual": {s: metrics(stats_for(full), m) for s, m in subsets.items()}}
        nulls = {
            "other_cell_anywhere": [],
            "other_cell_same_5deg_box": [],
            "time_shuffled_own_series": [],
        }
        idx_good = np.where(good)[0]
        for _ in range(n_perm):
            j = rng.choice(idx_good, len(cells))
            nulls["other_cell_anywhere"].append(stats_for(full[j]))
            jb = np.array(
                [
                    rng.choice(cand)
                    if len(cand := idx_good[(box[idx_good] == box[k]) & (idx_good != k)])
                    else -1
                    for k in range(len(cells))
                ]
            )
            sb = stats_for(full[np.where(jb >= 0, jb, 0)])
            sb[jb < 0] = np.nan
            nulls["other_cell_same_5deg_box"].append(sb)
            shuffled = full.copy()
            for k, (_, _, i, _) in enumerate(cells):
                shuffled[k][i] = full[k][rng.permutation(i)]
            nulls["time_shuffled_own_series"].append(stats_for(shuffled))
        for name, runs in nulls.items():
            res[name] = {}
            for s, m in subsets.items():
                per = [metrics(st, m) for st in runs]
                res[name][s] = {
                    stat: dict(
                        within10_mean=float(np.mean([p[stat][0] for p in per])),
                        within10_range95=[
                            float(v) for v in np.percentile([p[stat][0] for p in per], [2.5, 97.5])
                        ],
                        median_abs_diff_mean=float(np.mean([p[stat][1] for p in per])),
                        median_abs_diff_range95=[
                            float(v) for v in np.percentile([p[stat][1] for p in per], [2.5, 97.5])
                        ],
                    )
                    for stat in ("lowest", "first_low")
                }
        out[ghm] = res
    return out


def write_cells(path: Path, cells: dict, trends: dict, eligible: np.ndarray, counts: dict) -> int:
    any_obs = np.zeros((360, 720), bool)
    for w in WINDOWS:
        any_obs |= np.isfinite(cells[(w, "ts", 1)])
    r, c = np.where(any_obs)
    lat, lon = cell_center(r, c)
    df = pd.DataFrame(dict(lat=lat, lon=lon, eligible=eligible[r, c].astype(int)))
    for w in WINDOWS:
        df[f"n_wells_{w}"] = counts[w][r, c]
        df[f"obs_trend_ts_{w}_m_yr"] = cells[(w, "ts", 1)][r, c]
        df[f"obs_trend_ols_{w}_m_yr"] = cells[(w, "ols", 1)][r, c]
        for ghm in GHMS:
            df[f"{ghm}_head_trend_{w}_m_yr"] = trends[(ghm, w)]["head"][r, c]
            df[f"{ghm}_storage_trend_{w}_mm_yr"] = trends[(ghm, w)]["storage"][r, c]
    df.round(5).to_csv(path, index=False)
    return len(df)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    result = {}
    dep, ele = load_wells()
    lookup = country_lookup()
    log("inventory and count reproduction")
    result["inventory"] = inventory(dep, ele, lookup)
    result["count_reproduction"] = reproduce_count(dep, ele, lookup)
    long = combine_sources(dep, ele)
    st = station_table(long)
    st["country"], st["continent"] = assign_country(st["lat"].values, st["lon"].values, lookup)
    st["row"], st["col"] = cell_index(st["lat"].values, st["lon"].values)
    s_eff, eligible = aquitard_fields(args.out)
    result["eligible_cells"] = int(eligible.sum())
    log("coverage")
    result["coverage"] = coverage(st, eligible)

    log("well trends")
    wells = {}
    for w, (y0, y1) in WINDOWS.items():
        tr = window_trends(long, y0, y1)
        wells[w] = st.join(tr, how="inner")
    depth_mean = (
        long[(long["year"] >= 2000) & (long["year"] <= 2014)].groupby("id")["DepthToWater_m"].mean()
    )
    for w in WINDOWS:
        wells[w]["mean_depth"] = depth_mean.reindex(wells[w].index).values
        result.setdefault("wells_with_trend", {})[w] = int(len(wells[w]))
    table = wells["2000_2014"].reset_index()[
        [
            "id",
            "lat",
            "lon",
            "row",
            "col",
            "src",
            "country",
            "continent",
            "n_win",
            "ols",
            "ts",
            "mean_depth",
        ]
    ]
    table.to_csv(args.out / "well_trend_comparison_wells.csv.gz", index=False)

    cells, counts = {}, {}
    for w in WINDOWS:
        counts[w] = cell_counts(wells[w])
        for est in ("ts", "ols"):
            for min_w in (1, 3, 10):
                cells[(w, est, min_w)] = cell_obs(wells[w], est, min_w)
    trends, series = model_fields(s_eff)
    lat_g = np.repeat(cell_center(np.arange(360), 0)[0][:, None], 720, axis=1)
    lon_g = np.repeat(cell_center(0, np.arange(720))[1][None, :], 360, axis=0)

    log("trend comparison")
    result["cell_counts"] = {
        f"{w}|min_wells={m}": int(np.isfinite(cells[(w, "ts", m)]).sum())
        for w in WINDOWS
        for m in (1, 3, 10)
    }
    result["cell_counts_eligible"] = {
        f"{w}|min_wells={m}": int((np.isfinite(cells[(w, "ts", m)]) & eligible).sum())
        for w in WINDOWS
        for m in (1, 3, 10)
    }
    result["trend_comparison"] = trend_comparison(cells, trends, eligible, lat_g, lon_g)
    result["observed_trend_distribution"] = {
        w: dict(
            wells=int(len(wells[w])),
            ts_median=float(wells[w]["ts"].median()),
            ts_quartiles=[float(v) for v in wells[w]["ts"].quantile([0.25, 0.75])],
            share_declining=float((wells[w]["ts"] < 0).mean()),
            share_decline_gt_0p1=float((wells[w]["ts"] < -0.1).mean()),
        )
        for w in WINDOWS
    }
    result["model_trend_summary"] = {
        f"{ghm}|{w}": dict(
            head_median_m_yr_eligible=float(np.nanmedian(trends[(ghm, w)]["head"][eligible])),
            storage_median_mm_yr_eligible=float(
                np.nanmedian(trends[(ghm, w)]["storage"][eligible])
            ),
            share_eligible_declining=float((trends[(ghm, w)]["head"][eligible] < 0).mean()),
        )
        for ghm in GHMS
        for w in WINDOWS
    }
    log("depth proxy")
    result["depth_proxy"] = depth_proxy(wells["2000_2014"], trends, eligible)
    log("timing")
    obs = observed_series(long)
    result["timing"], t = timing(obs, series, eligible)
    result["timing"]["nulls"] = timing_nulls(obs, series, eligible)
    t.to_csv(args.out / "well_trend_comparison_timing_cells.csv", index=False)
    n = write_cells(args.out / "well_trend_comparison_cells.csv", cells, trends, eligible, counts)
    result["cells_csv_rows"] = n
    result["runtime_s"] = round(time.time() - t0)
    (args.out / "well_trend_comparison.json").write_text(json.dumps(jsonable(result), indent=1))
    log("done")


if __name__ == "__main__":
    main()
