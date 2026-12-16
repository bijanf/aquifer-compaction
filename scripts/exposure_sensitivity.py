"""Exposure of population, power plants and reservoirs to modelled 2100 compaction.

Reproduces the stored exposure counts for each candidate 2 km raster, scales the
global-factor raster by a multiplier m, tabulates exposure by m and threshold,
measures concentration by country, basin box and loss rank, and repeats the
count at 0.5 degree for WaterGAP and CWatM. Writes JSON and CSV only.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

import exposure_lib as xl
from capacity_common import DEFAULT_OUT, cell_area_m2, eligible_area_halfdeg

BASE = "ensemble_cum_2100_ssp370_2km_global_alpha9.tif"
CANDIDATES = {
    "global_alpha9": BASE,
    "regional_polygon": "ensemble_cum_2100_ssp370_2km_regional.tif",
    "current_default_v17": "ensemble_cum_2100_ssp370_2km.tif",
    "alpha_field": "ensemble_cum_2100_ssp370_2km_alpha_field.tif",
}
HALF_WG = xl.PHYS_SSP / "ensemble_cum_2100_ssp370_global_alpha9.tif"
HALF_HIND = (
    xl.OUTPUT_DIR / "physics" / "hindcast" / "cumulative_loss_1901_2014_mean_global_alpha9.tif"
)
HALF_CW = xl.OUTPUT_DIR / "physics" / "ssp_cwatm" / "ensemble_cum_2100_ssp370.tif"
ALPHA_SSP, ALPHA_HIND = 3.5517012270039583, 9.014527714430017
MULTS = [0.1, 0.2, 0.3, 0.37, 0.5, 0.75, 1, 1.5, 2, 3]
EXTRA_MULTS = [0.519, 0.593, 0.947, 2.538]
THRS = [0.05, 0.1, 0.25, 0.5, 1.0]
BOXES = [
    ("Central Valley", -122.5, -118.5, 35, 40.5),
    ("High Plains", -104, -96, 32, 43),
    ("Indo-Gangetic", 70, 88, 24, 32),
    ("North China Plain", 113, 119, 34, 40),
    ("Iran Central", 48, 60, 29, 37),
    ("Arabian", 38, 50, 18, 30),
    ("Bengal Delta", 88, 92, 21, 25.5),
    ("Mexico Valley", -99.5, -98.7, 19, 20),
    ("Murray-Darling", 140, 152, -37, -25),
    ("Mekong delta", 104.5, 107, 8.5, 11.5),
    ("Nile Delta", 29.5, 32.5, 30, 31.6),
    ("Java", 106, 113, -8, -6),
    ("Po plain", 7.5, 12.5, 44.3, 45.8),
    ("Mesopotamia", 43, 48.5, 30, 35),
]


def assets(plants, dams, comp, transform):
    """Compaction at each plant and dam point."""
    pc = xl.sample(comp, transform, plants["longitude"], plants["latitude"])
    dc = xl.sample(comp, transform, dams["Pour_long"], dams["Pour_lat"])
    return pc, dc


def counts(comp_pl, comp_dm, cap, thr, m=1.0) -> dict:
    """Plants, capacity (MW) and dams with m times compaction at or above thr."""
    pe = np.isfinite(comp_pl) & (comp_pl.astype(np.float64) * m >= thr)
    de = np.isfinite(comp_dm) & (comp_dm.astype(np.float64) * m >= thr)
    return {
        "plants": int(pe.sum()),
        "capacity_mw": float(np.nansum(cap[pe])),
        "dams": int(de.sum()),
    }


def direct_pop(comp, pop, thr) -> tuple[float, int]:
    mask = comp >= thr
    return float(np.nansum(pop * mask)), int(mask.sum())


def pop_curve(comp, pop, floor=0.015):
    """Sorted compaction of populated-or-not cells above floor with cumulative population."""
    sel = np.isfinite(comp) & (comp >= floor)
    v = comp[sel].astype(np.float64)
    p = pop[sel].astype(np.float64)
    o = np.argsort(v)
    v, p = v[o], p[o]
    tail = np.concatenate([np.cumsum(p[::-1])[::-1], [0.0]])
    return v, tail


def pop_at(curve, thr, m) -> float:
    v, tail = curve
    return float(tail[np.searchsorted(v, thr / m, side="left")])


def reproduce(plants, dams, pop, cap, out) -> dict:
    stored = {}
    for tag, _f in (
        ("exposure_summary.json", "global_alpha9"),
        ("exposure_summary_alpha_field.json", "alpha_field"),
    ):
        stored[tag] = json.loads((xl.OUTPUT_DIR / "exposure" / tag).read_text())
    res = {
        "stored": {
            k: {
                x: v[x]
                for x in (
                    "population_exposed_millions",
                    "population_exposed_supp_millions",
                    "total_power_plants_exposed",
                    "total_exposed_capacity_mw",
                    "total_dams_reservoirs_exposed",
                    "exposure_cells_2km",
                    "exposure_cells_2km_supp",
                )
            }
            for k, v in stored.items()
        },
        "computed": {},
    }
    for name, fn in CANDIDATES.items():
        path = xl.PHYS_SSP / fn
        shape, tr, crs = xl.grid_of(path)
        comp = xl.read_masked(path)
        pc, dc = assets(plants, dams, comp, tr)
        row = {}
        for thr, key in ((0.5, "main"), (0.1, "supp")):
            p, n = direct_pop(comp, pop, thr)
            c = counts(pc, dc, cap, thr)
            row[key] = {"pop_millions": p / 1e6, "cells": n, **c}
        res["computed"][name] = row
        print(name, row, flush=True)
        del comp
    return res


def sensitivity(comp, pop, pc, dc, cap, world_pop) -> pd.DataFrame:
    curve = pop_curve(comp, pop)
    rows = []
    for m in MULTS + EXTRA_MULTS:
        for thr in THRS:
            c = counts(pc, dc, cap, thr, m)
            p = pop_at(curve, thr, m)
            rows.append(
                {
                    "m": m,
                    "threshold_m": thr,
                    "pop_millions": p / 1e6,
                    "pop_share_of_grid_pct": 100 * p / world_pop,
                    **c,
                }
            )
    return pd.DataFrame(rows)


def load_countries():
    import geopandas as gpd

    base = (
        Path.home()
        / ".cache"
        / "regionmask"
        / "natural_earth"
        / "v5.1.2"
        / "ne_50m_admin_0_countries"
    )
    return gpd.read_file(next(base.glob("*.shp")))[["ADMIN", "geometry"]]


def assign_countries(lon, lat) -> np.ndarray:
    import geopandas as gpd

    pts = gpd.GeoDataFrame(
        {"i": np.arange(lon.size)}, geometry=gpd.points_from_xy(lon, lat), crs="EPSG:4326"
    )
    ctry = load_countries()
    j = (
        gpd.sjoin(pts, ctry, how="left", predicate="within")
        .drop_duplicates("i")
        .set_index("i")["ADMIN"]
    )
    name = j.reindex(np.arange(lon.size)).to_numpy(dtype=object)
    miss = np.flatnonzero(pd.isna(name))
    if miss.size:
        near = (
            gpd.sjoin_nearest(pts.iloc[miss], ctry, how="left", max_distance=0.3)
            .drop_duplicates("i")
            .set_index("i")
        )
        name[near.index.to_numpy()] = near["ADMIN"].to_numpy()
    return name


def concentration(comp, pop, half, elig, thr=0.5) -> dict:
    r, c = np.nonzero((comp >= thr) & (pop > 0))
    w = pop[r, c].astype(np.float64)
    lon, lat = -180 + 0.02 * (c + 0.5), 90 - 0.02 * (r + 0.5)
    tot = w.sum()
    ctry = assign_countries(lon, lat)
    s = (
        pd.Series(w)
        .groupby(pd.Series(ctry).fillna("unassigned").to_numpy())
        .sum()
        .sort_values(ascending=False)
    )
    out = {
        "total_millions": tot / 1e6,
        "countries_top15": {k: [v / 1e6, 100 * v / tot] for k, v in s.head(15).items()},
        "unassigned_share_pct": 100 * float(s.get("unassigned", 0.0)) / tot,
    }
    out["basin_boxes"] = {}
    inside_any = np.zeros(lon.size, dtype=bool)
    for nm, x0, x1, y0, y1 in BOXES:
        k = (lon >= x0) & (lon <= x1) & (lat >= y0) & (lat <= y1)
        inside_any |= k
        out["basin_boxes"][nm] = [float(w[k].sum() / 1e6), float(100 * w[k].sum() / tot)]
    out["basin_boxes_outside_all_pct"] = float(100 * w[~inside_any].sum() / tot)
    vol = np.nan_to_num(half) * elig
    pos = np.flatnonzero(vol.ravel() > 0)
    order = pos[np.argsort(-vol.ravel()[pos])]
    cell = (r // xl.SCALE) * half.shape[1] + (c // xl.SCALE)
    out["loss_rank_concentration"] = {"n_cells_with_loss": int(pos.size)}
    for pct in (1, 5):
        top = order[: int(np.ceil(pos.size * pct / 100))]
        m = np.isin(cell, top)
        out["loss_rank_concentration"][f"top{pct}pct_cells"] = {
            "n_cells": int(top.size),
            "share_of_loss_volume_pct": float(100 * vol.ravel()[top].sum() / vol.sum()),
            "share_of_exposed_pop_pct": float(100 * w[m].sum() / tot),
            "share_of_exposed_2km_cells_pct": float(100 * m.mean()),
        }
    return out


def block_sum_pop(pop, n_rows) -> np.ndarray:
    s = xl.SCALE
    return pop[: n_rows * s].reshape(n_rows, s, -1, s).sum(axis=(1, 3), dtype=np.float64)


def coarse(field, pop05, frac, thr, m) -> tuple[float, np.ndarray]:
    ex = np.isfinite(field) & (field.astype(np.float64) * m >= thr)
    return float((pop05 * frac * ex).sum()), ex


def coarse_table(field, pop05, frac, past=None) -> list[dict]:
    rows = []
    for m in MULTS + EXTRA_MULTS:
        for thr in THRS:
            f = field if past is None else past + m * np.maximum(field - past, 0)
            p, ex = coarse(f, pop05, frac, thr, 1.0 if past is not None else m)
            rows.append(
                {
                    "m": m,
                    "threshold_m": thr,
                    "pop_millions": p / 1e6,
                    "exposed_cells": int(ex.sum()),
                }
            )
    return rows


def overlap(a, b, pop05, frac) -> dict:
    inter, union = a & b, a | b
    w = pop05 * frac
    return {
        "jaccard": float(inter.sum() / max(union.sum(), 1)),
        "cells_a": int(a.sum()),
        "cells_b": int(b.sum()),
        "cells_common": int(inter.sum()),
        "pop_a_millions": float(w[a].sum() / 1e6),
        "pop_b_millions": float(w[b].sum() / 1e6),
        "pop_common_millions": float(w[inter].sum() / 1e6),
        "common_share_of_a_pct": float(100 * w[inter].sum() / max(w[a].sum(), 1)),
        "common_share_of_b_pct": float(100 * w[inter].sum() / max(w[b].sum(), 1)),
        "pop_weighted_jaccard": float(w[inter].sum() / max(w[union].sum(), 1)),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    shape, tr, crs = xl.grid_of(xl.PHYS_SSP / BASE)
    print("population ...", flush=True)
    pop = xl.population_on_grid(shape, tr, crs)
    world = float(pop.sum(dtype=np.float64))
    plants, dams = xl.load_plants(), xl.load_dams()
    cap = plants["capacity_mw"].to_numpy(dtype=float)
    res = {"grid_population_millions": world / 1e6}
    res["reproduction"] = reproduce(plants, dams, pop, cap, out)
    comp = xl.read_masked(xl.PHYS_SSP / BASE)
    pc, dc = assets(plants, dams, comp, tr)
    table = sensitivity(comp, pop, pc, dc, cap, world)
    table.to_csv(out / "exposure_sensitivity_2km.csv", index=False)
    elig = eligible_area_halfdeg(DEFAULT_OUT)
    half = xl.read_masked(HALF_WG).astype(np.float64)
    res["concentration_m1_thr0.5"] = concentration(comp, pop, half, elig)
    n = shape[0] // xl.SCALE
    frac = np.clip(elig[:n] / cell_area_m2(0.5)[:n], 0, 1)
    pop05 = block_sum_pop(pop, n)
    wg = half[:n]
    hind = xl.read_masked(HALF_HIND).astype(np.float64)[:n]
    past = np.nan_to_num(hind) * ALPHA_SSP / ALPHA_HIND
    cw = xl.read_masked(HALF_CW).astype(np.float64)
    vol_wg, vol_cw = float(np.nansum(half * elig)), float(np.nansum(cw * elig))
    pd.DataFrame(coarse_table(wg, pop05, frac)).to_csv(
        out / "exposure_coarse_05deg_watergap.csv", index=False
    )
    pd.DataFrame(coarse_table(wg, pop05, frac, past=past)).to_csv(
        out / "exposure_coarse_05deg_watergap_future_only.csv", index=False
    )
    pd.DataFrame(coarse_table(cw[:n], pop05, frac)).to_csv(
        out / "exposure_coarse_05deg_cwatm.csv", index=False
    )
    res["volumes_eligible_area_km3"] = {"watergap_cum_to_2100": vol_wg, "cwatm_cum_to_2100": vol_cw}
    res["overlap_watergap_cwatm"] = {}
    for thr in (0.5, 0.1):
        _, a = coarse(wg, pop05, frac, thr, 1.0)
        _, b = coarse(cw[:n], pop05, frac, thr, 1.0)
        _, b2 = coarse(cw[:n], pop05, frac, thr, vol_wg / vol_cw)
        res["overlap_watergap_cwatm"][f"thr{thr}"] = {
            "as_stored": overlap(a, b, pop05, frac),
            "cwatm_scaled_to_watergap_volume": overlap(a, b2, pop05, frac),
            "scale_applied": vol_wg / vol_cw,
        }
    (out / "exposure_sensitivity.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2)[:6000])


if __name__ == "__main__":
    main()
