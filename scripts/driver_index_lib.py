"""Shared helpers for the driver-index weight-robustness analysis.

Rebuilds the four percentile-rank components of the composite index on the
2 km land grid, defines weighting variants, regions and basins, and provides
group statistics. Rank construction follows scripts/compute_icwhi_p.py.
"""

from __future__ import annotations

import gc
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from config import OUTPUT_DIR, PREDICTORS_DIR  # noqa: E402, F401
from scripts.compute_icwhi_p import PREDICTORS, _load_masked  # noqa: E402

RES = 0.02
HOT = 0.75
NAMES = ["net_abstraction", "aridity_inverted", "irrigated_density", "river_distance"]

REGIONS = [
    ("North America", -170, -50, 7, 75),
    ("South America", -82, -34, -56, 13),
    ("Europe", -11, 40, 36, 71),
    ("Africa", -18, 52, -35, 37),
    ("Middle East", 25, 63, 12, 42),
    ("South Asia", 60, 93, 5, 37),
    ("Southeast Asia", 92, 141, -11, 28),
    ("East Asia", 100, 146, 20, 54),
    ("North and Central Asia", 40, 180, 37, 78),
    ("Oceania", 110, 180, -47, -10),
]
BASINS = [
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


def gini_weights():
    g = np.array([p[1] for p in PREDICTORS], dtype=np.float64)
    return g / g.sum()


def build_components(cache):
    """Compute land mask and the four risk-oriented rank components; save them."""
    cache.mkdir(parents=True, exist_ok=True)
    land = None
    for fn, _, _ in PREDICTORS:
        a, _ = _load_masked(Path(PREDICTORS_DIR) / fn)
        m = np.isfinite(a)
        land = m if land is None else (land & m)
        del a
        gc.collect()
    rows, cols = np.nonzero(land)
    np.save(cache / "rows.npy", rows.astype(np.uint16))
    np.save(cache / "cols.npy", cols.astype(np.uint16))
    del rows, cols
    comps = []
    for fn, _, inv in PREDICTORS:
        a, _ = _load_masked(Path(PREDICTORS_DIR) / fn)
        v = a[land]
        del a
        order = np.argsort(v, kind="stable")
        r = np.empty(v.size, dtype=np.float64)
        r[order] = np.arange(1, v.size + 1)
        p = ((r - 0.5) / v.size).astype(np.float32)
        del v, order, r
        comps.append((1.0 - p) if inv else p)
        gc.collect()
    np.save(cache / "components.npy", np.stack(comps).astype(np.float32))


def load_components(cache):
    comps = np.load(cache / "components.npy")
    rows = np.load(cache / "rows.npy")
    cols = np.load(cache / "cols.npy")
    return comps, rows, cols


def combine(comps, weights, river_sign=1):
    """Weighted sum of components in the project's accumulation order."""
    out = np.zeros(comps.shape[1], dtype=np.float32)
    for k, w in enumerate(weights):
        if w == 0:
            continue
        x = comps[k]
        if k == 3 and river_sign < 0:
            x = 1.0 - x
        out += np.float32(w) * x
    return out


def variant_weights():
    """Named deterministic weighting variants as (weights, river_sign)."""
    gw = gini_weights()
    v = {"baseline": (gw, 1), "equal_weights": (np.full(4, 0.25), 1), "river_inverted": (gw, -1)}
    for k, n in enumerate(NAMES):
        w = gw.copy()
        w[k] = 0.0
        v["drop_" + n] = (w / w.sum(), 1)
    return v


def cell_lonlat(rows, cols, res=RES, top=90.0):
    lon = (-180.0 + (cols.astype(np.float32) + 0.5) * res).astype(np.float32)
    lat = (top - (rows.astype(np.float32) + 0.5) * res).astype(np.float32)
    return lon, lat


def region_labels(lon, lat):
    """First-match region label per cell; the last label is 'Other'."""
    lab = np.full(lon.size, len(REGIONS), dtype=np.int8)
    free = np.ones(lon.size, dtype=bool)
    for i, (_, x0, x1, y0, y1) in enumerate(REGIONS):
        m = free & (lon >= x0) & (lon <= x1) & (lat >= y0) & (lat <= y1)
        lab[m] = i
        free &= ~m
    return lab


class Groups:
    """Cell-to-group membership (cells may belong to several groups)."""

    def __init__(self, names, idx, grp):
        self.names, self.idx, self.grp = names, idx, grp
        self.n = len(names)

    def sums(self, vec, valid):
        w = np.where(valid[self.idx], vec[self.idx], 0.0).astype(np.float64)
        s = np.bincount(self.grp, weights=w, minlength=self.n)
        c = np.bincount(self.grp, weights=valid[self.idx].astype(np.float64), minlength=self.n)
        return s, c

    def stats(self, vec, hot, valid):
        s, c = self.sums(vec, valid)
        h, _ = self.sums(hot.astype(np.float32), valid)
        with np.errstate(invalid="ignore", divide="ignore"):
            return s / c, h / c, h, c


def basin_groups(lon, lat):
    idx, grp = [], []
    for i, (_, x0, x1, y0, y1) in enumerate(BASINS):
        j = np.flatnonzero((lon >= x0) & (lon <= x1) & (lat >= y0) & (lat <= y1))
        idx.append(j)
        grp.append(np.full(j.size, i, dtype=np.int16))
    return Groups([b[0] for b in BASINS], np.concatenate(idx), np.concatenate(grp))


def region_groups(lab):
    names = [r[0] for r in REGIONS] + ["Other"]
    return Groups(names, np.arange(lab.size), lab.astype(np.int16))


def ranks_desc(v):
    from scipy.stats import rankdata

    return rankdata(-np.asarray(v, dtype=np.float64), method="min")
