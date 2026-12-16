"""Shared helpers for the sensitivity tables: repository paths, stored
hindcast states, 0.5 degree cell areas and the aquitard-eligible area field.
The eligible-area field is computed once with aggregate_aquitard_to_halfdeg()
and cached as an .npz in the output folder."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import xarray as xr

sys.dont_write_bytecode = True
REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from config import OUTPUT_DIR  # noqa: E402

PHYS = OUTPUT_DIR / "physics"
DEFAULT_OUT = Path(__file__).resolve().parents[1] / "data" / "analysis"
GCMS = ["GFDL-ESM4", "IPSL-CM6A-LR", "MPI-ESM1-2-HR", "MRI-ESM2-0", "UKESM1-0-LL"]
HINDCAST_DIR = {"watergap": "hindcast", "cwatm": "hindcast_cwatm", "h08": "hindcast_h08"}
N_ELIGIBLE = 10857
EARTH_RADIUS = 6371008.8
LAT = np.linspace(89.75, -89.75, 360)
LON = np.linspace(-179.75, 179.75, 720)


def cell_area_m2() -> np.ndarray:
    """Total area of each 0.5 degree cell, shape (360, 720)."""
    edges = np.deg2rad(np.linspace(90.0, -90.0, 361))
    strip = 2 * np.pi * EARTH_RADIUS**2 * (np.sin(edges[:-1]) - np.sin(edges[1:]))
    return np.broadcast_to((strip / 720.0)[:, None], (360, 720)).astype(np.float64)


def eligible_area_m2(cache_dir: Path) -> np.ndarray:
    """Eligible aquitard area per cell (m^2); computed once, then cached."""
    cache = cache_dir / "eligible_area_halfdeg.npz"
    if cache.exists():
        return np.load(cache)["area_eligible_m2"].astype(np.float64)
    from scripts.physics_hindcast import aggregate_aquitard_to_halfdeg

    area = aggregate_aquitard_to_halfdeg()["area_eligible_m2"].astype(np.float64)
    cache_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache, area_eligible_m2=area)
    return area


def load_states(ghm: str, names=("delta_inel",)) -> dict[str, dict[str, np.ndarray]]:
    """Stored 2014 states per climate model; raw (alpha = 1) values."""
    out = {}
    for gcm in GCMS:
        with xr.open_dataset(PHYS / HINDCAST_DIR[ghm] / "state_2014" / f"{gcm}.nc") as ds:
            out[gcm] = {n: ds[n].values.astype(np.float64) for n in names}
    return out


def alpha_of(ghm: str) -> float:
    path = PHYS / HINDCAST_DIR[ghm] / "hindcast_ensemble_summary.json"
    return float(json.loads(path.read_text())["calibration_alpha"])


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=1, default=float))
