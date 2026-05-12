"""Cached data loaders for the Aquifer Compaction Dashboard.

Reads the existing model outputs once per session via Streamlit's
@st.cache_data and exposes them to the app tabs.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
import streamlit as st

REPO = Path(__file__).resolve().parents[1]
PHYSICS = REPO / "model_output" / "physics"
SECTORAL = REPO / "model_output" / "sectoral"
VWT = REPO / "model_output" / "virtual_water"
EMU = REPO / "model_output" / "emulator"


@st.cache_data
def load_breach_map(ssp: str = "ssp585") -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per-cell cumulative inelastic loss at 2100 (m) for the chosen SSP."""
    tif = PHYSICS / "ssp" / f"ensemble_cum_2100_{ssp}_regional.tif"
    if not tif.exists():
        tif = PHYSICS / "ssp" / f"ensemble_cum_2100_{ssp}.tif"
    with rasterio.open(tif) as src:
        arr = src.read(1).astype(np.float32)
        nd = src.nodata
    if nd is not None:
        arr = np.where(arr == nd, np.nan, arr)
    lat = np.linspace(89.75, -89.75, arr.shape[0])
    lon = np.linspace(-179.75, 179.75, arr.shape[1])
    return arr, lat, lon


@st.cache_data
def load_country_sector() -> pd.DataFrame:
    fn = SECTORAL / "country_sector_loss.csv"
    if fn.exists():
        return pd.read_csv(fn)
    return pd.DataFrame()


@st.cache_data
def load_virtual_water() -> pd.DataFrame:
    fn = VWT / "breach_attributable_flows.csv"
    if fn.exists():
        return pd.read_csv(fn)
    return pd.DataFrame()


@st.cache_data
def load_safe_budget() -> pd.DataFrame:
    fn = PHYSICS / "safe_budget" / "safe_budget_country.csv"
    if fn.exists():
        return pd.read_csv(fn)
    return pd.DataFrame()


@st.cache_data
def load_threshold_sensitivity() -> dict:
    fn = PHYSICS / "threshold_sensitivity.json"
    if fn.exists():
        return json.loads(fn.read_text())
    return {}


@st.cache_data
def load_emulator():
    """Load the trained XGBoost emulator (regression + classification)."""
    import xgboost as xgb
    reg_fn = EMU / "xgb_v1_regression.json"
    clf_fn = EMU / "xgb_v1_classification.json"
    cols_fn = EMU / "feature_columns.json"
    metrics_fn = EMU / "cv_metrics.json"
    if not reg_fn.exists():
        return None
    reg = xgb.XGBRegressor()
    reg.load_model(str(reg_fn))
    clf = xgb.XGBClassifier()
    clf.load_model(str(clf_fn))
    cols = json.loads(cols_fn.read_text())
    metrics = json.loads(metrics_fn.read_text())
    return reg, clf, cols, metrics


@st.cache_data
def load_emulator_features() -> pd.DataFrame:
    fn = EMU / "training_dataset.parquet"
    if fn.exists():
        return pd.read_parquet(fn)
    return pd.DataFrame()
