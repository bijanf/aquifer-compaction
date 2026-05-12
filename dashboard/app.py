"""Aquifer Compaction Dashboard, Streamlit prototype.

A research-grade interactive visualisation of the headline maps and
ML-emulator-driven scenario sweeps.  Run locally:

    streamlit run dashboard/app.py

Three tabs:
  * Map: cumulative-loss raster overlaid on Folium with SSP toggle.
  * Country drill-down: sectoral and virtual-water exposure per country.
  * Scenario sweep: pumping-reduction slider that calls the trained
    XGBoost emulator and shows the resulting avoided-loss volume.

This is a prototype, not an operational service.  Real-time InSAR /
GRACE-FO ingest, push notifications and a hosted public URL are
roadmap items, not deliverables of this paper.
"""
from __future__ import annotations

import sys
from pathlib import Path

import folium
import numpy as np
import pandas as pd
import streamlit as st
from streamlit_folium import st_folium

sys.path.insert(0, str(Path(__file__).resolve().parent))
import loaders  # noqa: E402

st.set_page_config(
    page_title="Aquifer Compaction Dashboard",
    page_icon=None,
    layout="wide",
)

st.title("Aquifer Compaction Dashboard")
st.caption(
    "Research-grade prototype companion to *The hidden death of the world's aquifers*. "
    "All numbers are first-order order-of-magnitude estimates; consult the paper "
    "and code release for caveats."
)

tab_map, tab_country, tab_scenario = st.tabs(
    ["Map", "Country drill-down", "Scenario sweep"]
)

# ----- Tab: Map ------------------------------------------------------------
with tab_map:
    col_map, col_ctrl = st.columns([3, 1])
    with col_ctrl:
        ssp = st.radio(
            "SSP", ["ssp126", "ssp370", "ssp585"], index=2,
            help="Future-pathway forcing for the cumulative-2100 loss raster.",
        )
        thr = st.slider(
            "Display threshold (m of cumulative compaction)",
            0.001, 5.0, 0.01, 0.001,
            help=(
                "Cells with cumulative inelastic compaction below this "
                "threshold are not coloured."),
        )
    arr, lat, lon = loaders.load_breach_map(ssp)
    if np.isnan(arr).all():
        st.error(f"No data found for {ssp}. Run scripts/cascade_alpha_to_outputs.py.")
    else:
        with col_map:
            # Coarsen to a manageable folium overlay (block-mean by 4 -> 90 x 180).
            block = 4
            h = arr.shape[0] // block * block
            w = arr.shape[1] // block * block
            sub = arr[:h, :w].reshape(h // block, block, w // block, block)
            arr_c = np.nanmean(sub, axis=(1, 3))
            arr_c = np.where(arr_c >= thr, arr_c, np.nan)
            lat_c = lat[:h:block]
            lon_c = lon[:w:block]
            m = folium.Map(location=[20.0, 0.0], zoom_start=2,
                           tiles="cartodbpositron")
            # Quick colour mapping: log10 to 0-1.
            vmin, vmax = thr, max(np.nanmax(arr_c), thr * 10)
            log_v = np.log10(np.clip(arr_c, vmin, vmax))
            log_lo, log_hi = np.log10(vmin), np.log10(vmax)
            t = (log_v - log_lo) / (log_hi - log_lo)
            for i, la in enumerate(lat_c):
                for j, lo in enumerate(lon_c):
                    if np.isnan(t[i, j]):
                        continue
                    r = int(170 + 80 * t[i, j])
                    g = int(120 - 80 * t[i, j])
                    b = int(60 - 60 * t[i, j])
                    col = f"#{max(0,min(r,255)):02x}{max(0,min(g,255)):02x}{max(0,min(b,255)):02x}"
                    folium.Rectangle(
                        bounds=[[la - 1.0, lo - 1.0], [la + 1.0, lo + 1.0]],
                        color=None, fill=True, fill_color=col,
                        fill_opacity=0.55, weight=0,
                        popup=f"{arr_c[i,j]:.3f} m ({ssp})",
                    ).add_to(m)
            st_folium(m, height=560, width=None)
            st.caption(
                f"Cumulative inelastic compaction (m) at 2100 under {ssp}, "
                "regional-alpha-calibrated.  Rendering is coarsened to 2-deg "
                "blocks for interactive responsiveness; per-cell maps are in "
                "model_output/physics/ssp/."
            )

# ----- Tab: Country drill-down --------------------------------------------
with tab_country:
    df_sec = loaders.load_country_sector()
    df_vwt = loaders.load_virtual_water()
    df_sb = loaders.load_safe_budget()
    if df_sec.empty:
        st.error("Sectoral attribution missing. Run scripts/sectoral_attribution.py.")
    else:
        countries = sorted(df_sec["country"].tolist())
        c = st.selectbox("Country", countries,
                         index=countries.index("India") if "India" in countries else 0)
        row = df_sec[df_sec["country"] == c].iloc[0]
        col1, col2, col3 = st.columns(3)
        col1.metric("Cumulative loss (km3)", f"{row['total_km3']:.1f}")
        col2.metric("Irrigation share", f"{row['ag_share']*100:.0f}%")
        col3.metric("Cells in country", int(row["n_cells"]))
        st.subheader("Sectoral attribution (cumulative 1901-2014)")
        st.dataframe(
            pd.DataFrame({
                "sector": ["agriculture", "municipal", "industrial"],
                "km3": [row["irrigation_km3"], row["domestic_km3"],
                        row["industrial_km3"]],
            }),
            hide_index=True,
        )
        if not df_vwt.empty:
            sub_e = df_vwt[df_vwt["exporter"] == c]
            sub_i = df_vwt[df_vwt["importer"] == c]
            if not sub_e.empty:
                st.subheader("Top virtual-water-export flows")
                st.dataframe(
                    sub_e.head(10)[["importer", "flow_km3"]],
                    hide_index=True,
                )
            if not sub_i.empty:
                st.subheader("Top virtual-water-import flows")
                st.dataframe(
                    sub_i.head(10)[["exporter", "flow_km3"]],
                    hide_index=True,
                )
        if not df_sb.empty and c in df_sb["country"].values:
            st.subheader("Remaining safe pumping budget (unbreached cells)")
            sb = df_sb[df_sb["country"] == c].iloc[0]
            st.write(f"{sb['safe_pumping_km3_1sf']:.0f} km3 (one significant figure;"
                     f" range {sb['safe_pumping_km3_low']:.0f}-"
                     f"{sb['safe_pumping_km3_high']:.0f}).")

# ----- Tab: Scenario sweep -------------------------------------------------
with tab_scenario:
    emu = loaders.load_emulator()
    feats = loaders.load_emulator_features()
    if emu is None or feats.empty:
        st.warning(
            "Emulator not yet trained.  Run scripts/build_emulator_dataset.py "
            "and scripts/train_emulator.py first.")
    else:
        reg, clf, cols, metrics = emu
        spatial_R2 = metrics.get("spatial_cv", {}).get("mean_R2")
        gcm_R2 = metrics.get("gcm_holdout", {}).get("mean_R2")
        col1, col2 = st.columns(2)
        col1.metric("Spatial 5-fold R2", f"{spatial_R2:.3f}" if spatial_R2 else "n/a")
        col2.metric("One-GCM-out R2", f"{gcm_R2:.3f}" if gcm_R2 else "n/a")

        red = st.slider(
            "Pumping reduction (% per year, sustained from 2025)",
            0.0, 5.0, 2.0, 0.5,
            help=(
                "Multiplies the post-2014 head-decline trajectory by "
                "(1 - red/100)^(years from 2025).  This is a heuristic "
                "scaling on the head-feature columns; see paper Methods, "
                "*Surrogate emulator*, for the caveat."),
        )
        ssp_scope = st.selectbox(
            "Reference SSP", ["ssp126", "ssp370", "ssp585"], index=2,
        )
        sub = feats[feats["ssp"] == ssp_scope].copy()
        # Build a what-if feature matrix by attenuating the head-decline
        # signal d_inel_2014 and h_eff_2014 - h_pc_2014 column.  The
        # emulator was trained on the unperturbed columns; here we scale
        # them as an order-of-magnitude proxy, not a calibrated counter-
        # factual.
        scale = (1 - red / 100.0) ** 75  # 2025-2100, no time integral
        whatif = sub.copy()
        whatif["d_inel_2014"] = whatif["d_inel_2014"] * scale
        # One-hot rebuild.
        cat_oh = pd.get_dummies(whatif[["gcm", "ssp"]], drop_first=False)
        feature_set = pd.concat(
            [whatif[["lat", "lon", "sin_lat", "cos_lon", "sin_lon",
                     "b", "Sskv", "Sske", "tau_b", "alpha",
                     "h_eff_2014", "h_pc_2014", "d_inel_2014",
                     "d_elas_2014"]], cat_oh],
            axis=1)
        for col in cols:
            if col not in feature_set.columns:
                feature_set[col] = 0
        feature_set = feature_set[cols]
        pred = np.expm1(reg.predict(feature_set))
        baseline = sub["delta_inel_2100"].values
        avoided = (baseline - pred).clip(min=0).sum() / 1e3  # m -> arbitrary
        col1, col2, col3 = st.columns(3)
        col1.metric("Baseline cumulative compaction (sum m)",
                    f"{baseline.sum():.1f}")
        col2.metric("Emulator under-policy (sum m)",
                    f"{pred.sum():.1f}")
        col3.metric("Avoided fraction",
                    f"{(1 - pred.sum()/baseline.sum())*100:.0f}%")
        st.caption(
            "Avoided fraction is a first-order proxy from the emulator's "
            "head-feature attenuation.  The headline 64% avoidable number "
            "in the paper comes from the physics model's tau_response sweep, "
            "not the emulator; this slider is intended for fast scenario "
            "exploration, not for replacing the physics.")
