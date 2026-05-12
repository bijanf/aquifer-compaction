# Aquifer Compaction Dashboard

Streamlit prototype companion to *The hidden death of the world's aquifers*.

## What this is

A research-grade interactive visualisation that lets a reader:

1. Browse the global breach map under each SSP at user-controlled
   thresholds.
2. Drill down to per-country irrigation/domestic/industrial sectoral
   loss, virtual-water-export flows, and the remaining safe-pumping
   budget.
3. Run a pumping-reduction-scenario slider against the trained XGBoost
   emulator of the consolidation model (`scripts/train_emulator.py`,
   spatial 5-fold R^2 ~ 0.9; see `model_output/emulator/cv_metrics.json`)
   for fast what-if exploration.

## What this is **not**

- A real-time service.  No Sentinel-1 / NISAR / GRACE-FO ingest.
- A hosted public URL.  Run it locally.
- A replacement for the physics model.  All headline numbers in the
  paper come from the physics pipeline; the emulator is for scenario
  exploration only and is documented as such in Methods,
  *Surrogate emulator for scenario sweeps*.

These are roadmap items.  The paper deliverable is the prototype.

## Running it

```bash
conda activate gwasser
pip install streamlit folium streamlit-folium xgboost
streamlit run dashboard/app.py
```

Required inputs (run if missing):

```
scripts/cascade_alpha_to_outputs.py     # populates model_output/physics/ssp/
scripts/sectoral_attribution.py         # populates model_output/sectoral/
scripts/virtual_water_breach.py         # populates model_output/virtual_water/
scripts/build_emulator_dataset.py       # populates model_output/emulator/
scripts/train_emulator.py               # populates model_output/emulator/
```

## Code layout

- `app.py` — Streamlit entry point with three tabs.
- `loaders.py` — `@st.cache_data` readers for every source raster /
  CSV / model artefact used by the app.

## Acknowledging limits

The slider scaling in the Scenario tab is a *first-order proxy* on the
emulator's head-feature columns, not a calibrated counterfactual; it
should not be used to back out per-basin policy targets.  The physics
model's tau_response sweep (`scripts/cascade_alpha_to_outputs.py`)
remains the citation source for the paper's 64% avoidable-loss
headline.
