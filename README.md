# aquifer-compaction

[![CI](https://github.com/bijanf/aquifer-compaction/actions/workflows/ci.yml/badge.svg)](https://github.com/bijanf/aquifer-compaction/actions/workflows/ci.yml)
[![Lint](https://github.com/bijanf/aquifer-compaction/actions/workflows/lint.yml/badge.svg)](https://github.com/bijanf/aquifer-compaction/actions/workflows/lint.yml)
[![Python](https://img.shields.io/badge/python-3.11%20%7C%203.12%20%7C%203.13-blue.svg)](https://github.com/bijanf/aquifer-compaction/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)
[![pre-commit](https://img.shields.io/badge/pre--commit-enabled-brightgreen?logo=pre-commit)](https://github.com/pre-commit/pre-commit)

Code for the study "Irreversible collapse of the world's aquitard systems demands urgent policy action" (Rostami et al.): a random-forest subsidence classifier and a one-dimensional consolidation model forced by global hydrological simulations.

## Requirements

See `environment.yml`.

## Input data

Inputs are not included. Set `MR_GWASSER_DATA` to the folder holding them (default `./data`) and `MR_GWASSER_OUT` to the folder for model outputs (default `./model_output`).

- ISIMIP3b groundwater storage, climate and population: https://data.isimip.org
- NEX-GDDP-CMIP6: https://registry.opendata.aws/nex-gddp-cmip6
- TerraClimate: https://www.climatologylab.org/terraclimate.html
- GRACE and GRACE-FO JPL mascons RL06.3: https://doi.org/10.5067/TEMSC-3JC634
- Predictor rasters and subsidence training data of Hasan et al. (2023): HydroShare, https://www.hydroshare.org
- Iran InSAR velocities (Haghighi and Motagh, 2024): https://doi.org/10.5281/zenodo.10815578
- Global Power Plant Database, GRanD dams and GHS-POP population: `scripts/fetch_infrastructure.sh`

## Running

1. Stage inputs: `scripts/isimip3b_stage_heads*.py`, `scripts/cmip6_*anomalies*`, `scripts/nex_gddp_stage_anomalies.py`, `scripts/refresh_terraclimate_2024.py`, `scripts/preprocess_coachella_insar.py`.
2. Aquitard properties: `scripts/lithology_extent_mask.py`, `scripts/build_aquitard_properties.py`.
3. Subsidence classifier and uncertainty: `scripts/global_storage_loss.py`, `scripts/global_uq_banded.py`, `scripts/uq_mapie_global.py`, `scripts/compute_rf_probability.py`.
4. Consolidation hindcast and projections: `scripts/physics_hindcast.py`, `scripts/physics_ssp_projection.py`, `scripts/cmip6_ssp_projection.py`.
5. Pumping pathways: `scripts/run_pumping_scenarios.py`, `scripts/pathway_*.py`.
6. Evaluation and sensitivity analyses: the remaining scripts in `scripts/`. They write to `data/analysis/`.
7. Figures, written to `figures/`: `scripts/plot_*.py`, `scripts/regen_feature_importance.py`, `scripts/uq_shap_analysis.py`, `scripts/explain_rf_surrogate.py`.

## Outputs

Summary outputs are in `data/` and, for the evaluation and sensitivity analyses, in `data/analysis/`. The analysis scripts read the globally calibrated rasters of step 4 under file names with the suffix `_global_alpha9`.

## Tests

Unit tests cover the consolidation model in `src/`. They run on each push, together with the style checks.

```bash
pip install numpy pytest ruff==0.15.8
pytest
ruff check . && ruff format --check .
```

## Licence

MIT, see `LICENSE`.
