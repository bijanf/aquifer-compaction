"""Paths for the pipeline. The data root is $MR_GWASSER_DATA (default ./data) and the
output root is $MR_GWASSER_OUT (default ./model_output).
"""

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent
_CACHE = Path(os.environ.get("MR_GWASSER_DATA", REPO_ROOT / "data")).expanduser()

PREDICTORS_DIR = _CACHE / "Predictors_full"
PREDICTORS_NA_DIR = _CACHE / "Predictors_NA"
REFERENCE_DIR = _CACHE / "Reference_files"
REFERENCE_RASTER = REFERENCE_DIR / "Global_continents_ref_raster.tif"

DATA_DIR = _CACHE
OUTPUT_DIR = Path(os.environ.get("MR_GWASSER_OUT", REPO_ROOT / "model_output")).expanduser()

NA_BBOX = (-170.0, 10.0, -50.0, 75.0)
