"""Storage-loss prefactor and rate midpoints for Formula C. Formula C (geomechanical,
irreversible):
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import rasterio

# Global-scalar fallback (Formula C)

F_INEL = 0.5
N_POROSITY = 0.4
PREFACTOR = F_INEL * N_POROSITY  # = 0.20

# Subsidence-class rate midpoints (class -> m/yr).
# Class labels in the training raster are {1, 5, 10} cm/yr; the corresponding
# indices 0/1/2 map to 0 / 0.03 / 0.10 m/yr midpoints.
RATE_MIDPOINTS_M_PER_YR = {0: 0.0, 1: 0.03, 2: 0.10}

# Other prefactors for comparison:
#   Hasan 2023: prefactor = 1.0 (no porosity or inelastic correction)
#   Sy x f_inel : prefactor ~ 0.075 (varies per pixel)
#   S_sk x b_c  :  prefactor = 3e-5 * 50 = 0.0015


# Spatially varying prefactor

CLAY_RASTER_NAME = "Normalized_clay_indicator.tif"
CONFINING_RASTER_NAME = "Confining_layers.tif"

# Porosity end-members from Freeze & Cherry (1979) Table 2.4.
POROSITY_SAND = 0.30
POROSITY_CLAY = 0.50

# Inelastic-fraction end-members from Galloway (2011).
F_INEL_CONFINED = 0.7
F_INEL_UNCONFINED = 0.3


def _read_aligned(path: Path, ref_shape: tuple[int, int] | None = None) -> np.ndarray:
    """Read a GeoTIFF as float32 with nodata -> NaN. Optionally resample to
    ``ref_shape`` via nearest-neighbour so clay + confining share a grid."""
    with rasterio.open(path) as src:
        if ref_shape is not None and src.shape != ref_shape:
            arr = src.read(1, out_shape=ref_shape).astype(np.float32)
        else:
            arr = src.read(1).astype(np.float32)
        nd = src.nodata
    if nd is not None:
        arr = np.where(arr == nd, np.nan, arr)
    return arr


def porosity_from_clay(clay_frac: np.ndarray) -> np.ndarray:
    """n(clay) = 0.30 + 0.20 * clay_frac.

    Values outside [0, 1] are clipped; NaNs are preserved.
    Freeze & Cherry (1979, Table 2.4).
    """
    clay = np.clip(clay_frac, 0.0, 1.0)
    return POROSITY_SAND + (POROSITY_CLAY - POROSITY_SAND) * clay


def inelastic_fraction_from_confining(confining_flag: np.ndarray) -> np.ndarray:
    """f_inel = 0.7 where confining layer is present (flag > 0.5), else 0.3.

    Galloway (2011).  NaNs are preserved.
    """
    out = np.where(confining_flag > 0.5, F_INEL_CONFINED, F_INEL_UNCONFINED)
    out = np.asarray(out, dtype=np.float32)
    out[np.isnan(confining_flag)] = np.nan
    return out


def compute_spatial_prefactor(
    clay_raster: str | Path,
    confining_raster: str | Path,
    ref_shape: tuple[int, int] | None = None,
) -> np.ndarray:
    """Compute the per-pixel storage-loss prefactor ``n(clay) * f_inel``.

    Parameters
    ----------
    clay_raster : path-like
        Normalised clay-fraction raster, values in [0, 1]. Canonical file
        is ``Normalized_clay_indicator.tif`` in the predictors stack.
    confining_raster : path-like
        Binary confining-layer raster (0 = unconfined, 1 = confined).
        Canonical file is ``Confining_layers.tif``.
    ref_shape : (int, int), optional
        Target (rows, cols). If given, both rasters are resampled to this
        shape via nearest neighbour so the output is aligned with the
        caller's prediction grid.

    Returns
    -------
    np.ndarray of float32, same shape as the two inputs (or ``ref_shape``).
    NaN is written where either source is NaN. Typical value range is
    [0.09, 0.35]; the global-scalar fallback 0.20 sits near the median.

    Notes
    -----
    Physical basis
        - ``n(clay) = 0.30 + 0.20 * clay_frac``  (Freeze & Cherry 1979,
          Table 2.4 — pure sand n=0.30, pure clay n=0.50).
        - ``f_inel = 0.7`` confined, ``0.3`` unconfined (Galloway 2011 —
          clay aquitards in confined systems undergo dominantly
          inelastic compaction).
    """
    clay = _read_aligned(Path(clay_raster), ref_shape=ref_shape)
    conf = _read_aligned(Path(confining_raster), ref_shape=ref_shape)
    if clay.shape != conf.shape:
        raise ValueError(
            f"Clay and confining rasters disagree: {clay.shape} vs {conf.shape}. "
            "Pass ref_shape to align them."
        )
    n = porosity_from_clay(clay)
    f = inelastic_fraction_from_confining(conf)
    return (n * f).astype(np.float32)
