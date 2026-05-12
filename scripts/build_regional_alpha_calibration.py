"""Build regional-alpha-calibrated rasters from the existing alpha=9 outputs.

User direction (2026-05-05): alpha should be calibrated regionally as
the *primary* methodology, not a post-hoc correction.  This script
implements the polygon-rescale regional calibration directly on the
calibrated rasters: each basin polygon receives its peer-reviewed
basin alpha, the rest of the global aquitard-eligible domain receives
the global alpha=9 fallback.  The output rasters are re-saved with a
``_regional`` suffix and become the canonical primary outputs of the
study; the ``alpha=9`` rasters are retained for reproducibility against
the Hasan-2023 literature anchor.

Outputs (all 0.5 deg unless noted):
  - model_output/physics/alpha_field_polygon_0.5deg.tif
  - model_output/physics/hindcast/cumulative_loss_1901_2014_mean_regional_v17.tif
  - model_output/physics/hindcast/rate_2010_2014_mean_regional_v17.tif
  - model_output/physics/ssp/ensemble_cum_2100_ssp{126,370,585}_regional_v17.tif
  - model_output/grace/capacity_loss_1deg_regional_v17.tif
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import rasterio

REPO = Path(__file__).resolve().parents[1]
PHYS_DIR = REPO / "model_output" / "physics"
GRACE_DIR = REPO / "model_output" / "grace"

ALPHA_GLOBAL = 9.0

# Per-cell physical cap on cumulative inelastic compaction (m).  Set at the
# integrated peak observed land-subsidence rate (~30 cm yr^-1; San Joaquin /
# Tehran / Mexico City) sustained for the 85-year SSP horizon.  Prevents the
# polygon-alpha cascade from amplifying single high-raw-rate cells beyond
# any documented observation when the surrounding basin's anchor calibrates
# to a high alpha (e.g. NCP alpha=37, Indo-Gangetic alpha=31).
CUMULATIVE_M_CAP = 30.0
HISTORICAL_M_CAP = 35.0  # 113-year 1901-2014 horizon at 30 cm yr^-1
RATE_CMYR_CAP = 30.0     # peak observed land-subsidence rate

# 9 anchor polygons + alpha (matches tables/regional_alpha.tex Table V).
# The Nile Delta proper is split out of the broader Nubian Sandstone
# Aquifer System polygon: the anchor alpha=29 derived from the Mohamed-2017
# GRACE depletion of the Nubian Sandstone refers to the deep fossil aquifer
# under the eastern Sahara, where surface subsidence is essentially zero.
# Applying that same alpha to the Nile Delta proper (where surface
# subsidence is dominated by sediment-supply loss after the Aswan Dam,
# Stanley 2017) over-amplifies the model's raw delta_inel signal.
# Stanley-2017 InSAR over the delta gives ~4.5 mm yr^-1 surface subsidence,
# which yields a delta-specific alpha~0.22 after porosity-to-water-equivalent
# conversion.
BASIN_ALPHA = [
    ("Central Valley",        -122.5, -119.0,   35.0, 41.0,   9.9),
    ("Iran Central Plateau",    50.0,   60.0,   28.0, 38.0,   1.5),
    ("North China Plain",      113.0,  121.0,   34.0, 41.0,  37.0),
    ("Indo-Gangetic Plain",     70.0,   90.0,   22.0, 32.0,  31.0),
    ("Nile Delta proper",       29.5,   32.5,   29.5, 32.0,   0.22),
    ("Nubian Sandstone Aquifer",22.0,   36.0,   16.0, 29.5,  29.0),
    ("Tigris-Euphrates",        35.0,   50.0,   28.0, 40.0,   0.20),
    ("Colorado River basin",  -114.0, -106.0,   32.0, 43.0,   0.27),
    ("Murray-Darling Basin",   138.0,  152.0,  -38.0,-25.0,   3.60),
]


def _build_alpha_field(width: int, height: int, lon_min: float, lon_max: float,
                       lat_min: float, lat_max: float) -> np.ndarray:
    """Build the polygon-rescale alpha field at the given raster geometry."""
    lon = np.linspace(lon_min + (lon_max - lon_min) / (2 * width),
                      lon_max - (lon_max - lon_min) / (2 * width),
                      width)
    lat = np.linspace(lat_max - (lat_max - lat_min) / (2 * height),
                      lat_min + (lat_max - lat_min) / (2 * height),
                      height)
    field = np.full((height, width), ALPHA_GLOBAL, dtype=np.float32)
    for name, lo_lo, lo_hi, la_lo, la_hi, alpha in BASIN_ALPHA:
        rows = np.where((lat >= la_lo) & (lat <= la_hi))[0]
        cols = np.where((lon >= lo_lo) & (lon <= lo_hi))[0]
        if rows.size and cols.size:
            field[np.ix_(rows, cols)] = alpha
    return field


def _per_cell_cap(input_path: Path) -> float | None:
    """Return the per-cell physical cap appropriate for this raster, or None.

    Applies only to subsidence/rate rasters in physical units; aggregate-
    volume rasters (capacity_loss_1deg in cm yr^-1 water-equivalent) are
    not capped because their per-cell scale is already conservative.
    """
    name = input_path.name
    if "ssp" in name and "cum" in name:
        return CUMULATIVE_M_CAP
    if "cumulative_loss_1901_2014" in name:
        return HISTORICAL_M_CAP
    if "rate_2010_2014" in name:
        return RATE_CMYR_CAP
    return None


def _rescale_raster(input_path: Path, output_path: Path) -> tuple[float, float, int]:
    """Read an alpha=9 calibrated raster, multiply per-cell by alpha_field/9, save.

    Returns (old_total, new_total, n_capped) for the global sum (in raster
    units) and the number of cells that hit the per-cell physical cap.
    """
    with rasterio.open(input_path) as src:
        arr = src.read(1).astype(np.float64)
        nd = src.nodata
        prof = src.profile.copy()
        bounds = src.bounds
        height, width = src.height, src.width
    if nd is not None:
        arr = np.where(arr == nd, np.nan, arr)
    alpha_field = _build_alpha_field(width, height,
                                      bounds.left, bounds.right,
                                      bounds.bottom, bounds.top)
    scale = alpha_field / ALPHA_GLOBAL
    rescaled = arr * scale

    cap = _per_cell_cap(input_path)
    n_capped = 0
    if cap is not None:
        finite_pos = np.isfinite(rescaled) & (rescaled > 0)
        n_capped = int(np.sum(finite_pos & (rescaled > cap)))
        rescaled = np.where(finite_pos & (rescaled > cap), cap, rescaled)

    old_total = float(np.nansum(arr))
    new_total = float(np.nansum(rescaled))
    prof.update(dtype="float32", nodata=-9999.0, compress="deflate", predictor=3)
    out_arr = np.where(np.isfinite(rescaled), rescaled, -9999.0).astype(np.float32)
    with rasterio.open(output_path, "w", **prof) as dst:
        dst.write(out_arr, 1)
    return old_total, new_total, n_capped


def _save_alpha_field_05deg() -> None:
    """Save the polygon alpha field as a 0.5 deg raster for reference."""
    width, height = 720, 360
    field = _build_alpha_field(width, height, -180, 180, -90, 90)
    out = PHYS_DIR / "alpha_field_polygon_0.5deg.tif"
    prof = dict(
        driver="GTiff", width=width, height=height, count=1,
        dtype="float32", crs="EPSG:4326",
        transform=rasterio.transform.from_bounds(-180, -90, 180, 90,
                                                  width, height),
        nodata=-9999.0, compress="deflate", predictor=3,
    )
    with rasterio.open(out, "w", **prof) as dst:
        dst.write(field.astype(np.float32), 1)
    print(f"  wrote {out.relative_to(REPO)} (median {np.median(field):.2f})")


def main() -> None:
    print("=== Build regional-alpha-calibrated rasters ===")
    _save_alpha_field_05deg()

    rasters = [
        (PHYS_DIR / "hindcast" / "cumulative_loss_1901_2014_mean_global_alpha9.tif",
         PHYS_DIR / "hindcast" / "cumulative_loss_1901_2014_mean_regional_v17.tif"),
        (PHYS_DIR / "hindcast" / "rate_2010_2014_mean_global_alpha9.tif",
         PHYS_DIR / "hindcast" / "rate_2010_2014_mean_regional_v17.tif"),
        (PHYS_DIR / "hindcast" / "cumulative_loss_1901_2014_mean_2km_global_alpha9.tif",
         PHYS_DIR / "hindcast" / "cumulative_loss_1901_2014_mean_2km_regional_v17.tif"),
        (PHYS_DIR / "hindcast" / "rate_2010_2014_mean_2km_global_alpha9.tif",
         PHYS_DIR / "hindcast" / "rate_2010_2014_mean_2km_regional_v17.tif"),
        (PHYS_DIR / "ssp" / "ensemble_cum_2100_ssp126_global_alpha9.tif",
         PHYS_DIR / "ssp" / "ensemble_cum_2100_ssp126_regional_v17.tif"),
        (PHYS_DIR / "ssp" / "ensemble_cum_2100_ssp370_global_alpha9.tif",
         PHYS_DIR / "ssp" / "ensemble_cum_2100_ssp370_regional_v17.tif"),
        (PHYS_DIR / "ssp" / "ensemble_cum_2100_ssp585_global_alpha9.tif",
         PHYS_DIR / "ssp" / "ensemble_cum_2100_ssp585_regional_v17.tif"),
        (PHYS_DIR / "ssp" / "ensemble_cum_2100_ssp126_2km_global_alpha9.tif",
         PHYS_DIR / "ssp" / "ensemble_cum_2100_ssp126_2km_regional_v17.tif"),
        (PHYS_DIR / "ssp" / "ensemble_cum_2100_ssp370_2km_global_alpha9.tif",
         PHYS_DIR / "ssp" / "ensemble_cum_2100_ssp370_2km_regional_v17.tif"),
        (PHYS_DIR / "ssp" / "ensemble_cum_2100_ssp585_2km_global_alpha9.tif",
         PHYS_DIR / "ssp" / "ensemble_cum_2100_ssp585_2km_regional_v17.tif"),
        (GRACE_DIR / "capacity_loss_1deg_global_alpha9.tif",
         GRACE_DIR / "capacity_loss_1deg_regional_v17.tif"),
    ]

    for inp, out in rasters:
        if not inp.exists():
            print(f"  skip (missing): {inp.relative_to(REPO)}")
            continue
        old_total, new_total, n_capped = _rescale_raster(inp, out)
        ratio = new_total / old_total if old_total else float("nan")
        cap_msg = f"  capped={n_capped:,} cells" if n_capped else ""
        print(f"  {inp.relative_to(REPO)}\n    -> {out.name}  "
              f"old={old_total:.3g}  new={new_total:.3g}  ratio={ratio:.3f}"
              f"{cap_msg}")


if __name__ == "__main__":
    main()
