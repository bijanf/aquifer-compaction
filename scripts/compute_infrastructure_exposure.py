"""Count-based exposure of critical infrastructure to committed subsidence.

Overlays three global datasets on the 2 km SSP3-7.0 2081-2100 cumulative
inelastic-compaction map and counts assets in exposure cells:

    * Power plants  — WRI Global Power Plant Database v1.3.0 (~35k points)
    * Dams/reservoirs — HydroLAKES, filtered to Lake_type == 2 (artificial)
      OR Grand_id > 0 (matched to GRanD; ~8.5k dams)
    * Population    — GHS-POP 2020 30 arcsec (summed into 2 km cells)

The "exposure mask" is any 2 km cell with cumulative compaction
>= EXPOSURE_THRESHOLD_M (default 0.5 m) under SSP3-7.0 by 2100.

Outputs (under ``model_output/exposure/``):

    exposure_grid.tif        # 4-band raster at 2 km:
                             #   1=power plants, 2=reservoirs, 3=population,
                             #   4=compaction depth (m)
    exposure_counts_country.csv
    exposure_summary.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from rasterio.warp import Resampling, reproject

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import _CACHE  # noqa: E402

INFRA = _CACHE / "infrastructure"
GPPD_CSV = INFRA / "gppd" / "global_power_plant_database.csv"
HYDROLAKES_SHP = (
    INFRA / "hydrolakes" / "HydroLAKES_points_v10_shp" / "HydroLAKES_points_v10.shp"
)
GHS_POP_TIF = INFRA / "ghs_pop" / "GHS_POP_E2020_GLOBE_R2023A_4326_30ss_V1_0.tif"

SSP370_2KM = (
    Path(__file__).resolve().parents[1]
    / "model_output"
    / "physics"
    / "ssp"
    / "ensemble_cum_2100_ssp370_2km.tif"
)
SSP370_2KM_ALPHA_FIELD = (
    Path(__file__).resolve().parents[1]
    / "model_output"
    / "physics"
    / "ssp"
    / "ensemble_cum_2100_ssp370_2km_alpha_field.tif"
)

OUTPUT_DIR = (
    Path(__file__).resolve().parents[1] / "model_output" / "exposure"
)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

EXPOSURE_THRESHOLD_M = 0.5
EXPOSURE_THRESHOLD_SUPP_M = 0.1

# Asset-value unit costs for the economic exposure diagnostic
# (reviewer request).  POWER_PLANT_COST_USD_PER_MW is a global-mix
# weighted average of overnight capital cost (IEA 2020 "Projected
# Costs of Generating Electricity" and IRENA renewable-technology
# cost reports: coal, gas CCGT, hydro, wind, solar PV, nuclear).
# DAM_COST_USD_MIDPOINT uses the reviewer's $5-10M/dam range applied
# to HydroLAKES Lake_type==2 (artificial) mix; the low and high
# bounds are written into the summary JSON so downstream figures
# and captions can quote the range.
POWER_PLANT_COST_USD_PER_MW = 1.5e6
DAM_COST_USD_LOW = 5.0e6
DAM_COST_USD_HIGH = 10.0e6
DAM_COST_USD_MIDPOINT = 0.5 * (DAM_COST_USD_LOW + DAM_COST_USD_HIGH)

# Reviewer-#4 response.  Gross replacement cost is the upper bound of the
# infrastructure-exposure envelope.  A depreciation-aware lower bound
# assumes a 30-yr straight-line plant lifetime with mean fleet age 20 yr,
# giving a residual value 10/30 = 0.33 of replacement.  Dams are longer
# lived (~80 yr); we use the bottom of their unit-cost range as their
# lower bound rather than further depreciating their cost (so the dam
# lower bound remains DAM_COST_USD_LOW).  These bounds are a financial-
# stock framing only; structural-damage probability per millimetre of
# compaction is not modelled, and the resulting range is exposure, not
# expected loss (Methods).
DEPRECIATION_FACTOR_POWER_PLANT = 10.0 / 30.0
PLANT_LIFETIME_YR = 30
PLANT_MEAN_AGE_YR = 20


def _load_reference_raster(input_path: Path = None):
    """Open the 2 km SSP3-7.0 compaction raster; return (arr, transform, crs, profile)."""
    p = Path(input_path) if input_path else SSP370_2KM
    with rasterio.open(p) as src:
        arr = src.read(1)
        prof = src.profile
        transform = src.transform
        crs = src.crs
        nd = src.nodata
    arr = np.where(arr == nd, np.nan, arr).astype(np.float32)
    return arr, transform, crs, prof


def _sample_points(lons: np.ndarray, lats: np.ndarray, arr: np.ndarray,
                   transform, crs) -> np.ndarray:
    """Sample raster values at (lon, lat) points via rasterio window-less read."""
    assert str(crs).endswith(("4326", "EPSG:4326")) or str(crs) == "EPSG:4326", crs
    inv = ~transform
    cols, rows = inv * (lons, lats)
    cols = np.floor(cols).astype(int)
    rows = np.floor(rows).astype(int)
    H, W = arr.shape
    valid = (rows >= 0) & (rows < H) & (cols >= 0) & (cols < W)
    out = np.full(lons.shape, np.nan, dtype=np.float32)
    out[valid] = arr[rows[valid], cols[valid]]
    return out


def _rasterize_points(
    lons: np.ndarray, lats: np.ndarray, arr_shape: tuple[int, int], transform
) -> np.ndarray:
    """Count points per cell at the target 2 km grid."""
    inv = ~transform
    cols, rows = inv * (lons, lats)
    cols = np.floor(cols).astype(int)
    rows = np.floor(rows).astype(int)
    H, W = arr_shape
    valid = (rows >= 0) & (rows < H) & (cols >= 0) & (cols < W)
    counts = np.zeros(arr_shape, dtype=np.int32)
    np.add.at(counts, (rows[valid], cols[valid]), 1)
    return counts


def _reproject_pop_to_target(target_arr_shape, target_transform, target_crs) -> np.ndarray:
    """Reproject GHS-POP (30 arcsec WGS84) to the 2 km EPSG:4326 grid, sum-preserving."""
    with rasterio.open(GHS_POP_TIF) as src:
        src_arr = src.read(1)
        src_transform = src.transform
        src_crs = src.crs
        src_nd = src.nodata
    src_arr = np.where(src_arr == src_nd, 0.0, src_arr).astype(np.float32)
    # GHS-POP is in persons per cell (original grid).  For reprojection into
    # a coarser cell we want sum-preserving; rasterio supports that with
    # Resampling.sum (since 1.3).  Fall back to average * cell_ratio if not.
    dst = np.zeros(target_arr_shape, dtype=np.float32)
    try:
        reproject(
            source=src_arr,
            destination=dst,
            src_transform=src_transform, src_crs=src_crs,
            dst_transform=target_transform, dst_crs=target_crs,
            resampling=Resampling.sum,
        )
    except (AttributeError, ValueError):
        # Approximate sum via average * (src_cells_per_dst_cell)
        from rasterio.warp import Resampling as R
        reproject(
            source=src_arr,
            destination=dst,
            src_transform=src_transform, src_crs=src_crs,
            dst_transform=target_transform, dst_crs=target_crs,
            resampling=R.average,
        )
        # approximate ratio (target_dx/src_dx)^2
        ratio = (abs(target_transform.a) / abs(src_transform.a)) ** 2
        dst *= ratio
    return dst


def main(input_raster: Path = None, output_suffix: str = "") -> None:
    print("=== Infrastructure exposure to committed subsidence ===")
    if input_raster:
        print(f"  using input raster: {input_raster}")
    if output_suffix:
        print(f"  output suffix: {output_suffix}")
    comp, transform, crs, prof = _load_reference_raster(input_raster)
    H, W = comp.shape
    print(f"  compaction grid: {H} x {W}  crs={crs}  dx={abs(transform.a):.5f} deg")
    print(f"  compaction stats: max={np.nanmax(comp):.3f} m  "
          f"p95={np.nanpercentile(comp[np.isfinite(comp)], 95):.4f}  "
          f">{EXPOSURE_THRESHOLD_M} m cells: "
          f"{int(np.nansum(comp >= EXPOSURE_THRESHOLD_M)):,}")

    # --- Power plants --------------------------------------------------------
    print("\nLoading GPPD...")
    gppd = pd.read_csv(GPPD_CSV, low_memory=False)
    lons = gppd["longitude"].to_numpy(dtype=np.float32)
    lats = gppd["latitude"].to_numpy(dtype=np.float32)
    plant_comp = _sample_points(lons, lats, comp, transform, crs)
    gppd["comp_m"] = plant_comp
    gppd["exposed"] = gppd["comp_m"] >= EXPOSURE_THRESHOLD_M
    n_plant_total = int(gppd["exposed"].sum())
    print(f"  exposed power plants: {n_plant_total:,}")

    # --- Dams/reservoirs via HydroLAKES -------------------------------------
    print("\nLoading HydroLAKES reservoirs/dams...")
    import geopandas as gpd
    lakes = gpd.read_file(HYDROLAKES_SHP, columns=[
        "Lake_type", "Grand_id", "Country", "Pour_lat", "Pour_long", "Vol_res",
    ])
    # Lake_type == 2 is artificial reservoir; Grand_id > 0 is matched to GRanD.
    mask = (lakes["Lake_type"] == 2) | (lakes["Grand_id"].fillna(0) > 0)
    dams = lakes.loc[mask, ["Country", "Pour_lat", "Pour_long", "Vol_res"]].copy()
    print(f"  dams/reservoirs retained: {len(dams):,}")
    dlons = dams["Pour_long"].to_numpy(dtype=np.float32)
    dlats = dams["Pour_lat"].to_numpy(dtype=np.float32)
    dam_comp = _sample_points(dlons, dlats, comp, transform, crs)
    dams["comp_m"] = dam_comp
    dams["exposed"] = dams["comp_m"] >= EXPOSURE_THRESHOLD_M
    n_dam_total = int(dams["exposed"].sum())
    print(f"  exposed dams/reservoirs: {n_dam_total:,}")

    # --- Population grid (GHS-POP) -------------------------------------------
    print("\nReprojecting GHS-POP 30 arcsec -> 2 km target grid...")
    pop = _reproject_pop_to_target((H, W), transform, crs)
    exp_mask = comp >= EXPOSURE_THRESHOLD_M
    pop_exposed_total = float(np.nansum(pop * exp_mask))
    print(f"  exposed population (>= {EXPOSURE_THRESHOLD_M} m): "
          f"{pop_exposed_total/1e6:.1f} million")

    exp_supp_mask = comp >= EXPOSURE_THRESHOLD_SUPP_M
    pop_exposed_supp = float(np.nansum(pop * exp_supp_mask))
    print(f"  exposed population (>= {EXPOSURE_THRESHOLD_SUPP_M} m, supp): "
          f"{pop_exposed_supp/1e6:.1f} million")

    # --- Per-country ranking ------------------------------------------------
    print("\nCountry ranking...")
    exposed_plants = gppd[gppd["exposed"]].copy()
    plants_by = exposed_plants.groupby("country_long").size().rename("plants_exposed")
    capacity_by = (
        exposed_plants.groupby("country_long")["capacity_mw"]
        .sum().rename("capacity_mw_exposed")
    )
    dams_by = dams[dams["exposed"]].groupby("Country").size().rename("dams_exposed")
    # normalise country fields
    plants_by.index = plants_by.index.str.strip()
    capacity_by.index = capacity_by.index.str.strip()
    dams_by.index = dams_by.index.str.strip()
    # combine counts
    per_country = (
        pd.concat([plants_by, dams_by], axis=1).fillna(0).astype(int)
    )
    per_country["total_infra_exposed"] = (
        per_country["plants_exposed"] + per_country["dams_exposed"]
    )
    # add capacity and asset-value columns (billions USD)
    per_country["capacity_mw_exposed"] = (
        capacity_by.reindex(per_country.index).fillna(0.0)
    )
    per_country["power_plant_usd_b"] = (
        per_country["capacity_mw_exposed"] * POWER_PLANT_COST_USD_PER_MW / 1.0e9
    )
    per_country["power_plant_usd_b_depreciated"] = (
        per_country["power_plant_usd_b"] * DEPRECIATION_FACTOR_POWER_PLANT
    )
    per_country["dams_usd_b_low"] = (
        per_country["dams_exposed"] * DAM_COST_USD_LOW / 1.0e9
    )
    per_country["dams_usd_b_mid"] = (
        per_country["dams_exposed"] * DAM_COST_USD_MIDPOINT / 1.0e9
    )
    per_country["dams_usd_b_high"] = (
        per_country["dams_exposed"] * DAM_COST_USD_HIGH / 1.0e9
    )
    per_country["total_asset_usd_b_mid"] = (
        per_country["power_plant_usd_b"] + per_country["dams_usd_b_mid"]
    )
    per_country["total_asset_usd_b_low"] = (
        per_country["power_plant_usd_b"] + per_country["dams_usd_b_low"]
    )
    per_country["total_asset_usd_b_high"] = (
        per_country["power_plant_usd_b"] + per_country["dams_usd_b_high"]
    )
    # Depreciation-aware lower bound: depreciated power plant + dam low
    # unit cost.  This is the headline lower bound reported in the manuscript.
    per_country["total_asset_usd_b_depreciated"] = (
        per_country["power_plant_usd_b_depreciated"]
        + per_country["dams_usd_b_low"]
    )
    per_country = per_country.sort_values(
        "total_asset_usd_b_mid", ascending=False
    )
    top10 = per_country.head(15)
    print(top10)

    out_csv = OUTPUT_DIR / f"exposure_counts_country{output_suffix}.csv"
    per_country.to_csv(out_csv, index_label="country")
    print(f"  wrote {out_csv}")

    # --- Per-cell count raster (4-band) -------------------------------------
    print("\nBuilding per-cell exposure raster...")
    plant_cnt = _rasterize_points(lons[gppd["exposed"].to_numpy()],
                                  lats[gppd["exposed"].to_numpy()],
                                  (H, W), transform)
    dam_cnt = _rasterize_points(dlons[dams["exposed"].to_numpy()],
                                dlats[dams["exposed"].to_numpy()],
                                (H, W), transform)
    # Write as 4-band float32 GeoTIFF.
    prof.update(count=4, dtype="float32",
                nodata=np.float32(-9999.0),
                compress="deflate", predictor=3)
    out_tif = OUTPUT_DIR / f"exposure_grid{output_suffix}.tif"
    with rasterio.open(out_tif, "w", **prof) as dst:
        dst.write(plant_cnt.astype(np.float32), 1)
        dst.write(dam_cnt.astype(np.float32), 2)
        dst.write(np.where(exp_mask, pop, 0.0).astype(np.float32), 3)
        dst.write(np.where(np.isfinite(comp), comp, -9999.0).astype(np.float32), 4)
        dst.set_band_description(1, "exposed_power_plants_count")
        dst.set_band_description(2, "exposed_reservoirs_count")
        dst.set_band_description(3, "exposed_population")
        dst.set_band_description(4, "committed_compaction_2100_m")
    print(f"  wrote {out_tif}")

    # --- Summary JSON -------------------------------------------------------
    total_cap_mw = float(per_country["capacity_mw_exposed"].sum())
    total_asset_usd_b_low = float(per_country["total_asset_usd_b_low"].sum())
    total_asset_usd_b_mid = float(per_country["total_asset_usd_b_mid"].sum())
    total_asset_usd_b_high = float(per_country["total_asset_usd_b_high"].sum())
    total_asset_usd_b_depreciated = float(
        per_country["total_asset_usd_b_depreciated"].sum()
    )
    summary = dict(
        threshold_m=EXPOSURE_THRESHOLD_M,
        supp_threshold_m=EXPOSURE_THRESHOLD_SUPP_M,
        exposure_cells_2km=int(np.nansum(exp_mask)),
        exposure_cells_2km_supp=int(np.nansum(exp_supp_mask)),
        total_power_plants_exposed=n_plant_total,
        total_dams_reservoirs_exposed=n_dam_total,
        total_exposed_capacity_mw=total_cap_mw,
        asset_value_usd_billion=dict(
            depreciated=total_asset_usd_b_depreciated,
            low=total_asset_usd_b_low,
            mid=total_asset_usd_b_mid,
            high=total_asset_usd_b_high,
        ),
        depreciation_assumption=dict(
            factor=DEPRECIATION_FACTOR_POWER_PLANT,
            plant_lifetime_yr=PLANT_LIFETIME_YR,
            plant_mean_age_yr=PLANT_MEAN_AGE_YR,
            method=("Straight-line depreciation: residual = "
                    "(lifetime - mean_age)/lifetime applied to power-plant "
                    "replacement cost; dams use the bottom of their unit-cost "
                    "range as their lower bound."),
            framing=("Gross replacement cost is the upper bound; depreciated "
                     "cost is the lower bound.  Both are exposure framings; "
                     "structural-damage probability per millimetre of "
                     "compaction is not modelled."),
        ),
        unit_costs=dict(
            power_plant_usd_per_mw=POWER_PLANT_COST_USD_PER_MW,
            dam_usd_low=DAM_COST_USD_LOW,
            dam_usd_high=DAM_COST_USD_HIGH,
            dam_usd_midpoint=DAM_COST_USD_MIDPOINT,
        ),
        population_exposed_millions=pop_exposed_total / 1.0e6,
        population_exposed_supp_millions=pop_exposed_supp / 1.0e6,
        top_countries_total_infra=list(
            top10.head(10).index.astype(str)
        ),
        top_countries_total_asset_usd=list(
            per_country.sort_values("total_asset_usd_b_mid", ascending=False)
                       .head(10).index.astype(str)
        ),
        source=dict(
            power_plants="WRI Global Power Plant Database v1.3.0",
            dams_reservoirs="HydroLAKES v1.0 (Lake_type==2 or Grand_id>0)",
            population="GHS-POP E2020 R2023A 30 arcsec",
            compaction="model_output/physics/ssp/ensemble_cum_2100_ssp370_2km.tif",
            power_plant_unit_cost=(
                "IEA Projected Costs of Generating Electricity (2020); "
                "IRENA Renewable Power Generation Costs (2023); "
                "global-mix weighted overnight capital cost"
            ),
            dam_unit_cost=(
                "Reviewer-anchored $5-10M/dam range; applied to "
                "HydroLAKES Lake_type==2 (artificial) reservoirs"
            ),
        ),
    )
    (OUTPUT_DIR / f"exposure_summary{output_suffix}.json").write_text(
        json.dumps(summary, indent=2)
    )
    print(f"\n--- summary ---")
    print(json.dumps(summary, indent=2)[:2000])


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--alpha-corrected", action="store_true",
        help=("Use the GP regional-alpha-corrected 2 km compaction raster "
              "(ensemble_cum_2100_ssp370_2km_alpha_field.tif) instead of "
              "the alpha=9 baseline.  Output suffix '_alpha_field' is "
              "appended to all per-country and summary file names."),
    )
    args = ap.parse_args()
    if args.alpha_corrected:
        main(input_raster=SSP370_2KM_ALPHA_FIELD,
             output_suffix="_alpha_field")
    else:
        main()
