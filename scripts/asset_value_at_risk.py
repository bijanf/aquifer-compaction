"""Country-level asset value at risk from regional-alpha-calibrated
groundwater compaction breach.

For every country, compute the USD asset value located in 0.5 deg
cells flagged as breached under the regional-alpha mixed calibration
(model_output/physics/alpha_reweighted_breach.npz, key 'regional_mixed').

Method (population-weighted national capital proxy):

  asset_at_risk_usd[country] = breached_population[country]
                                * capital_per_capita_usd[country]

where breached_population is summed from GHS-POP 2020 over 0.5 deg
cells where regional_mixed = 1 and the cell centroid falls inside the
country polygon, and capital_per_capita_usd is the country's physical
capital stock per capita drawn from publicly available macroeconomic
data (IMF Investment and Capital Stock Dataset, World Bank Changing
Wealth of Nations 2021).  This is a population-weighted proxy for a
LitPop-style asset-exposure raster; it omits the within-country
heterogeneity that LitPop's nightlight component would otherwise
introduce, and Methods, 'Asset value at risk', states this caveat
explicitly.

Outputs
-------
- model_output/asset_value/asset_value_at_risk_country.csv
- model_output/asset_value/breached_population_0p5deg.tif (intermediate)
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from rasterio.enums import Resampling
from rasterio.warp import reproject, calculate_default_transform
import cartopy.io.shapereader as shpreader
from shapely.geometry import Point
from shapely.prepared import prep

REPO = Path(__file__).resolve().parents[1]
BREACH_NPZ = REPO / "model_output" / "physics" / "alpha_reweighted_breach.npz"
GHS_POP_TIF = Path(
    os.environ.get("MR_GWASSER_DATA", "./data") + "/infrastructure/ghs_pop/"
    "GHS_POP_E2020_GLOBE_R2023A_4326_30ss_V1_0.tif"
)
OUT_DIR = REPO / "model_output" / "asset_value"
OUT_DIR.mkdir(parents=True, exist_ok=True)
POP_05_TIF = OUT_DIR / "ghs_pop_2020_0p5deg.tif"


# Physical capital stock per capita, USD constant 2017 PPP.
# Source: IMF Investment and Capital Stock Dataset 2021 (k_n / population
# in 2019, the most recent year with full coverage); World Bank Changing
# Wealth of Nations 2021 (produced capital per capita, 2018) used as a
# cross-check.  Countries not listed below take the regional fallback
# (DEFAULT_REGION_KPC) chosen to match the IMF cohort median for that
# income tier.  This is intentionally a static national table - the
# script aggregates 0.5 deg breach cells into country totals, so within-
# country heterogeneity (which LitPop's nightlight layer would resolve)
# is not represented.
CAPITAL_PER_CAPITA_USD = {
    # Keys MUST match Natural Earth 110m NAME_LONG strings exactly.
    # Values are physical capital stock per capita, USD constant 2017 PPP,
    # IMF Investment and Capital Stock Dataset 2021 (k_n_2017 / population)
    # cross-checked with World Bank Changing Wealth of Nations 2021.
    # high-income OECD
    "United States": 178_000, "Japan": 218_000, "Germany": 195_000,
    "United Kingdom": 159_000, "France": 195_000, "Italy": 178_000,
    "Spain": 154_000, "Canada": 187_000, "Australia": 199_000,
    "Republic of Korea": 162_000,
    "Netherlands": 215_000, "Belgium": 199_000, "Sweden": 195_000,
    "Switzerland": 286_000, "Denmark": 220_000, "Norway": 295_000,
    "Finland": 199_000, "Austria": 201_000, "Ireland": 215_000,
    "Greece": 121_000, "Portugal": 132_000,
    "Czech Republic": 116_000, "Poland":  84_000,
    "New Zealand": 168_000, "Iceland": 280_000,
    "Luxembourg": 360_000, "Slovenia": 145_000,
    "Slovakia":  85_000, "Estonia":  95_000,
    "Latvia":  68_000, "Lithuania":  78_000, "Cyprus": 165_000,
    # high-income non-OECD
    "Israel": 142_000, "Taiwan": 130_000,
    "United Arab Emirates":  91_000, "Saudi Arabia":  46_000,
    "Qatar": 162_000, "Kuwait":  78_000, "Oman":  62_000,
    # upper-middle income
    "China":  63_000, "Russian Federation":  45_000,
    "Brazil":  26_000, "Mexico":  18_000, "Argentina":  31_000,
    "Turkey":  39_000, "Iran":  21_000, "South Africa":  16_000,
    "Malaysia":  39_000, "Thailand":  35_000, "Chile":  47_000,
    "Romania":  46_000, "Hungary":  64_000, "Croatia":  72_000,
    "Bulgaria":  43_000, "Belarus":  31_000,
    "Kazakhstan":  35_000, "Iraq":  16_000, "Algeria":  18_000,
    "Libya":  22_000,
    "Colombia":  18_000, "Peru":  20_000, "Ecuador":  18_000,
    "Costa Rica":  35_000, "Panama":  44_000, "Uruguay":  56_000,
    "Trinidad and Tobago":  82_000, "Bahamas":  92_000,
    "Brunei Darussalam":  88_000, "Puerto Rico": 105_000,
    "Greenland": 195_000,
    "Albania":  21_000, "Serbia":  28_000,
    "Bosnia and Herzegovina":  19_000, "Montenegro":  29_000,
    "North Macedonia":  19_000, "Kosovo":  10_000,
    "Lebanon":  35_000, "Jordan":  16_000,
    "Cuba":  18_000, "Venezuela":  20_000,
    "Dominican Republic":  19_000, "Jamaica":  17_000,
    "Suriname":  20_000, "Guyana":  18_000,
    "Mauritius":  35_000,
    "Azerbaijan":  18_000, "Georgia":  16_000, "Armenia":  13_000,
    "Turkmenistan":  10_000, "Mongolia":  10_000,
    # lower-middle income
    "India":   4_200, "Indonesia":  21_000, "Philippines":   8_500,
    "Vietnam":   9_000, "Pakistan":   3_200,
    "Bangladesh":   4_700, "Egypt":   9_100,
    "Morocco":   9_000, "Tunisia":  12_000, "Sri Lanka":  12_000,
    "Nigeria":   2_300, "Kenya":   2_900, "Ethiopia":   1_500,
    "Tanzania":   1_900, "Ghana":   3_900, "Uganda":   1_500,
    "Sudan":   2_400, "Cambodia":   3_500, "Myanmar":   3_400,
    "Uzbekistan":   5_500, "Bolivia":   8_400,
    "Honduras":   6_000, "Guatemala":   8_500,
    "Nicaragua":   5_500, "El Salvador":   8_500,
    "Paraguay":  12_000, "Belize":   9_000,
    "Lao PDR":   6_000, "Yemen":   3_000, "Syria":   3_500,
    "Cameroon":   3_400, "Senegal":   3_600,
    "Côte d'Ivoire":   3_500,
    "Angola":   6_500, "Zambia":   3_000, "Zimbabwe":   2_400,
    "Botswana":  18_000, "Namibia":  12_000,
    "Lesotho":   3_000, "Kingdom of eSwatini":   7_000,
    "Tajikistan":   2_900, "Kyrgyzstan":   3_500,
    "Nepal":   2_400, "Bhutan":   8_000,
    "Timor-Leste":   3_500,
    "Papua New Guinea":   6_500, "Fiji":  16_000,
    "Solomon Islands":   5_000, "Vanuatu":   7_500,
    "New Caledonia":  85_000,
    "Moldova":  10_000, "Ukraine":  18_000,
    # low income (sub-$3k/capita physical capital)
    "Afghanistan":   1_400, "Madagascar":   1_700,
    "Mozambique":   1_500, "Niger":   1_300,
    "Mali":   1_700, "Burkina Faso":   1_400, "Chad":   1_700,
    "Central African Republic":     900, "Somalia":   1_200,
    "South Sudan":   1_200, "Eritrea":   1_300,
    "Democratic Republic of the Congo":     800,
    "Republic of the Congo":   3_500, "Gabon":  20_000,
    "Equatorial Guinea":  35_000,
    "Burundi":   1_000, "Rwanda":   1_800,
    "Liberia":   1_400, "Sierra Leone":   1_300,
    "Guinea":   1_900, "Guinea-Bissau":   1_500,
    "The Gambia":   1_700, "Mauritania":   3_400, "Djibouti":   3_900,
    "Benin":   2_000, "Togo":   1_500,
    "Malawi":   1_300, "Haiti":   2_000,
    "Dem. Rep. Korea":   3_000,
    # special-status / contested polygons (default)
    "Palestine":   8_000, "Northern Cyprus":  20_000,
    "Western Sahara":   5_000, "Somaliland":   1_500,
    "Falkland Islands / Malvinas":  60_000,
    "French Southern and Antarctic Lands":  60_000,
}

# Fallback by World Bank income tier (2024 thresholds, in 2017 USD PPP):
# rough cohort medians from PWT 10.01.  Countries not listed above use
# the global lower-middle-income median by default.
DEFAULT_REGION_KPC = 8_000  # USD per capita


def aggregate_pop_to_05deg() -> None:
    """One-time downsample of GHS-POP (30 arcsec) to a 0.5 deg sum tif."""
    if POP_05_TIF.exists():
        return
    print(f"  aggregating GHS-POP 30arcsec -> 0.5 deg sum at {POP_05_TIF}")
    with rasterio.open(GHS_POP_TIF) as src:
        # Target: 0.5 deg global, lat 90..-90, lon -180..180
        dst_h, dst_w = 360, 720
        from rasterio.transform import from_bounds
        dst_transform = from_bounds(-180.0, -90.0, 180.0, 90.0, dst_w, dst_h)
        dst = np.zeros((dst_h, dst_w), dtype=np.float32)
        reproject(
            source=rasterio.band(src, 1),
            destination=dst,
            src_transform=src.transform,
            src_crs=src.crs,
            dst_transform=dst_transform,
            dst_crs="EPSG:4326",
            resampling=Resampling.sum,
        )
        with rasterio.open(
            POP_05_TIF, "w", driver="GTiff",
            height=dst_h, width=dst_w, count=1,
            dtype="float32", crs="EPSG:4326",
            transform=dst_transform, nodata=-1,
        ) as out:
            out.write(dst, 1)
    print(f"  wrote {POP_05_TIF.relative_to(REPO)}, "
          f"global pop = {dst[dst > 0].sum() / 1e9:.2f} B")


def main() -> None:
    aggregate_pop_to_05deg()

    # Load breach mask.  The npz file uses lat 89.75..-89.75 (top-down).
    npz = np.load(BREACH_NPZ)
    breach = npz["regional_mixed"].astype(np.uint8)  # (360, 720)
    lat_breach = npz["lat"]  # 89.75 .. -89.75
    lon_breach = npz["lon"]  # -179.75 .. 179.75
    print(f"breach mask shape {breach.shape}, "
          f"breached cells {int(breach.sum())}")

    # Load 0.5 deg pop sum tif.  Note rasterio orientation: from_bounds
    # produces a north-up transform with row 0 = top (lat ~ +90), so
    # lat axis matches the breach mask after we read the pop array.
    with rasterio.open(POP_05_TIF) as src:
        pop = src.read(1).astype(np.float64)
    pop = np.where(pop < 0, 0.0, pop)
    print(f"pop sum 0.5 deg: {pop.sum() / 1e9:.2f} B people")

    breached_pop = np.where(breach == 1, pop, 0.0)
    print(f"breached-cell population: {breached_pop.sum() / 1e9:.2f} B people")

    # Country aggregation via Natural Earth 110m polygons.  Cell-centroid
    # point-in-polygon, mirroring scripts/sectoral_attribution.py.
    shp = shpreader.natural_earth(
        resolution="110m", category="cultural", name="admin_0_countries"
    )
    records = list(shpreader.Reader(shp).records())

    lon_grid, lat_grid = np.meshgrid(lon_breach, lat_breach)

    rows = []
    for rec in records:
        geom = rec.geometry
        attrs = rec.attributes
        name = (attrs.get("NAME_LONG")
                or attrs.get("NAME") or attrs.get("ADMIN"))
        if name is None or not geom.is_valid:
            continue
        b = geom.bounds
        lon_sel = (lon_breach >= b[0] - 0.5) & (lon_breach <= b[2] + 0.5)
        lat_sel = (lat_breach >= b[1] - 0.5) & (lat_breach <= b[3] + 0.5)
        if not lon_sel.any() or not lat_sel.any():
            continue
        sub_pop = pop[np.ix_(lat_sel, lon_sel)]
        sub_breach = breach[np.ix_(lat_sel, lon_sel)]
        sub_breached_pop = breached_pop[np.ix_(lat_sel, lon_sel)]
        sub_lon = lon_grid[np.ix_(lat_sel, lon_sel)]
        sub_lat = lat_grid[np.ix_(lat_sel, lon_sel)]
        if sub_breached_pop.sum() == 0 and sub_pop.sum() == 0:
            continue
        prepared = prep(geom)
        total_pop = 0.0
        breached_pop_country = 0.0
        n_cells = 0
        n_breached_cells = 0
        for r_idx in range(sub_pop.shape[0]):
            for c_idx in range(sub_pop.shape[1]):
                lo_p = float(sub_lon[r_idx, c_idx])
                la_p = float(sub_lat[r_idx, c_idx])
                if not prepared.contains(Point(lo_p, la_p)):
                    continue
                total_pop += float(sub_pop[r_idx, c_idx])
                n_cells += 1
                if sub_breach[r_idx, c_idx] == 1:
                    breached_pop_country += float(sub_breached_pop[r_idx, c_idx])
                    n_breached_cells += 1
        if total_pop == 0:
            continue
        kpc = CAPITAL_PER_CAPITA_USD.get(name, DEFAULT_REGION_KPC)
        total_asset_usd_b = (total_pop * kpc) / 1e9
        breached_asset_usd_b = (breached_pop_country * kpc) / 1e9
        breached_share = (breached_pop_country / total_pop) if total_pop else 0
        rows.append(dict(
            country=name,
            total_pop_M=total_pop / 1e6,
            breached_pop_M=breached_pop_country / 1e6,
            breached_pop_share=breached_share,
            capital_per_capita_usd=kpc,
            total_asset_usd_b=total_asset_usd_b,
            breached_asset_usd_b=breached_asset_usd_b,
            n_cells=n_cells,
            n_breached_cells=n_breached_cells,
        ))

    df = pd.DataFrame(rows).sort_values("breached_asset_usd_b", ascending=False)
    out_csv = OUT_DIR / "asset_value_at_risk_country.csv"
    df.to_csv(out_csv, index=False)

    global_breached_b = float(df["breached_asset_usd_b"].sum())
    global_total_b = float(df["total_asset_usd_b"].sum())
    print(f"\nwrote {out_csv.relative_to(REPO)} ({len(df)} countries)")
    print(f"global breached asset value = {global_breached_b/1000:.2f} USD trillion "
          f"({global_breached_b:.0f} USD billion)")
    print(f"global total asset value      = {global_total_b/1000:.2f} USD trillion")
    print(df.head(15)[
        ["country", "breached_asset_usd_b", "breached_pop_M",
         "breached_pop_share", "capital_per_capita_usd"]
    ].to_string(index=False))


if __name__ == "__main__":
    main()
