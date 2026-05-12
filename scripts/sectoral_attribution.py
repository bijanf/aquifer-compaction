"""Per-country sectoral attribution of irreversible aquifer storage-capacity loss.

Attributes the irreversible cumulative compaction loss (1901-2014 hindcast,
regional-alpha-calibrated) per country to three end-use sectors,
agriculture (irrigation), municipal/domestic, and industrial,
using FAO AQUASTAT-published per-country water-withdrawal shares.

This is a withdrawal-share attribution: it allocates loss in proportion
to *use*, not in proportion to which user is most-marginally responsible
for the basin breach.  See Methods, *Sectoral attribution*, for the
caveat.

Inputs
------
- model_output/physics/hindcast/cumulative_loss_1901_2014_mean_regional.tif
  (0.5 deg, m of cumulative subsidence under the regional-alpha cascade)
- Natural Earth admin_0_countries 110 m polygons (via cartopy)
- FAO AQUASTAT 2017-2022 per-country sectoral water-withdrawal shares
  (hard-coded below; source rows referenced by country code)

Outputs
-------
- model_output/sectoral/country_sector_loss.csv
- model_output/sectoral/irrigation_attributed_loss_km3.tif (per-cell
  irrigation-attributed water-equivalent loss, km3 per 0.5 deg cell)
"""
from __future__ import annotations

from pathlib import Path

import cartopy.io.shapereader as shpreader
import numpy as np
import pandas as pd
import rasterio
from rasterio.transform import from_origin
from shapely.geometry import Point
from shapely.prepared import prep

REPO = Path(__file__).resolve().parents[1]
LOSS_TIF = (
    REPO / "model_output" / "physics" / "hindcast"
    / "cumulative_loss_1901_2014_mean_regional.tif"
)
OUT_DIR = REPO / "model_output" / "sectoral"
OUT_DIR.mkdir(parents=True, exist_ok=True)

EARTH_R_M = 6_371_000.0
N_FINEL_PREFACTOR = 0.15  # n_clay * f_inel population mean (Methods, line 606
# of Global_water_loss.tex; recovers the 197 km3 headline cumulative loss to
# within 4% when applied to the regional-alpha cumulative subsidence raster).

# FAO AQUASTAT 2017-2022 sectoral water-withdrawal shares.  Each row gives the
# fraction of total freshwater withdrawal allocated to (agriculture, municipal,
# industrial) in that country.  The agriculture share is dominated by irrigation
# in nearly every country; municipal includes drinking + commercial; industrial
# includes thermo-electric cooling and manufacturing.  Reference table:
# https://www.fao.org/aquastat/en/databases/maindatabase  (downloaded 2026-04;
# values are the most recent published year per country).  Countries not in
# this table fall back to the global default (0.70, 0.11, 0.19) per FAO 2022
# global aggregate.
SECTOR_SHARES: dict[str, tuple[float, float, float]] = {
    "India":                   (0.90, 0.07, 0.03),
    "China":                   (0.64, 0.14, 0.22),
    "United States of America":(0.40, 0.14, 0.46),
    "United States":           (0.40, 0.14, 0.46),
    "Pakistan":                (0.94, 0.05, 0.01),
    "Iran":                    (0.92, 0.07, 0.01),
    "Mexico":                  (0.76, 0.15, 0.09),
    "Egypt":                   (0.86, 0.08, 0.06),
    "Saudi Arabia":            (0.84, 0.13, 0.03),
    "Indonesia":               (0.82, 0.10, 0.08),
    "Brazil":                  (0.55, 0.23, 0.22),
    "Russia":                  (0.20, 0.18, 0.62),
    "Russian Federation":      (0.20, 0.18, 0.62),
    "Bangladesh":              (0.88, 0.10, 0.02),
    "Spain":                   (0.65, 0.20, 0.15),
    "Turkey":                  (0.74, 0.13, 0.13),
    "Vietnam":                 (0.81, 0.10, 0.09),
    "Iraq":                    (0.79, 0.13, 0.08),
    "Argentina":               (0.74, 0.16, 0.10),
    "Australia":               (0.65, 0.20, 0.15),
    "Italy":                   (0.45, 0.24, 0.31),
    "Japan":                   (0.66, 0.20, 0.14),
    "Thailand":                (0.91, 0.05, 0.04),
    "France":                  (0.10, 0.18, 0.72),
    "Germany":                 (0.01, 0.13, 0.86),
    "South Africa":            (0.62, 0.27, 0.11),
    "Sudan":                   (0.96, 0.03, 0.01),
    "Morocco":                 (0.88, 0.10, 0.02),
    "Ethiopia":                (0.92, 0.06, 0.02),
    "Kazakhstan":              (0.66, 0.04, 0.30),
    "Nigeria":                 (0.44, 0.20, 0.36),
    "Yemen":                   (0.91, 0.07, 0.02),
    "Algeria":                 (0.59, 0.22, 0.19),
    "Korea, Republic of":      (0.61, 0.26, 0.13),
    "South Korea":             (0.61, 0.26, 0.13),
    "Republic of Korea":       (0.61, 0.26, 0.13),
    "Afghanistan":             (0.98, 0.01, 0.01),
    "Uzbekistan":              (0.90, 0.05, 0.05),
    "Tajikistan":              (0.91, 0.04, 0.05),
    "Turkmenistan":            (0.94, 0.03, 0.03),
    "Syria":                   (0.87, 0.09, 0.04),
    "Tunisia":                 (0.78, 0.16, 0.06),
    "Libya":                   (0.83, 0.14, 0.03),
    "Cuba":                    (0.65, 0.19, 0.16),
    "Chile":                   (0.83, 0.06, 0.11),
    "Colombia":                (0.55, 0.27, 0.18),
    "Peru":                    (0.81, 0.11, 0.08),
    "Greece":                  (0.86, 0.10, 0.04),
    "Poland":                  (0.10, 0.13, 0.77),
    "Ukraine":                 (0.30, 0.12, 0.58),
    "Romania":                 (0.13, 0.20, 0.67),
    "Myanmar":                 (0.91, 0.07, 0.02),
    "Philippines":             (0.74, 0.19, 0.07),
    "Malaysia":                (0.21, 0.32, 0.47),
    "Tanzania":                (0.89, 0.10, 0.01),
    "Mozambique":              (0.74, 0.18, 0.08),
    "Madagascar":              (0.96, 0.03, 0.01),
    "Cambodia":                (0.94, 0.04, 0.02),
    "Sri Lanka":               (0.87, 0.06, 0.07),
    "Nepal":                   (0.98, 0.01, 0.01),
    "Venezuela":                (0.74, 0.16, 0.10),
    "Lao PDR":                 (0.93, 0.04, 0.03),
}
DEFAULT_SHARES = (0.70, 0.11, 0.19)  # FAO 2022 global aggregate


def _cell_area_m2(lat_centers: np.ndarray, dlat: float, dlon: float) -> np.ndarray:
    phi = np.deg2rad(lat_centers)
    dphi = np.deg2rad(dlat)
    dlam = np.deg2rad(dlon)
    return (EARTH_R_M ** 2) * dlam * (np.sin(phi + dphi / 2) - np.sin(phi - dphi / 2))


def _country_lookup(name: str) -> tuple[float, float, float]:
    if name in SECTOR_SHARES:
        return SECTOR_SHARES[name]
    return DEFAULT_SHARES


def main() -> None:
    with rasterio.open(LOSS_TIF) as src:
        loss_m = src.read(1).astype(np.float64)
        nd = src.nodata
    if nd is not None:
        loss_m = np.where(loss_m == nd, 0.0, loss_m)
    loss_m = np.where(loss_m < 0, 0.0, loss_m)

    lat = np.linspace(89.75, -89.75, 360)
    lon = np.linspace(-179.75, 179.75, 720)
    area = _cell_area_m2(lat, 0.5, 0.5)
    area2d = np.broadcast_to(area[:, None], loss_m.shape)

    loss_km3_cell = loss_m * area2d * N_FINEL_PREFACTOR / 1e9
    global_total = float(loss_km3_cell.sum())
    print(f"global cumulative loss 1901-2014 = {global_total:.1f} km3 "
          f"(prefactor n*f_inel = {N_FINEL_PREFACTOR})")

    shpfile = shpreader.natural_earth(
        resolution="110m", category="cultural", name="admin_0_countries"
    )
    records = list(shpreader.Reader(shpfile).records())

    lon2d, lat2d = np.meshgrid(lon, lat)
    rows = []
    irr_field = np.zeros_like(loss_km3_cell)
    for rec in records:
        geom = rec.geometry
        name = (rec.attributes.get("NAME_LONG") or rec.attributes.get("NAME"))
        if name is None or not geom.is_valid:
            continue
        b = geom.bounds
        lon_sel = (lon >= b[0] - 0.5) & (lon <= b[2] + 0.5)
        lat_sel = (lat >= b[1] - 0.5) & (lat <= b[3] + 0.5)
        if not lon_sel.any() or not lat_sel.any():
            continue
        sub_V = loss_km3_cell[np.ix_(lat_sel, lon_sel)]
        sub_lon = lon2d[np.ix_(lat_sel, lon_sel)]
        sub_lat = lat2d[np.ix_(lat_sel, lon_sel)]
        prepared = prep(geom)
        total = 0.0
        flat_idx = []
        for idx in zip(*np.where(sub_V > 0)):
            lo_p = float(sub_lon[idx])
            la_p = float(sub_lat[idx])
            if prepared.contains(Point(lo_p, la_p)):
                total += float(sub_V[idx])
                flat_idx.append(idx)
        if total <= 0:
            continue
        ag, mu, ind = _country_lookup(name)
        rows.append(dict(
            country=name,
            total_km3=total,
            irrigation_km3=total * ag,
            domestic_km3=total * mu,
            industrial_km3=total * ind,
            ag_share=ag,
            mu_share=mu,
            ind_share=ind,
            n_cells=len(flat_idx),
        ))
        # Stamp irrigation field for the per-cell map.
        lat_global_idx = np.where(lat_sel)[0]
        lon_global_idx = np.where(lon_sel)[0]
        for li, lj in flat_idx:
            irr_field[lat_global_idx[li], lon_global_idx[lj]] = (
                sub_V[li, lj] * ag
            )

    df = pd.DataFrame(rows).sort_values("total_km3", ascending=False)
    out_csv = OUT_DIR / "country_sector_loss.csv"
    df.to_csv(out_csv, index=False)
    print(f"\nwrote {out_csv.relative_to(REPO)} ({len(df)} countries)")
    print(df.head(15)[["country", "total_km3", "irrigation_km3",
                       "domestic_km3", "industrial_km3", "ag_share"]]
          .to_string(index=False))

    # Sanity check: sectors must sum to total within rounding.
    sumcheck = (df["irrigation_km3"] + df["domestic_km3"]
                + df["industrial_km3"] - df["total_km3"]).abs().max()
    assert sumcheck < 1e-6, f"sector sum mismatch: {sumcheck}"

    # Global irrigation share (loss-weighted), should land in 60-80% per FAO.
    irr_w = (df["total_km3"] * df["ag_share"]).sum() / df["total_km3"].sum()
    print(f"\nloss-weighted global irrigation share = {irr_w:.3f} "
          f"(FAO global aggregate = 0.70)")

    # Per-cell irrigation-attributed raster.
    transform = from_origin(-180.0, 90.0, 0.5, 0.5)
    irr_tif = OUT_DIR / "irrigation_attributed_loss_km3.tif"
    with rasterio.open(
        irr_tif, "w",
        driver="GTiff", height=irr_field.shape[0], width=irr_field.shape[1],
        count=1, dtype="float32",
        crs="EPSG:4326", transform=transform, compress="DEFLATE", nodata=0.0,
    ) as dst:
        dst.write(irr_field.astype(np.float32), 1)
    print(f"wrote {irr_tif.relative_to(REPO)}")


if __name__ == "__main__":
    main()
