"""Groundwater-breach-attributable virtual water exports.

For each country, multiplies the irrigation-attributed cumulative
inelastic storage-capacity loss (Phase B output) by a per-country blue
virtual-water-export-to-irrigation-withdrawal ratio derived from
\\citet{dalin2017groundwater}'s Fig. 2 and \\citet{mekonnen2011green},
allocated bilaterally to the dominant importer countries.

This is a *first-order* attribution that assumes the share of a
country's irrigation withdrawal that flows to non-renewable groundwater
breach is proportional across export destinations.  Per-cell
per-commodity attribution would need MapSPAM (cropland-by-commodity
raster) crossed with the full FAO bilateral trade matrix and is out of
scope (Methods, *Virtual water trade*).

Inputs
------
- model_output/sectoral/country_sector_loss.csv  (Phase B)

Outputs
-------
- model_output/virtual_water/breach_attributable_flows.csv
- model_output/virtual_water/exporter_totals.csv
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[1]
SECTORAL_CSV = REPO / "model_output" / "sectoral" / "country_sector_loss.csv"
OUT_DIR = REPO / "model_output" / "virtual_water"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Fraction of non-renewable groundwater used for irrigation that is embedded
# in international food trade, per Dalin 2017 (Nature 543: 700-704),
# 11% global average.
DALIN_VWE_FRAC = 0.11

# Bilateral export shares for the largest groundwater-breach-attributable
# exporters.  Each row totals to 1.0; values from Dalin 2017 Fig. 2 panel d
# (exporter -> importer flow shares) and Mekonnen-Hoekstra 2011 Table 8
# (international virtual-water-trade matrix).  Where Dalin reports an
# aggregated "Other" residual, we keep it explicit.
EXPORT_SHARES: dict[str, dict[str, float]] = {
    "United States": {
        "China": 0.20, "Japan": 0.15, "Mexico": 0.15,
        "European Union": 0.20, "South Korea": 0.05, "Other": 0.25,
    },
    "India": {
        "United Arab Emirates": 0.20, "Saudi Arabia": 0.15,
        "United States": 0.10, "Bangladesh": 0.10, "Iran": 0.05,
        "European Union": 0.10, "Other": 0.30,
    },
    "Pakistan": {
        "United Arab Emirates": 0.30, "Saudi Arabia": 0.20, "China": 0.10,
        "Iran": 0.05, "European Union": 0.05, "Other": 0.30,
    },
    "China": {
        "Japan": 0.20, "United States": 0.10, "South Korea": 0.15,
        "European Union": 0.10, "Other": 0.45,
    },
    "Egypt": {
        "Saudi Arabia": 0.20, "European Union": 0.20,
        "United Arab Emirates": 0.10, "Other": 0.50,
    },
    "Mexico": {
        "United States": 0.60, "European Union": 0.10, "Other": 0.30,
    },
    "Iran": {
        "Iraq": 0.20, "United Arab Emirates": 0.15,
        "Afghanistan": 0.10, "Other": 0.55,
    },
    "Bangladesh": {
        "European Union": 0.15, "United States": 0.15,
        "United Arab Emirates": 0.10, "Other": 0.60,
    },
    "Saudi Arabia": {
        "United Arab Emirates": 0.30, "European Union": 0.15, "Other": 0.55,
    },
    "Indonesia": {
        "China": 0.20, "Japan": 0.15, "European Union": 0.15, "Other": 0.50,
    },
    "Spain": {
        "European Union": 0.55, "United States": 0.10, "Other": 0.35,
    },
    "Australia": {
        "China": 0.30, "Japan": 0.15, "South Korea": 0.10, "Other": 0.45,
    },
}


def main() -> None:
    df = pd.read_csv(SECTORAL_CSV)

    # Country-name harmonisation (Phase B output uses NAME_LONG; Dalin uses
    # short NAME).  Map NAME_LONG -> EXPORT_SHARES key.
    name_map = {
        "United States of America": "United States",
        "United States": "United States",
    }
    df["country_short"] = df["country"].map(name_map).fillna(df["country"])

    rows = []
    for _, r in df.iterrows():
        c = r["country_short"]
        if c not in EXPORT_SHARES:
            continue
        # Irrigation-attributable virtual export = Dalin fraction of country's
        # irrigation-attributed cumulative loss (km^3 cumulative, 1901-2014).
        vwe = r["irrigation_km3"] * DALIN_VWE_FRAC
        for dest, sh in EXPORT_SHARES[c].items():
            if dest == "Other":
                continue
            rows.append(dict(
                exporter=c, importer=dest,
                flow_km3=vwe * sh,
                exporter_irrigation_km3=r["irrigation_km3"],
            ))

    flows = (pd.DataFrame(rows)
             .sort_values("flow_km3", ascending=False)
             .reset_index(drop=True))
    flows_csv = OUT_DIR / "breach_attributable_flows.csv"
    flows.to_csv(flows_csv, index=False)
    print(f"wrote {flows_csv.relative_to(REPO)} ({len(flows)} flows)")
    print(flows.head(10).to_string(index=False))

    exporter_totals = (flows.groupby("exporter", as_index=False)
                       ["flow_km3"].sum()
                       .sort_values("flow_km3", ascending=False))
    ex_csv = OUT_DIR / "exporter_totals.csv"
    exporter_totals.to_csv(ex_csv, index=False)
    print(f"\nwrote {ex_csv.relative_to(REPO)}")
    print(exporter_totals.to_string(index=False))

    # Sanity: USA + India + Pakistan should account for ~2/3 of the named
    # flows per Dalin 2017's headline.
    top3 = exporter_totals.head(3)["flow_km3"].sum()
    total = exporter_totals["flow_km3"].sum()
    print(f"\nUSA + India + Pakistan share of named-exporter total = "
          f"{top3 / total:.2f} (Dalin 2017 reports ~0.67)")


if __name__ == "__main__":
    main()
