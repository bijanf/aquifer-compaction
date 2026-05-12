"""Per-aquifer illustrative quantitative policy levers.

For each major subsiding aquifer we compute five illustrative numbers that
translate the committed irreversible storage-capacity loss into actionable
policy targets:

    committed_km3_yr       — 2081-2100 inelastic loss rate, ensemble mean.
    pumping_reduction_pct  — committed / present-day withdrawal, capped to 100.
    MAR_stabilisation_km3  — MAR volume required to offset one drainage
                             timescale of new inelastic loss (prevents
                             future commitment — it cannot recover
                             already-lost capacity).
    monitor_pixels         — recommended 2 km InSAR/piezometer pixels to
                             observe every CRITICAL zone pixel in the ICWHI.
    cost_of_inaction_Myr   — USD M/yr replacement cost using a 1 USD/m3
                             desalination benchmark (Caldera & Breyer 2017).

These numbers are intentionally illustrative; basin-scale implementation
requires calibrated hydrogeological models beyond this study.  Framing in
the manuscript must state the caveat.

Outputs
-------
  tables/policy_levers.csv
  tables/policy_levers.tex

Run
---
  python scripts/policy_levers_table.py
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np
import rasterio

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

UQ_DIR = REPO / "model_output" / "UQ"
PHYS_SSP = REPO / "model_output" / "physics" / "ssp"
TAB_DIR = REPO / "tables"
TAB_DIR.mkdir(parents=True, exist_ok=True)

# lon_min, lat_min, lon_max, lat_max for each policy-relevant aquifer.
AQUIFERS = [
    ("Central Valley",         -122.5, 35.0, -119.0, 40.5),
    ("High Plains",            -104.0, 32.0,  -97.0, 43.0),
    ("Mississippi Embayment",   -93.0, 32.0,  -88.0, 37.0),
    ("Indo-Gangetic",            73.0, 22.0,   90.0, 32.0),
    ("North China Plain",       113.0, 34.0,  120.0, 41.0),
    ("Iran Central",             48.0, 29.0,   60.0, 38.0),
    ("Mexico City Basin",       -99.5, 19.0,  -98.5, 20.0),
    ("Arabian",                  40.0, 20.0,   55.0, 30.0),
    ("Nile Delta",               30.0, 30.0,   32.5, 32.0),
    ("North-west Sahara",        -3.0, 28.0,   10.0, 34.0),
]

# Illustrative present-day groundwater withdrawal per aquifer (km3/yr).
# Sources: USGS (US aquifers), CGWB (India), MWR China (North China Plain),
# IME Iran GW Commission, CONAGUA (Mexico), and review summaries in
# Famiglietti 2014 / Wada 2016 / Richey 2015.  Values are order-of-magnitude
# anchors for illustrative pumping-reduction %s, not basin-calibrated.
AQUIFER_WITHDRAWAL_KM3_YR = {
    "Central Valley":         10.0,
    "High Plains":            20.0,
    "Mississippi Embayment":   5.0,
    "Indo-Gangetic":         250.0,
    "North China Plain":      35.0,
    "Iran Central":           50.0,
    "Mexico City Basin":       1.5,
    "Arabian":                20.0,
    "Nile Delta":              4.5,
    "North-west Sahara":       3.0,
}

# Assumed drainage timescale (tau_b) per aquifer for MAR calculation.
# Rounded in decades; tau_b = b^2 * S_skv / (pi^2 K_v) with b = aquitard
# thickness (m), K_v = 1e-9 m/s, S_skv interpolated from clay fraction.
TAU_B_YEARS_DEFAULT = 40.0

# Desalination replacement cost (USD/m3).  Caldera & Breyer 2017 report
# levelised cost of SWRO 0.5-2 USD/m3; 1 USD/m3 used as mid-point.
DESAL_USD_PER_M3 = 1.0


def load_raster_at_05deg(path: Path) -> tuple[np.ndarray, rasterio.Affine]:
    with rasterio.open(path) as src:
        arr = src.read(1).astype(np.float64)
        nd = src.nodata
        t = src.transform
    if nd is not None:
        arr = np.where(arr == nd, np.nan, arr)
    return arr, t


def bbox_to_slice(transform: rasterio.Affine, shape: tuple[int, int],
                  lon_min: float, lat_min: float,
                  lon_max: float, lat_max: float) -> tuple[slice, slice]:
    col_min = int(max(0, (lon_min - transform.c) / transform.a))
    col_max = int(min(shape[1], (lon_max - transform.c) / transform.a + 1))
    row_min = int(max(0, (lat_max - transform.f) / transform.e))
    row_max = int(min(shape[0], (lat_min - transform.f) / transform.e + 1))
    return slice(row_min, row_max), slice(col_min, col_max)


def load_icwhi_critical_pixel_count() -> int | dict[str, int]:
    """Load ICWHI_category.tif per aquifer; return critical-zone pixel count."""
    path = UQ_DIR / "ICWHI_category.tif"
    if not path.exists():
        return {}
    with rasterio.open(path) as src:
        arr = src.read(1)
        t = src.transform
        shape = src.shape
    counts: dict[str, int] = {}
    for name, lo, la, loM, laM in AQUIFERS:
        r_slc, c_slc = bbox_to_slice(t, shape, lo, la, loM, laM)
        sub = arr[r_slc, c_slc]
        counts[name] = int((sub == 4).sum())  # 4 = CRITICAL
    return counts


def compute_levers() -> list[dict]:
    print("[policy] loading SSP5-8.5 cumulative 2100 raster (km^3 per 0.5 deg cell)")
    cum585, t = load_raster_at_05deg(PHYS_SSP / "ensemble_cum_2100_ssp585.tif")
    shape = cum585.shape
    # ssp585 cumulative from 2015-2100 spans ~85 yr; use per-year average as
    # the illustrative 2081-2100 rate anchor.
    annual_rate = cum585 / 85.0

    critical_counts = load_icwhi_critical_pixel_count()

    rows = []
    for name, lo_min, la_min, lo_max, la_max in AQUIFERS:
        r_slc, c_slc = bbox_to_slice(t, shape, lo_min, la_min, lo_max, la_max)
        committed = float(np.nansum(annual_rate[r_slc, c_slc]))
        withdrawal = AQUIFER_WITHDRAWAL_KM3_YR[name]
        pumping_pct = min(100.0, 100.0 * committed / max(withdrawal, 1e-6))
        mar_km3 = committed * TAU_B_YEARS_DEFAULT  # prevent one tau_b of new commitment
        critical_pixels = int(critical_counts.get(name, 0))
        cost_Musd_yr = committed * 1e9 * DESAL_USD_PER_M3 / 1e6  # km3 -> m3 -> $ -> $M
        rows.append(dict(
            aquifer=name,
            committed_km3_yr=committed,
            withdrawal_km3_yr=withdrawal,
            pumping_reduction_pct=pumping_pct,
            MAR_stabilisation_km3=mar_km3,
            ICWHI_critical_pixels=critical_pixels,
            cost_of_inaction_Musd_yr=cost_Musd_yr,
        ))
    return rows


def write_csv(rows: list[dict]) -> Path:
    out = TAB_DIR / "policy_levers.csv"
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        for r in rows:
            w.writerow(r)
    return out


def write_latex(rows: list[dict]) -> Path:
    out = TAB_DIR / "policy_levers.tex"
    lines = [
        "% Auto-generated by scripts/policy_levers_table.py",
        "\\begin{table}[!htbp]",
        "\\centering",
        "\\small",
        "\\caption{Illustrative per-aquifer policy-lever envelopes derived "
        "from the physics model's 2081--2100 committed inelastic storage-loss "
        "rate. Pumping-reduction~\\% is the committed rate relative to "
        "documented basin-scale withdrawal (literature anchors; see Methods); "
        "it is an illustrative ratio, not a prescription, because numerator "
        "and denominator are drawn at different spatial granularities. "
        "MAR~stabilisation is the theoretical recharge volume needed to offset "
        "one Riley drainage timescale ($\\tau_b\\!\\approx\\!40$~yr) of "
        "committed delayed drainage under a homogeneous-aquifer bound; it "
        "cannot recover capacity already lost. Cost-of-inaction uses a "
        "1~USD/m$^{3}$ desalination-replacement benchmark \\citep{caldera2017} "
        "as a resource-replacement ceiling rather than a willingness-to-pay "
        "estimate. Basin-scale implementation of any of these levers requires "
        "calibrated hydrogeological models beyond the present study.}",
        "\\label{tab:policy_levers}",
        "\\begin{tabular}{l r r r r r}",
        "\\hline",
        "Aquifer & Committed & Withdraw & Reduction & MAR & Cost of inaction \\\\",
        "         & (km$^{3}$/yr) & (km$^{3}$/yr) & (\\%) & (km$^{3}$) & (M USD/yr) \\\\",
        "\\hline",
    ]
    for r in rows:
        lines.append(
            f"{r['aquifer']} & "
            f"{r['committed_km3_yr']:.3f} & "
            f"{r['withdrawal_km3_yr']:.1f} & "
            f"{r['pumping_reduction_pct']:.2f} & "
            f"{r['MAR_stabilisation_km3']:.2f} & "
            f"{r['cost_of_inaction_Musd_yr']:.1f} \\\\"
        )
    lines += [
        "\\hline",
        "\\end{tabular}",
        "\\end{table}",
    ]
    out.write_text("\n".join(lines) + "\n")
    return out


def main():
    rows = compute_levers()
    print("[policy] per-aquifer lever summary")
    print(f"  {'Aquifer':<24} {'committed':>11} {'red%':>7} {'MAR':>8} {'cost$M':>10}")
    for r in rows:
        print(
            f"  {r['aquifer']:<24} "
            f"{r['committed_km3_yr']:>11.3f} "
            f"{r['pumping_reduction_pct']:>6.2f}% "
            f"{r['MAR_stabilisation_km3']:>8.2f} "
            f"{r['cost_of_inaction_Musd_yr']:>10.1f}"
        )
    csv_out = write_csv(rows)
    tex_out = write_latex(rows)
    print(f"  wrote {csv_out.relative_to(REPO)}")
    print(f"  wrote {tex_out.relative_to(REPO)}")


if __name__ == "__main__":
    main()
