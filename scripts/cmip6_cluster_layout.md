# CMIP6 Multi-Model Ensemble — PIK Cluster Layout

Mirror: a CMIP6 ESGF mirror
Structure: `{CMIP,ScenarioMIP}/{institution}/{model}/{experiment}/{run}/Amon/{tas,pr}/`

## Model x Scenario Matrix

| # | Model | Institution (CMIP/SSP) | Run ID | SSP1-1.9 | SSP1-2.6 | SSP2-4.5 | SSP3-7.0 | SSP5-8.5 |
|---|-------|------------------------|--------|----------|----------|----------|----------|----------|
| 1 | ACCESS-CM2 | CSIRO-ARCCSS | r1i1p1f1 | - | x | x | x | x |
| 2 | ACCESS-ESM1-5 | CSIRO | r1i1p1f1 | - | x | x | x | x |
| 3 | AWI-CM-1-1-MR | AWI | r1i1p1f1 | - | x | x | x | x |
| 4 | BCC-CSM2-MR | BCC | r1i1p1f1 | - | x | x | x | x |
| 5 | CAMS-CSM1-0 | CAMS | r1i1p1f1 | x | x | x | x | x |
| 6 | CanESM5 | CCCma | r1i1p1f1 | x | x | x | x | x |
| 7 | CanESM5-CanOE | CCCma | r1i1p2f1 | - | x | x | x | x |
| 8 | CESM2-WACCM | NCAR | r1i1p1f1 | - | x | x | x | x |
| 9 | CNRM-CM6-1 | CNRM-CERFACS | r1i1p1f2 | - | x | x | x | x |
| 10 | CNRM-ESM2-1 | CNRM-CERFACS | r1i1p1f2 | x | x | x | x | x |
| 11 | EC-Earth3 | EC-Earth-Consortium | r1i1p1f1* | x | x | x | x | x |
| 12 | EC-Earth3-Veg | EC-Earth-Consortium | r1i1p1f1 | x | x | x | x | x |
| 13 | EC-Earth3-Veg-LR | EC-Earth-Consortium | r1i1p1f1 | x | x | x | x | x |
| 14 | FGOALS-f3-L | CAS | r1i1p1f1 | - | x | x | x | x |
| 15 | FGOALS-g3 | CAS | r1i1p1f1 | - | x | x | x | x |
| 16 | GFDL-ESM4 | NOAA-GFDL | r1i1p1f1 | x | x | x | x | x |
| 17 | INM-CM4-8 | INM | r1i1p1f1 | - | x | x | x | x |
| 18 | INM-CM5-0 | INM | r1i1p1f1 | - | x | x | x | x |
| 19 | IPSL-CM6A-LR | IPSL | r1i1p1f1 | x | x | x | x | x |
| 20 | MCM-UA-1-0 | UA | r1i1p1f2 | - | x | x | x | x |
| 21 | MIROC6 | MIROC | r1i1p1f1 | x | x | x | x | x |
| 22 | MIROC-ES2L | MIROC | r1i1p1f2 | x | x | x | x | x |
| 23 | MPI-ESM1-2-HR | MPI-M / DKRZ | r1i1p1f1 | - | x | x | x | x |
| 24 | MPI-ESM1-2-LR | MPI-M / DKRZ+MPI-M | r1i1p1f1 | - | x | x | x | x |
| 25 | MRI-ESM2-0 | MRI | r1i1p1f1 | x | x | x | x | x |
| 26 | NorESM2-LM | NCC | r1i1p1f1 | - | x | x | x | x |
| 27 | NorESM2-MM | NCC | r1i1p1f1 | - | x | x | x | x |
| 28 | UKESM1-0-LL | MOHC | r1i1p1f2 | x | x | x | x | x |

*EC-Earth3: ssp119 uses r4i1p1f1, ssp585 uses r101i1p1f1; historical r1i1p1f1 used for anomaly baseline.

## Per-SSP Model Counts

| Scenario | N models |
|----------|----------|
| SSP1-1.9 | 12 |
| SSP1-2.6 | 28 |
| SSP2-4.5 | 28 |
| SSP3-7.0 | 28 |
| SSP5-8.5 | 28 |

## Notes

- SSP1-1.9 is the bottleneck (12 models); other SSPs have 28 models each.
- MPI-ESM1-2-LR ScenarioMIP data split: ssp119 under DKRZ (ocean-only, excluded), ssp126-585 under MPI-M.
- FGOALS-g3 ssp119 has ocean-only data (Omon, no Amon); excluded from SSP1-1.9.
- Variables: tas (near-surface air temperature), pr (precipitation) from Amon (monthly atmosphere).
- Anomaly method: cdo timmean of 2041-2060 minus timmean of 1995-2014 historical baseline.
- ACCESS-ESM1-5 ssp585: r10i1p1f1 (no r1 available); CanESM5 ssp585: r10i1p1f1.
