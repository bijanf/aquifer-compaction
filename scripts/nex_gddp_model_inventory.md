# NEX-GDDP-CMIP6 model inventory (N4b v3)

Inventory of the 35 GCM directories available under the public-read S3 bucket
`s3://nex-gddp-cmip6/NEX-GDDP-CMIP6/` (probed 2026-04-16 via `s3fs` anonymous
access). Bucket serves daily bias-adjusted `{tas, pr, tasmax, tasmin, ...}` at
0.25 degree global resolution (lat 600 x lon 1440) as one NetCDF per year per
variable per scenario.

## Inclusion criterion

Purely data-availability (no performance-based culling). A GCM is **kept**
iff:

1. `historical` carries both `tas` and `pr` across the reference window
   1995-2014 (20 years each).
2. All three scenarios `ssp126`, `ssp370`, `ssp585` are present with both
   `tas` and `pr` covering the projection window 2041-2060.

For each GCM the first (and usually only) realization under the scenario
directory is adopted. Historical and SSP realizations agree within each
dropped/kept model (e.g. `r1i1p1f1` for GFDL-ESM4, `r1i1p1f2` for UKESM1-0-LL).

## Kept models (N_models = 28)

| GCM               | historical | ssp126     | ssp370     | ssp585     |
|-------------------|------------|------------|------------|------------|
| ACCESS-CM2        | r1i1p1f1   | r1i1p1f1   | r1i1p1f1   | r1i1p1f1   |
| ACCESS-ESM1-5     | r1i1p1f1   | r1i1p1f1   | r1i1p1f1   | r1i1p1f1   |
| BCC-CSM2-MR       | r1i1p1f1   | r1i1p1f1   | r1i1p1f1   | r1i1p1f1   |
| CESM2             | r4i1p1f1   | r4i1p1f1   | r4i1p1f1   | r4i1p1f1   |
| CMCC-CM2-SR5      | r1i1p1f1   | r1i1p1f1   | r1i1p1f1   | r1i1p1f1   |
| CMCC-ESM2         | r1i1p1f1   | r1i1p1f1   | r1i1p1f1   | r1i1p1f1   |
| CNRM-CM6-1        | r1i1p1f2   | r1i1p1f2   | r1i1p1f2   | r1i1p1f2   |
| CNRM-ESM2-1       | r1i1p1f2   | r1i1p1f2   | r1i1p1f2   | r1i1p1f2   |
| CanESM5           | r1i1p1f1   | r1i1p1f1   | r1i1p1f1   | r1i1p1f1   |
| EC-Earth3         | r1i1p1f1   | r1i1p1f1   | r1i1p1f1   | r1i1p1f1   |
| EC-Earth3-Veg-LR  | r1i1p1f1   | r1i1p1f1   | r1i1p1f1   | r1i1p1f1   |
| FGOALS-g3         | r3i1p1f1   | r3i1p1f1   | r3i1p1f1   | r3i1p1f1   |
| GFDL-ESM4         | r1i1p1f1   | r1i1p1f1   | r1i1p1f1   | r1i1p1f1   |
| GISS-E2-1-G       | r1i1p1f2   | r1i1p1f2   | r1i1p1f2   | r1i1p1f2   |
| IITM-ESM          | r1i1p1f1   | r1i1p1f1   | r1i1p1f1   | r1i1p1f1   |
| INM-CM4-8         | r1i1p1f1   | r1i1p1f1   | r1i1p1f1   | r1i1p1f1   |
| INM-CM5-0         | r1i1p1f1   | r1i1p1f1   | r1i1p1f1   | r1i1p1f1   |
| IPSL-CM6A-LR      | r1i1p1f1   | r1i1p1f1   | r1i1p1f1   | r1i1p1f1   |
| KACE-1-0-G        | r1i1p1f1   | r1i1p1f1   | r1i1p1f1   | r1i1p1f1   |
| MIROC-ES2L        | r1i1p1f2   | r1i1p1f2   | r1i1p1f2   | r1i1p1f2   |
| MIROC6            | r1i1p1f1   | r1i1p1f1   | r1i1p1f1   | r1i1p1f1   |
| MPI-ESM1-2-HR     | r1i1p1f1   | r1i1p1f1   | r1i1p1f1   | r1i1p1f1   |
| MPI-ESM1-2-LR     | r1i1p1f1   | r1i1p1f1   | r1i1p1f1   | r1i1p1f1   |
| MRI-ESM2-0        | r1i1p1f1   | r1i1p1f1   | r1i1p1f1   | r1i1p1f1   |
| NorESM2-LM        | r1i1p1f1   | r1i1p1f1   | r1i1p1f1   | r1i1p1f1   |
| NorESM2-MM        | r1i1p1f1   | r1i1p1f1   | r1i1p1f1   | r1i1p1f1   |
| TaiESM1           | r1i1p1f1   | r1i1p1f1   | r1i1p1f1   | r1i1p1f1   |
| UKESM1-0-LL       | r1i1p1f2   | r1i1p1f2   | r1i1p1f2   | r1i1p1f2   |

## Dropped models (N = 7)

No performance-based culling is applied (this is a global study — filtering
would introduce selection bias). Drops are purely for missing SSP coverage:

| GCM                | Drop reason                                              |
|--------------------|----------------------------------------------------------|
| CESM2-WACCM        | ssp126 absent; ssp370 absent (only ssp585 published).    |
| GFDL-CM4           | ssp126 absent; ssp370 absent (only ssp585 published).    |
| GFDL-CM4_gr2       | ssp126 absent; ssp370 absent (alt grid of GFDL-CM4).     |
| HadGEM3-GC31-LL    | ssp370 absent.                                           |
| HadGEM3-GC31-MM    | ssp370 absent.                                           |
| KIOST-ESM          | ssp370 absent.                                           |
| NESM3              | ssp370 absent.                                           |

## Machine-readable form

The per-GCM year-coverage list is persisted to
`$MR_GWASSER_DATA (default ./data)/nex_gddp/inventory.json` (gitignored
cache).

## Final count

**N_models = 28** GCMs carry NEX-GDDP-CMIP6 daily `{tas, pr}` bias-adjusted
fields over 1995-2014 AND 2041-2060 under SSP126, SSP370, and SSP585
simultaneously. This is the ensemble used in Step 5 (stage anomalies) and
Step 6/7 (run NEX-GDDP climate-only cascade branch).
