# ISIMIP3b + WaterGAP2-2e schema notes (N4b cascade)

Probed 2026-04-16 on PIK cluster (`hpc`, login03) under
the public ISIMIP3b archive.

## Climate (bias-adjusted, daily)

Path template:
```
InputData/climate/atmosphere/bias-adjusted/global/daily/<scenario>/<GCM>/
  <gcm>_r1i1p1f1_w5e5_<scenario>_<var>_global_daily_<YYYY_YYYY>.nc
```
- Scenarios available: `historical`, `picontrol`, `ssp126`, `ssp370`, `ssp585`.
- GCMs (Tier-1 used here): `GFDL-ESM4`, `IPSL-CM6A-LR`, `MPI-ESM1-2-HR`,
  `MRI-ESM2-0`, `UKESM1-0-LL`.
- Grid: 0.5 deg (720 x 360), lat/lon in degrees, time `days since <start>`.
- Variables used: `tas` (K), `pr` (kg m-2 s-1).
- Global attribute `summary`:
  "CMIP6 daily output data bias-adjusted and statistically downscaled to
   0.5 degree horizontal resolution using **ISIMIP3BASD v2.5.0** and W5E5 v2.0"
- ISIMIP3BASD v2.5.0 is later than the v2.4.1-fix cut-off => OK, proceed.

## Population (gridded, SSP-consistent)

Path template:
```
InputData/socioeconomic/pop/<sspNsoc-adapt>/
  population_ssp<N>_30arcmin_annual_2015_2100.nc
```
- Used `ssp126soc-adapt`, `ssp370soc-adapt`, `ssp585soc-adapt` for 2050 pop,
  and `2015soc/population_2015soc_30arcmin_annual_2015_2100.nc` for the 2015
  baseline.
- Variable: `total-population` (and `rural-population`). Grid 0.5 deg, annual.

## WaterGAP2-2e groundwater demand

Path template:
```
OutputData/water_global/WaterGAP2-2e/<gcm-lower>/future/
  watergap2-2e_<gcm>_w5e5_<ssp>_2015soc_default_ptotwwgw_global_monthly_2015_2100.nc
```
- Variable: **`ptotwwgw`** ("Total Potential Water Withdrawal (all sectors)
  from groundwater resources"), units **kg m-2 s-1**, monthly, 0.5 deg.
- Only socioeconomic ensemble member available for SSPs is `2015soc`
  (socioeconomics fixed at 2015, climate varies per SSP). This means the
  cascade's demand leg is driven by climate-forced irrigation / electricity
  response, not by independent socioeconomic SSP storylines.
- Human-population growth is therefore added as a **separate multiplicative
  perturbation** on the `population_density` predictor from the ISIMIP3b
  SSP-soc-adapt gridded population product above. The two legs together
  reconstruct the full cascade: climate -> demand-per-capita, population
  -> n-people, product -> total groundwater withdrawal.

## Anomaly windows

- Future window: 2041-01-01 .. 2060-12-31 (monthly/annual mean).
- Present-day baseline: 1995-01-01 .. 2014-12-31 (from the corresponding
  `historical` files for tas/pr and WaterGAP historical runs for demand;
  population baseline is the 2015 year of `2015soc`).
- For `tas` we use an additive anomaly (Kelvin), converted to degC
  anomaly with the same sign (delta is a difference so offset cancels).
- For `pr` we use an additive anomaly then clip to >= 0 in the predictor
  units (mm/month, converted from kg/m2/s via `86400 * 30.4375`).
- For `ptotwwgw` we use a relative (multiplicative) anomaly because the
  absolute units (kg/m2/s) are not trivially comparable to the trained
  `net_abstraction` predictor's units.
