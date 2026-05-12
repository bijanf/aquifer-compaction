# Predictor lookup — clay fraction and confining-layer rasters

Documentation of the two predictor rasters that parameterise the spatially
varying storage-loss prefactor in `src/storage_loss_constants.py`
(N6 refactor; Nat Commun revision).

All predictor rasters live under `PREDICTORS_DIR` (resolved via
`config.py`). On the PIK cluster that is
the corresponding author's lab archive; the
local-cache mirror is `$MR_GWASSER_DATA (default ./data)/Predictors_full/`.

The full 22-layer on-disk stack (plus `Subsidence.tif` target) is:

```
Aridity_Index.tif                 Irrigated_Area_Density_meier.tif
Clay_200cm.tif                    NDWI.tif
Clay_Thickness.tif                Normalized_clay_indicator.tif
Confining_layers.tif              Population_Density.tif
EVI.tif                           River_distance.tif
Global_Sediment_Thickness.tif     Subsidence.tif       (target)
nag_mean_annual_2000_2009_2km.tif TRCLM_ET.tif
pet_trend_2013_2019.tif           TRCLM_precp.tif
ppt_trend_2013_2019.tif           TRCLM_RET.tif
tmax_trend_2013_2019.tif          TRCLM_soil.tif
tmin_trend_2013_2019.tif          TRCLM_Tmax.tif
```

The original Hasan 2023 stack was described as 27 predictors; five of the
original soil-clay depth layers (`Clay_30cm`, `Clay_60cm`, `Clay_100cm`,
etc. — see `plot_results.py:54`) were consolidated into `Clay_200cm` and
`Normalized_clay_indicator` before this branch was published. The 22 tifs
above are the layers actually in use by the RF.

## Clay fraction raster (used for porosity)

**File:** `Normalized_clay_indicator.tif`

- Range: 0.0 – 1.0 (median 0.010, p05 0.0, p95 0.443)
- Units: dimensionless; scaled fraction of clay in the aquitard column.
- Valid pixels (non-nodata): 35.5 M / 135 M global 0.02° grid.
- nodata: -9999.0, float32, 7500 × 18000 on a 0.02° regular lat/lon grid.
- Already used throughout the repo (`uq_quantile_rf.py:263`,
  `scripts/uq_*_continuous.py`, `plot_uq_figures.py:232`,
  `generate_figures.py:242`) as the canonical clay-fraction variable.

Porosity mapping (Freeze & Cherry 1979, Table 2.4 — pure sand n ≈ 0.30,
pure clay n ≈ 0.50):
```
n(clay) = 0.30 + 0.20 * clay_frac
```

Rationale for picking this file over `Clay_200cm` (0-74 % clay fraction
at 200 cm soil depth) and `Clay_Thickness` (0-35 m total clay-layer
thickness): `Normalized_clay_indicator` is the dimensionless [0,1]
variable intended by the original pipeline to represent the compressible
clay-dominated fraction of the aquitard system, which is the physical
quantity n(clay) requires. `Clay_200cm` captures only the topsoil; using
it would under-represent deep aquitards. `Clay_Thickness` has metres
units that would need an arbitrary rescale.

## Confining-layer raster (used for inelastic fraction)

**File:** `Confining_layers.tif`

- Values: binary {0, 1} (0 = unconfined, 1 = confined).
- Valid pixels (non-nodata): 29.4 M.
- nodata: -9999.0, float32, 7500 × 18000 on the same 0.02° grid.
- Same path conventions as above.

Inelastic-fraction mapping (Galloway 2011 — confined aquifers with
low-permeability aquitards accumulate non-recoverable compaction):
```
f_inel = 0.7   where Confining_layers == 1
f_inel = 0.3   elsewhere
```

## Resulting spatial prefactor

```
prefactor(pixel) = n(clay) * f_inel
```

Range of values (bounding cases):
- no clay, unconfined:   0.30 * 0.3 = 0.090
- no clay, confined:     0.30 * 0.7 = 0.210
- all clay, unconfined:  0.50 * 0.3 = 0.150
- all clay, confined:    0.50 * 0.7 = 0.350

Previous global scalar prefactor (0.5 * 0.4 = 0.20) sits at the median of
this spatial distribution, consistent with the fallback described in the
new docstring of `src/storage_loss_constants.py`.
