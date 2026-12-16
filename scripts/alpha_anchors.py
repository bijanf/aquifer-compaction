"""Regional-alpha anchors: type, anchor and modelled rates, stored and recomputed alpha, fit flag,
leave-one-out error by type, alpha under other inelastic fractions, and the present-day rate under
the single factor, Gaussian-process field and polygon field. Inputs: anchor table and stored alpha
summaries. Output: alpha_anchors.json."""

from __future__ import annotations

import argparse
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from rasterio.enums import Resampling
from rasterio.warp import reproject
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel
from sklearn.preprocessing import StandardScaler

import common as c
from config import PREDICTORS_DIR

ALPHA_GLOBAL = 9.0
GP_ALPHA_MIN = 0.5
FRACTIONS = [0.05, 0.10, 0.15, 0.20, 0.30]
TYPE_NAMES = {
    "A": "A direct InSAR",
    "B": "B total depletion x inelastic fraction",
    "C_estimated": "C estimated direct InSAR",
    "C_drought_dominated": "other (drought dominated)",
}


def anchor_type(quality: str) -> str:
    return (
        "C_estimated"
        if quality == "C_estimated"
        else ("C_drought_dominated" if quality.startswith("C_drought") else quality[0])
    )


def geomean(x) -> float:
    return float(np.exp(np.mean(np.log(x))))


warnings.filterwarnings("ignore", category=UserWarning)
PREDICTOR_RASTERS = [
    "Normalized_clay_indicator.tif",
    "Global_Sediment_Thickness.tif",
    "nag_mean_annual_2000_2009_2km.tif",
    "Aridity_Index.tif",
]
GRID_LAT = np.linspace(89.75, -89.75, 360)
GRID_LON = np.linspace(-179.75, 179.75, 720)
GULF = "Gulf Coastal Plain (incl. Mississippi Embayment)"
HINDCAST_ALPHA = 9.014527714430017


def halfdeg_predictor(name: str) -> np.ndarray:
    """Predictor raster averaged onto the 0.5 degree grid (same reprojection as the stored fit)."""
    dst = np.full((360, 720), np.nan)
    with rasterio.open(PREDICTORS_DIR / name) as src:
        reproject(
            source=rasterio.band(src, 1),
            destination=dst,
            src_transform=src.transform,
            src_crs=src.crs,
            dst_transform=rasterio.transform.from_bounds(-180, -90, 180, 90, 720, 360),
            dst_crs="EPSG:4326",
            resampling=Resampling.average,
            src_nodata=src.nodata,
            dst_nodata=np.nan,
        )
    return dst


def design_matrix(fit: pd.DataFrame) -> np.ndarray:
    """Basin-box means of the four predictors plus centroid lon and lat, standardised."""
    preds = [halfdeg_predictor(n) for n in PREDICTOR_RASTERS]
    rows = []
    for r in fit.itertuples():
        ri = np.where((GRID_LAT >= r.lat_min) & (GRID_LAT <= r.lat_max))[0]
        ci = np.where((GRID_LON >= r.lon_min) & (GRID_LON <= r.lon_max))[0]
        rows.append(
            [float(np.nanmean(p[np.ix_(ri, ci)])) for p in preds] + [r.centroid_lon, r.centroid_lat]
        )
    return StandardScaler().fit_transform(np.array(rows))


def loo_predictions(x: np.ndarray, y_log: np.ndarray) -> np.ndarray:
    """Leave-one-out predicted alpha; kernel, restarts and random state as in the stored fit."""
    kernel = ConstantKernel(1.0, (0.01, 100.0)) * Matern(
        length_scale=1.0, length_scale_bounds=(0.1, 50.0), nu=1.5
    ) + WhiteKernel(noise_level=0.1, noise_level_bounds=(1e-4, 1.0))
    out = np.empty(len(y_log))
    for i in range(len(y_log)):
        m = np.arange(len(y_log)) != i
        gp = GaussianProcessRegressor(
            kernel=kernel, alpha=1e-6, normalize_y=True, n_restarts_optimizer=10, random_state=42
        ).fit(x[m], y_log[m])
        out[i] = np.exp(gp.predict(x[i : i + 1])[0])
    return out


def factor(a, b):
    r = np.asarray(a) / np.asarray(b)
    return np.maximum(r, 1.0 / r)


def stats(x) -> dict:
    x = np.asarray(x, float)
    return dict(n=int(x.size), geomean=geomean(x), median=float(np.median(x)))


def benchmarks(tab: pd.DataFrame, obs: dict, loo: dict) -> dict:
    """Factor errors of the fitted field, the single global factor and the geometric mean of other basins.
    obs maps basin to its alpha, loo maps fit basins to the leave-one-out prediction."""
    names = list(tab.basin)
    fit = [n for n in names if n in loo]
    types = dict(zip(tab.basin, tab.type))
    groups = {
        "A_direct_InSAR_volume": [n for n in names if types[n] == "A"],
        "C_InSAR_rate_literature": [n for n in names if types[n] == "C_estimated"],
        "B_depletion_x_0.15_with_Murray-Darling": [
            n for n in names if types[n] in ("B", "C_drought_dominated")
        ],
        "all_14_in_fit": fit,
        "all_16": names,
    }
    const = {n: float(factor(obs[n], HINDCAST_ALPHA)) for n in names}
    field = {n: float(factor(loo[n], obs[n])) for n in fit}
    gm_fit = {
        n: float(factor(np.exp(np.mean([np.log(obs[m]) for m in fit if m != n])), obs[n]))
        for n in fit
    }
    gm_all = {
        n: float(factor(np.exp(np.mean([np.log(obs[m]) for m in names if m != n])), obs[n]))
        for n in fit
    }
    out = {
        "alpha_used": obs,
        "n_basins_field_beats_single_factor": int(sum(field[n] < const[n] for n in fit)),
        "n_basins_field_beats_geomean_of_others_in_fit": int(
            sum(field[n] < gm_fit[n] for n in fit)
        ),
        "groups": {},
    }
    for g, members in groups.items():
        fm = [n for n in members if n in fit]
        out["groups"][g] = dict(
            single_factor_all_members=stats([const[n] for n in members]),
            single_factor_fit_members=stats([const[n] for n in fm]) if fm else None,
            field_loo=stats([field[n] for n in fm]) if fm else None,
            geomean_of_other_fit_basins=stats([gm_fit[n] for n in fm]) if fm else None,
            geomean_of_all_other_basins=stats([gm_all[n] for n in fm]) if fm else None,
        )
    out["per_basin"] = {
        n: dict(
            single_factor=const[n],
            field_loo=field.get(n),
            geomean_other_fit=gm_fit.get(n),
            geomean_all_other=gm_all.get(n),
        )
        for n in names
    }
    return out


IRAN = "Iran Central Plateau"
IRAN_CORRECTED_ALPHA = (
    HINDCAST_ALPHA * 1.737 / 1.197
)  # reference volume 1.737 km3/yr, modelled 1.197 km3/yr


def variant_summary(tab: pd.DataFrame, x: np.ndarray, fit_names: list, obs: dict) -> dict:
    """Leave-one-out refit and benchmarks for one set of anchor values."""
    pred = loo_predictions(x, np.log(np.array([obs[b] for b in fit_names])))
    bm = benchmarks(tab, obs, dict(zip(fit_names, pred)))
    a = [b for b in tab.basin if b in tab.basin[tab.type == "A"].values]
    vals = {"fit_14": [obs[b] for b in fit_names], "all_16": [obs[b] for b in tab.basin]}
    out = {
        "alpha_values": {k: obs[k] for k in (IRAN, GULF)},
        "benchmarks": bm,
        "regional_factors": {
            k: dict(min=float(min(v)), max=float(max(v)), geomean=geomean(v))
            for k, v in vals.items()
        },
        "type_A_single_factor_error": {b: float(factor(obs[b], HINDCAST_ALPHA)) for b in a},
        "type_A_predict_each_from_other": float(factor(*[obs[b] for b in a])),
    }
    return out


def refit_variants(tab: pd.DataFrame, raw: pd.DataFrame) -> dict:
    fit = raw[raw.alpha_reg >= GP_ALPHA_MIN].reset_index(drop=True)
    x = design_matrix(fit)
    base = dict(zip(tab.basin, tab.alpha_stored))
    gulf_fix = float(tab.set_index("basin").loc[GULF].alpha_recomputed)
    out = {
        "note": "Iran corrected = 9.0145 x 1.737 / 1.197 (reference volume corrected for a raster stored at one tenth); "
        "the anchor table is not edited; Iran 'stored' is the table value 1.5",
        "variants": {},
    }
    for iran, i_val in (("iran_stored", base[IRAN]), ("iran_corrected", IRAN_CORRECTED_ALPHA)):
        for gulf, g_val in (("gulf_stored", base[GULF]), ("gulf_corrected", gulf_fix)):
            obs = dict(base)
            obs[IRAN], obs[GULF] = i_val, g_val
            out["variants"][f"{iran}_{gulf}"] = variant_summary(tab, x, list(fit.basin), obs)
    return out


def modelled_volume_conventions(raw: pd.DataFrame, tab: pd.DataFrame, out_dir: Path) -> dict:
    """Modelled basin volume under three conventions and the factors implied by the 2010-2014 field.
    (a) stored raster (mm/yr) x whole cell area, (b) stored raster x eligible area,
    (c) 2010-2014 eligible-area volume field (WaterGAP2-2e, base case) from the cell-field file."""
    from scipy.stats import spearmanr

    fields = np.load(out_dir / "consolidation_cell_fields.npz")
    lat, lon = fields["lat_deg_north_to_south"], fields["lon_deg_west_to_east"]
    elig = np.nan_to_num(fields["eligible_area_km2"].astype(float))
    vol_c = np.nan_to_num(fields["watergap_s1_R0_rate_2010_2014_km3_per_yr"])
    with rasterio.open(c.PHYS / "hindcast" / "rate_2010_2014_mean_global_alpha9.tif") as src:
        a = src.read(1).astype(float)
        a = np.where((a == src.nodata) | ~np.isfinite(a), 0.0, a)
    whole = c.cell_area_m2() / 1e6
    v_a, v_b = a / 1e6 * whole, a / 1e6 * elig
    ref = {r.basin: r.konikow_factor_applied * r.V_anchor_km3_yr for r in raw.itertuples()}
    ref[IRAN] = 1.737
    rows = {}
    for r in raw.itertuples():
        m = np.outer(
            (lat >= r.lat_min) & (lat <= r.lat_max), (lon >= r.lon_min) & (lon <= r.lon_max)
        )
        va, vb, vc = float(v_a[m].sum()), float(v_b[m].sum()), float(vol_c[m].sum())
        rel = {
            k: (v - r.V_modelled_WGHM_km3_yr) / r.V_modelled_WGHM_km3_yr
            for k, v in (("a", va), ("b", vb), ("c", vc))
        }
        rows[r.basin] = dict(
            csv_modelled=r.V_modelled_WGHM_km3_yr,
            a_raster_whole_cell=va,
            b_raster_eligible=vb,
            c_field_2010_2014=vc,
            relative_difference_to_csv=rel,
            reference_volume=ref[r.basin],
            factor_under_c=(HINDCAST_ALPHA * ref[r.basin] / vc if vc > 0 else None),
        )
    types = dict(zip(tab.basin, tab.type))
    err = {
        b: float(factor(v["factor_under_c"], HINDCAST_ALPHA))
        for b, v in rows.items()
        if v["factor_under_c"]
    }
    groups = {
        "A": [b for b in err if types[b] == "A"],
        "C": [b for b in err if types[b] == "C_estimated"],
        "B_with_Murray-Darling": [b for b in err if types[b] in ("B", "C_drought_dominated")],
        "all_finite": list(err),
    }
    cells = elig > 0
    ok = cells & (vol_c > 0)
    return dict(
        rows=rows,
        single_factor_error_by_basin=err,
        single_factor_error_by_type={g: stats([err[b] for b in m]) for g, m in groups.items() if m},
        n_zero_modelled_loss_under_c=int(sum(v["c_field_2010_2014"] <= 0 for v in rows.values())),
        stored_raster_global_total=dict(
            eligible_area_km3_yr=float(v_b.sum()),
            whole_cell_km3_yr=float(v_a.sum()),
            field_c_total_km3_yr=float(vol_c.sum()),
            spearman_vs_field_c_eligible_cells=float(spearmanr(a[cells], vol_c[cells])[0]),
            spearman_vs_field_c_cells_with_positive_field=float(spearmanr(a[ok], vol_c[ok])[0]),
        ),
        note="raster unit taken as mm/yr (volume = value x 1e-6 x area in km2); Iran reference 1.737; Gaussian process not refitted",
    )


def refit_loo(tab: pd.DataFrame, raw: pd.DataFrame, stored: dict) -> dict:
    fit = raw[raw.alpha_reg >= GP_ALPHA_MIN].reset_index(drop=True)
    x = design_matrix(fit)
    obs = dict(zip(tab.basin, tab.alpha_stored))
    res = {
        "loo_source": "refitted here with the stored fit's settings (Matern nu=1.5 plus white noise, 10 restarts, "
        "random_state 42, standardised log alpha target); stored values used only for comparison"
    }
    versions = {"stored_gulf_1.06": obs}
    gulf = tab.set_index("basin").loc[GULF]
    obs_fix = dict(obs)
    obs_fix[GULF] = float(gulf.alpha_recomputed)
    versions["gulf_9.48"] = obs_fix
    for name, o in versions.items():
        pred = loo_predictions(x, np.log(np.array([o[b] for b in fit.basin])))
        loo = dict(zip(fit.basin, pred))
        entry = dict(loo_predicted_alpha=loo, **benchmarks(tab, o, loo))
        if name == "stored_gulf_1.06":
            rel = [
                abs(loo[b] - stored[b]["predicted_alpha"]) / stored[b]["predicted_alpha"]
                for b in fit.basin
            ]
            entry["max_relative_difference_to_stored_loo"] = float(max(rel))
        res[name] = entry
    a = tab[tab.type == "A"]
    res["type_A_predict_each_from_other"] = {
        "factor_error_stored_alpha": float(factor(*a.alpha_stored.values)),
        "factor_error_recomputed_alpha": float(factor(*a.alpha_recomputed.values)),
        "basins": list(a.basin),
    }
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=c.DEFAULT_OUT)
    args = ap.parse_args()
    df = pd.read_csv(c.REPO / "data" / "basin_alpha_anchors.csv")
    loo = {
        b["basin"]: b
        for b in json.loads((c.PHYS / "alpha_field_summary.json").read_text())["loocv"]["per_basin"]
    }
    rows = []
    for r in df.itertuples():
        t = anchor_type(r.quality)
        row = dict(
            basin=r.basin,
            type=t,
            anchor_rate_km3_yr=r.V_anchor_km3_yr,
            modelled_raw_rate_km3_yr=r.V_modelled_WGHM_km3_yr,
            inelastic_fraction_applied=r.konikow_factor_applied,
            alpha_stored=r.alpha_reg,
            alpha_recomputed=ALPHA_GLOBAL
            * r.konikow_factor_applied
            * r.V_anchor_km3_yr
            / r.V_modelled_WGHM_km3_yr,
            used_in_gp_fit=bool(r.alpha_reg >= GP_ALPHA_MIN),
        )
        if r.basin in loo:
            row.update(
                loo_predicted_alpha=loo[r.basin]["predicted_alpha"],
                loo_factor_error=loo[r.basin]["factor_error"],
            )
        if r.konikow_factor_applied != 1.0:
            row["alpha_by_inelastic_fraction"] = {
                str(f): ALPHA_GLOBAL * f * r.V_anchor_km3_yr / r.V_modelled_WGHM_km3_yr
                for f in FRACTIONS
            }
        rows.append(row)
    tab = pd.DataFrame(rows)
    summ = {}
    for t, g in list(tab[tab.used_in_gp_fit].groupby("type")) + [("all", tab[tab.used_in_gp_fit])]:
        fe = g.loo_factor_error.values
        summ[t] = dict(
            n=len(fe), geomean_factor_error=geomean(fe), median_factor_error=float(np.median(fe))
        )
    head = json.loads((c.PHYS / "regional_alpha_headline.json").read_text())
    gp = json.loads((c.PHYS / "headline_under_alpha_field.json").read_text())
    base_rate = json.loads((c.PHYS / "hindcast" / "hindcast_ensemble_summary.json").read_text())[
        "calibrated_rate_2010_2014_km3_yr"
    ]
    rate = dict(
        single_global_alpha_km3_yr=base_rate,
        gaussian_process_field_ratio=gp["hindcast_rate_2010_2014"]["ratio"],
        gaussian_process_field_km3_yr=base_rate * gp["hindcast_rate_2010_2014"]["ratio"],
        polygon_field_ratio=head["hindcast_present_day_rate"]["ratio"],
        polygon_field_km3_yr=base_rate * head["hindcast_present_day_rate"]["ratio"],
        note="ratios are of period-mean rate rasters (cumulative / 113 years), applied to the 17 km3/yr calibrated rate",
    )
    refit = refit_loo(tab, df, loo)
    c.write_json(
        args.out / "alpha_anchors.json",
        dict(
            anchors=rows,
            factor_error_summary_gp_anchors=summ,
            type_labels=TYPE_NAMES,
            present_day_rate=rate,
            loo_source_of_columns_above="read from the stored alpha_field_summary.json (not refitted)",
            loo_refit=refit,
            loo_refit_iran_gulf_variants=refit_variants(tab, df),
            modelled_volume_conventions=modelled_volume_conventions(df, tab, args.out),
        ),
    )


if __name__ == "__main__":
    main()
