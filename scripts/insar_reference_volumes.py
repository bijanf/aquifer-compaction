"""InSAR reference volumes for Iran and California from the native rasters and the stored 2 km rasters.
Volumes are sums of rate times latitude-dependent pixel area, aggregated mass-conservingly to the 2 km
and 0.5 degree grids. The stored model-to-InSAR comparison is reproduced and repeated with the native
Iran observation. Output: insar_reference_volumes.json."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import rasterio
from rasterio.warp import Resampling, reproject
from scipy import stats

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from config import _CACHE, OUTPUT_DIR  # noqa: E402

R_EARTH = 6371008.8
ALPHA = 9.014527714430017
DEFAULT_OUT = Path(__file__).resolve().parents[1] / "data" / "analysis"
NATIVE_IR = _CACHE / "public_insar_IR" / "Iran_subsidence_rate.tif"
STORED_IR = _CACHE / "public_insar_IR" / "Subsidence_IR_continuous.tif"
STORED_CA = _CACHE / "public_insar_CA" / "Subsidence_CA_continuous.tif"
CELL_FIELDS = DEFAULT_OUT / "consolidation_cell_fields.npz"
ALPHA_JSON = DEFAULT_OUT / "preconsolidation_reference_sensitivity.json"
HINDCAST = OUTPUT_DIR / "physics" / "hindcast"
MODEL_TIFS = {
    "rate_2010_2014_mean": HINDCAST / "rate_2010_2014_mean.tif",
    "rate_2010_2014_mean_global_alpha9": HINDCAST / "rate_2010_2014_mean_global_alpha9.tif",
}
STORED_JSON = OUTPUT_DIR / "physics" / "validation" / "validate_insar.json"
BBOX = {"California": (-125.0, 32.0, -114.0, 42.0), "Iran": (44.0, 25.0, 64.0, 40.0)}
G2 = dict(lon0=44.0, lat0=40.0, res=0.02, nr=750, nc=1000)
G05 = dict(lon0=-180.0, lat0=90.0, res=0.5, nr=360, nc=720)


def pixel_area_m2(lat_n: np.ndarray, dlat: float, dlon: float) -> np.ndarray:
    """Spherical area of a dlon by dlat pixel whose northern edge is lat_n (degrees)."""
    n, s = np.deg2rad(lat_n), np.deg2rad(lat_n - dlat)
    return R_EARTH**2 * np.deg2rad(dlon) * (np.sin(n) - np.sin(s))


def cell_index(lat, lon, g):
    """Flat cell index of coordinates on grid g, or -1 outside the grid."""
    r = np.floor((g["lat0"] - lat) / g["res"]).astype(np.int64)
    c = np.floor((lon - g["lon0"]) / g["res"]).astype(np.int64)
    ok = (r >= 0) & (r < g["nr"]) & (c >= 0) & (c < g["nc"])
    return np.where(ok, r * g["nc"] + c, -1)


class Accum:
    """Per-cell sums of volume, valid rate, valid count and total count on one grid."""

    def __init__(self, g):
        n = g["nr"] * g["nc"]
        self.g, self.vol, self.rate, self.nval, self.nall = (
            g,
            np.zeros(n),
            np.zeros(n),
            np.zeros(n),
            np.zeros(n),
        )
        self.out_vol = 0.0

    def add(self, idx, valid, rate, vol):
        n = self.vol.size
        ins = idx >= 0
        self.out_vol += float(vol[valid & ~ins].sum())
        self.nall += np.bincount(idx[ins], minlength=n)
        v = valid & ins
        self.vol += np.bincount(idx[v], weights=vol[v], minlength=n)
        self.rate += np.bincount(idx[v], weights=rate[v], minlength=n)
        self.nval += np.bincount(idx[v], minlength=n)

    def shaped(self, a):
        return a.reshape(self.g["nr"], self.g["nc"])


def native_pass(path: Path, strip: int = 480) -> dict:
    """One windowed pass over the native raster; returns totals and per-cell accumulators."""
    a2, a05 = Accum(G2), Accum(G05)
    tot = dict(
        vol_all=0.0,
        vol_gt1=0.0,
        area_all=0.0,
        area_gt1=0.0,
        n_valid=0,
        n_neg=0,
        vmin=np.inf,
        vmax=-np.inf,
    )
    with rasterio.open(path) as src:
        tf, nd, h, w = src.transform, src.nodata, src.height, src.width
        lon = tf.c + (np.arange(w) + 0.5) * tf.a
        for r0 in range(0, h, strip):
            nr = min(strip, h - r0)
            arr = src.read(1, window=((r0, r0 + nr), (0, w))).astype(np.float32)
            lat_c = tf.f + (np.arange(r0, r0 + nr) + 0.5) * tf.e
            area = pixel_area_m2(lat_c - tf.e / 2, abs(tf.e), tf.a)[:, None] * np.ones((1, w))
            valid = np.isfinite(arr) & (arr != nd)
            vol = np.where(valid, arr, 0.0) / 100.0 * area / 1e9
            tot["vol_all"] += vol.sum()
            g1 = valid & (arr > 1.0)
            tot["vol_gt1"] += vol[g1].sum()
            tot["area_all"] += area[valid].sum() / 1e6
            tot["area_gt1"] += area[g1].sum() / 1e6
            tot["n_valid"] += int(valid.sum())
            tot["n_neg"] += int((valid & (arr < 0)).sum())
            if valid.any():
                tot["vmin"], tot["vmax"] = (
                    min(tot["vmin"], float(arr[valid].min())),
                    max(tot["vmax"], float(arr[valid].max())),
                )
            latg = np.broadcast_to(lat_c[:, None], arr.shape)
            long = np.broadcast_to(lon[None, :], arr.shape)
            for acc in (a2, a05):
                acc.add(
                    cell_index(latg, long, acc.g).ravel(),
                    valid.ravel(),
                    arr.ravel().astype(np.float64),
                    vol.ravel(),
                )
    return dict(totals=tot, g2=a2, g05=a05)


def read_tif(path: Path):
    with rasterio.open(path) as src:
        arr, nd = src.read(1).astype(np.float64), src.nodata
        arr[arr == nd] = np.nan
        return arr, src.transform, src.crs


def block_factor_check(acc: Accum, stored: np.ndarray) -> dict:
    """Native block mean divided by the stored 2 km value, nodata ignored and nodata taken as zero."""
    s = stored.ravel()
    nval, nall = acc.nval, acc.nall
    sel = np.isfinite(s) & (s > 0) & (nval > 0)
    f_valid = (acc.rate[sel] / nval[sel]) / s[sel]
    f_zero = (acc.rate[sel] / nall[sel]) / s[sel]
    full = sel & (nval == nall)
    f_full = (acc.rate[full] / nval[full]) / s[full]

    def q(x):
        return (
            dict(
                n=int(x.size),
                median=float(np.median(x)),
                p05=float(np.percentile(x, 5)),
                p95=float(np.percentile(x, 95)),
            )
            if x.size
            else dict(n=0)
        )

    return dict(
        blocks_with_stored_positive_and_native_valid=int(sel.sum()),
        nodata_ignored=q(f_valid),
        nodata_as_zero=q(f_zero),
        blocks_without_any_nodata_pixel=q(f_full),
        native_pixels_per_block_median=float(np.median(nall[sel])),
        valid_fraction_per_block_median=float(np.median(nval[sel] / nall[sel])),
        stored_cells_valid=int(np.isfinite(s).sum()),
        stored_cells_positive=int((s > 0).sum()),
        stored_cells_zero=int((s == 0).sum()),
    )


def cell_area_halfdeg() -> np.ndarray:
    lat_n = G05["lat0"] - G05["res"] * np.arange(G05["nr"])
    return np.broadcast_to(
        pixel_area_m2(lat_n, G05["res"], G05["res"])[:, None], (G05["nr"], G05["nc"])
    ).copy()


def bbox_window(tf, bbox, shape):
    w, s, e, n = bbox
    c0, r0 = ~tf * (w, n)
    c1, r1 = ~tf * (e, s)
    r0, r1 = max(0, int(np.floor(min(r0, r1)))), min(shape[0], int(np.ceil(max(r0, r1))))
    c0, c1 = max(0, int(np.floor(min(c0, c1)))), min(shape[1], int(np.ceil(max(c0, c1))))
    return slice(r0, r1), slice(c0, c1)


def block_average(arr: np.ndarray, factor: int) -> np.ndarray:
    h, w = (arr.shape[0] // factor) * factor, (arr.shape[1] // factor) * factor
    with np.errstate(all="ignore"):
        return np.nanmean(
            arr[:h, :w].reshape(h // factor, factor, w // factor, factor), axis=(1, 3)
        )


def stored_to_model_grid(path, clip: bool, ref_tf, ref_crs) -> np.ndarray:
    """Stored 2 km raster (cm/yr) to mm/yr, optional clipping of uplift, area-averaged to the model grid."""
    arr, tf, crs = read_tif(path)
    arr = (arr * 10.0).astype(np.float32)
    if clip:
        arr = np.where(arr > 0, arr, 0.0)
    dst = np.full((G05["nr"], G05["nc"]), np.nan, dtype=np.float32)
    reproject(
        source=arr,
        destination=dst,
        src_transform=tf,
        src_crs=crs,
        dst_transform=ref_tf,
        dst_crs=ref_crs,
        resampling=Resampling.average,
        src_nodata=np.nan,
        dst_nodata=np.nan,
    )
    return dst


def compare(model, obs, tf, bbox, area_cell, elig=None) -> dict:
    """Regional volumes at 0.5 degree and the 2 degree statistics, as in the stored comparison."""
    rs, cs = bbox_window(tf, bbox, model.shape)
    m, o, a = model[rs, cs], obs[rs, cs], area_cell[rs, cs]
    out = dict(
        model_km3_yr=float(np.nansum(m / 1000.0 * a) / 1e9),
        obs_km3_yr=float(np.nansum(o / 1000.0 * a) / 1e9),
    )
    out["ratio_model_over_obs"] = out["model_km3_yr"] / out["obs_km3_yr"]
    out["regional_factor"] = ALPHA * out["obs_km3_yr"] / out["model_km3_yr"]
    if elig is not None:
        out["model_eligible_area_km3_yr"] = float(np.nansum(m / 1000.0 * elig[rs, cs]) / 1e9)
    m2, o2 = block_average(m, 4), block_average(o, 4)
    k = np.isfinite(m2) & np.isfinite(o2) & (o2 > 0.05)
    rho = stats.spearmanr(m2[k], o2[k])[0] if k.sum() > 2 else float("nan")
    out["gate_2deg"] = dict(
        n_pairs=int(k.sum()),
        model_mean_mm_yr=float(m2[k].mean()),
        obs_mean_mm_yr=float(o2[k].mean()),
        spearman_rho=float(rho),
        relative_bias=float((m2[k].mean() - o2[k].mean()) / o2[k].mean()),
    )
    return out


def native_field(acc: Accum, area_cell: np.ndarray) -> np.ndarray:
    """Mass-conserving 0.5 degree rate (mm/yr): cell volume over cell area, nodata counted as zero."""
    vol = acc.shaped(acc.vol) * 1e9
    f = vol / area_cell * 1000.0
    return np.where(acc.shaped(acc.nall) > 0, f, np.nan).astype(np.float32)


def iran_volumes(res: dict) -> dict:
    t, a2, a05 = res["totals"], res["g2"], res["g05"]

    def in_iran(g):
        return float(g.vol.sum())

    return dict(
        unit="km3/yr",
        native_rate_units="cm/yr (raster metadata)",
        valid_pixels=t["n_valid"],
        rate_min_cm_yr=t["vmin"],
        rate_max_cm_yr=t["vmax"],
        negative_pixels=t["n_neg"],
        total_volume_all_valid=t["vol_all"],
        total_volume_above_1_cm_yr=t["vol_gt1"],
        area_valid_km2=t["area_all"],
        area_above_1_cm_yr_km2=t["area_gt1"],
        volume_on_stored_2km_grid=in_iran(a2),
        volume_outside_stored_2km_grid=a2.out_vol,
        volume_on_0p5deg_grid=in_iran(a05),
        volume_outside_0p5deg_grid=a05.out_vol,
    )


def read_model(path: Path):
    with rasterio.open(path) as src:
        model = src.read(1).astype(np.float32)
        model[model == src.nodata] = np.nan
        return model, src.transform, src.crs


def compare_region(name, model, tf, crs, native05, area_cell, elig, stored_json) -> dict:
    path = STORED_IR if name == "Iran" else STORED_CA
    d = dict(
        stored_json_regional_volume=stored_json.get(name, {}).get("regional_volume_km3_yr"),
        stored_json_gate_2deg=stored_json.get(name, {}).get("effective_res_2deg"),
    )
    d["stored_raster_uplift_set_to_zero"] = compare(
        model, stored_to_model_grid(path, True, tf, crs), tf, BBOX[name], area_cell, elig
    )
    if name == "California":
        d["stored_raster_uplift_kept_negative"] = compare(
            model, stored_to_model_grid(path, False, tf, crs), tf, BBOX[name], area_cell, elig
        )
        arr, _, _ = read_tif(path)
        d["fraction_of_valid_stored_pixels_negative"] = float((arr[np.isfinite(arr)] < 0).mean())
    else:
        d["native_observation_mass_conserving_0p5deg"] = compare(
            model, native05, tf, BBOX[name], area_cell, elig
        )
    return d


def grid05_transform():
    return rasterio.transform.from_bounds(-180, -90, 180, 90, G05["nc"], G05["nr"])


def stored_cell_volumes(path: Path, clip: bool):
    """Stored 2 km raster (cm/yr) summed to 0.5 degree cell volumes (km3/yr); footprint = any valid pixel."""
    with rasterio.open(path) as src:
        arr, tf, nd = src.read(1).astype(np.float64), src.transform, src.nodata
    valid = np.isfinite(arr) & (arr != nd)
    rows, cols = np.indices(arr.shape)
    lat, lon = tf.f + (rows + 0.5) * tf.e, tf.c + (cols + 0.5) * tf.a
    rate = np.where(valid, np.clip(arr, 0, None) if clip else arr, 0.0)
    vol = rate / 100.0 * pixel_area_m2(lat - tf.e / 2, abs(tf.e), tf.a) / 1e9
    idx = cell_index(lat, lon, G05).ravel()
    ok, n = idx >= 0, G05["nr"] * G05["nc"]
    v = np.bincount(idx[ok], weights=vol.ravel()[ok], minlength=n).reshape(G05["nr"], G05["nc"])
    cnt = np.bincount(idx[ok & valid.ravel()], minlength=n).reshape(G05["nr"], G05["nc"])
    return v, cnt > 0


def spearman_boot(m, o, n_boot=2000, seed=0):
    """Spearman rank correlation with a 95% bootstrap interval over cells."""
    if m.size < 3:
        return dict(n=int(m.size), rho=None)
    rng = np.random.default_rng(seed)
    r = [
        stats.spearmanr(m[i], o[i])[0]
        for i in (rng.integers(0, m.size, m.size) for _ in range(n_boot))
    ]
    lo, hi = np.nanpercentile(r, [2.5, 97.5])
    return dict(n=int(m.size), rho=float(stats.spearmanr(m, o)[0]), ci95=[float(lo), float(hi)])


def block_sum(a: np.ndarray, f: int = 4) -> np.ndarray:
    return a.reshape(a.shape[0] // f, f, a.shape[1] // f, f).sum(axis=(1, 3))


def cell_agreement(obs, foot, mod, elig, rs, cs, alpha) -> dict:
    """Cell-level comparison over the footprint cells inside the region window."""
    w = np.zeros_like(foot)
    w[rs, cs] = True
    f = foot & w
    o, m = obs[f], np.nan_to_num(mod[f])
    out = dict(
        footprint_cells=int(f.sum()),
        footprint_cells_eligible=int((f & (elig > 0)).sum()),
        obs_km3_yr=float(o.sum()),
        obs_inside_eligible_km3_yr=float(obs[f & (elig > 0)].sum()),
        obs_outside_eligible_km3_yr=float(obs[f & ~(elig > 0)].sum()),
        model_km3_yr=float(m.sum()),
        model_in_window_outside_footprint_km3_yr=float(np.nansum(mod[w & ~f])),
    )
    out["obs_share_inside_eligible_pct"] = (
        100 * out["obs_inside_eligible_km3_yr"] / out["obs_km3_yr"]
    )
    out["ratio_model_over_obs"] = out["model_km3_yr"] / out["obs_km3_yr"]
    out["implied_factor"] = alpha * out["obs_km3_yr"] / out["model_km3_yr"]
    out["obs_share_in_cells_with_zero_model_pct"] = 100 * float(o[m <= 0].sum() / o.sum())
    out["model_share_in_cells_with_zero_obs_pct"] = 100 * float(m[o <= 0].sum() / m.sum())
    out["spearman_cell"] = spearman_boot(m, o)
    bf = block_sum(f.astype(float)) > 0
    bo, bm = (
        block_sum(np.where(f, obs, 0.0))[bf],
        block_sum(np.where(f, np.nan_to_num(mod), 0.0))[bf],
    )
    out["spearman_2deg_blocks"] = spearman_boot(bm, bo)
    return out


def cell_level_report(res, area_cell, args_out) -> dict:
    """Observed cell volumes against the 2010-2014 fields of the cell-field file and the stored raster."""
    nz = np.load(CELL_FIELDS)
    elig = nz["eligible_area_km2"].astype(np.float64)
    alphas = json.loads(ALPHA_JSON.read_text())
    tf05 = grid05_transform()
    ir = dict(vol=res["g05"].shaped(res["g05"].vol), foot=res["g05"].shaped(res["g05"].nval) > 0)
    ca_clip, ca_foot = stored_cell_volumes(STORED_CA, True)
    ca_net, _ = stored_cell_volumes(STORED_CA, False)
    regions = {"Iran": (ir["vol"], ir["foot"]), "California": (ca_clip, ca_foot)}
    out = dict(
        global_sums_km3_yr={
            k: float(np.nansum(nz[k])) for k in nz.files if k.endswith("rate_2010_2014_km3_per_yr")
        },
        array_names=list(nz.files),
        california_net_volume_uplift_kept_km3_yr=float(ca_net[ca_foot].sum()),
        regions={},
    )
    hind = {}
    for ghm, d in (("watergap", "hindcast"), ("cwatm", "hindcast_cwatm")):
        f = OUTPUT_DIR / "physics" / d / "rate_2010_2014_mean_global_alpha9.tif"
        if f.exists():
            hind[ghm] = (
                np.nan_to_num(read_model(f)[0].astype(np.float64)) / 1000.0 * area_cell / 1e9
            )
    for name, (obs, foot) in regions.items():
        rs, cs = bbox_window(tf05, BBOX[name], (G05["nr"], G05["nc"]))
        res_r = {}
        for ghm in ("watergap", "cwatm"):
            for rule in ("R0", "R1"):
                key = f"{ghm}_s1_{rule}_rate_2010_2014_km3_per_yr"
                if key in nz.files:
                    res_r[f"{ghm}_{rule}_2010_2014_eligible_area"] = cell_agreement(
                        obs, foot, nz[key], elig, rs, cs, alphas[ghm]["s_1"][rule]["alpha"]
                    )
            if ghm in hind:
                res_r[f"{ghm}_stored_mean_raster_whole_cell"] = cell_agreement(
                    obs, foot, hind[ghm], elig, rs, cs, alphas[ghm]["s_1"]["R0"]["alpha"]
                )
        out["regions"][name] = res_r
    return out


def raster_identity(area_cell) -> dict:
    """Which period the stored hindcast raster represents, from comparison with the cell fields."""
    nz = np.load(CELL_FIELDS)
    elig_m2 = np.nan_to_num(nz["eligible_area_km2"].astype(np.float64)) * 1e6
    r = np.nan_to_num(
        read_model(MODEL_TIFS["rate_2010_2014_mean_global_alpha9"])[0].astype(np.float64)
    )
    rate_m, cum_m = (
        nz["watergap_s1_R0_rate_2010_2014_m_per_yr"],
        nz["watergap_s1_R0_cumulative_2014_m"],
    )
    both = (r > 0) & (rate_m > 0)
    out = dict(
        global_total_eligible_area_km3_yr=float((r / 1000.0 * elig_m2).sum() / 1e9),
        global_total_whole_cell_km3_yr=float((r / 1000.0 * area_cell).sum() / 1e9),
        cell_field_rate_2010_2014_total_km3_yr=float(
            np.nansum(nz["watergap_s1_R0_rate_2010_2014_km3_per_yr"])
        ),
        cell_field_cumulative_2014_over_114_yr_km3_yr=float(
            np.nansum(nz["watergap_s1_R0_cumulative_2014_km3"]) / 114.0
        ),
    )
    out["ratio_raster_total_to_2010_2014_total"] = (
        out["global_total_eligible_area_km3_yr"] / out["cell_field_rate_2010_2014_total_km3_yr"]
    )
    out["ratio_raster_total_to_cumulative_over_114"] = (
        out["global_total_eligible_area_km3_yr"]
        / out["cell_field_cumulative_2014_over_114_yr_km3_yr"]
    )
    out["spearman_raster_vs_rate_2010_2014"] = float(stats.spearmanr(r[both], rate_m[both])[0])
    cb = (r > 0) & (cum_m > 0)
    out["spearman_raster_vs_cumulative_2014"] = float(stats.spearmanr(r[cb], cum_m[cb])[0])
    out["median_cell_ratio_raster_to_rate_m_per_yr_x1000"] = float(
        np.median(r[both] / (rate_m[both] * 1000.0))
    )
    out["median_cell_ratio_raster_to_cumulative_over_114_x1000"] = float(
        np.median(r[cb] / (cum_m[cb] / 114.0 * 1000.0))
    )
    out["cells_raster_positive"], out["cells_rate_field_positive"] = (
        int((r > 0).sum()),
        int((rate_m > 0).sum()),
    )
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    res = native_pass(NATIVE_IR)
    stored_ir, _, _ = read_tif(STORED_IR)
    report = dict(
        iran_native=iran_volumes(res),
        block_factor_stored_vs_native=block_factor_check(res["g2"], stored_ir),
        model_units="mm/yr",
        calibration_factor=ALPHA,
        area_in_stored_script="whole 0.5 degree cell",
    )
    area_cell = cell_area_halfdeg()
    elig_path = args.out / "eligible_area_halfdeg.npz"
    elig = np.load(elig_path)["area_eligible_m2"].astype(np.float64) if elig_path.exists() else None
    native05 = native_field(res["g05"], area_cell)
    stored_json = json.loads(STORED_JSON.read_text()) if STORED_JSON.exists() else {}
    report["comparison"] = {}
    for label, path in MODEL_TIFS.items():
        model, tf, crs = read_model(path)
        report["comparison"][label] = {
            n: compare_region(n, model, tf, crs, native05, area_cell, elig, stored_json)
            for n in ("Iran", "California")
        }
    report["cell_level_comparison"] = cell_level_report(res, area_cell, args.out)
    report["stored_hindcast_raster_identity"] = raster_identity(area_cell)
    (args.out / "insar_reference_volumes.json").write_text(json.dumps(report, indent=2))
    print(
        json.dumps(
            {k: report[k] for k in ("cell_level_comparison", "stored_hindcast_raster_identity")},
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
