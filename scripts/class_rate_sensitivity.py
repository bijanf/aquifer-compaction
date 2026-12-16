"""Sensitivity of the global storage-loss total to the class rate values.

The stored loss rasters give the prefactor-weighted area attached to each rate
class (low, middle, high), so the total is linear in the three class rates.
Within-class rate distributions come from continuous InSAR rate rasters
(California, Iran, Coachella Valley). The total is recomputed for alternative
rate sets.

Input : stored loss rasters under config.OUTPUT_DIR/UQ, predictor rasters under
        config.PREDICTORS_DIR, InSAR rasters under config.DATA_DIR.
Output: class_rate_sensitivity.json in --out.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import rasterio
from rasterio.windows import Window, from_bounds

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from config import DATA_DIR, OUTPUT_DIR, PREDICTORS_DIR  # noqa: E402
from src.storage_loss_constants import (  # noqa: E402
    CLAY_RASTER_NAME,
    CONFINING_RASTER_NAME,
    PREFACTOR,
    RATE_MIDPOINTS_M_PER_YR,
    compute_spatial_prefactor,
)

SEED = 2024
UQ_DIR = Path(OUTPUT_DIR) / "UQ"
PUBLISHED_TOTAL = 18.0876
PUBLISHED_RATES = (0.0, 3.0, 10.0)
NOMINAL_M = np.array([RATE_MIDPOINTS_M_PER_YR[i] for i in range(3)])
DEG_TO_M_LAT = 110_540.0
DEG_TO_M_LON_EQ = 111_320.0
RES = 0.02
TILE_ROWS = 500
FT_TO_CM = 30.48
PERCENTILES = (5, 25, 50, 75, 95)
CLASS_NAMES = ("low_lt1", "mid_1to5", "high_gt5")

INSAR = DATA_DIR
CA_2KM = INSAR / "public_insar_CA" / "Subsidence_CA_continuous.tif"
CA_NATIVE = INSAR / "public_insar_CA" / "raw" / "CA_insar_rate_native.tif"
IR_2KM = INSAR / "public_insar_IR" / "Subsidence_IR_continuous.tif"
IR_NATIVE = INSAR / "public_insar_IR" / "Iran_subsidence_rate.tif"
CO_2KM = INSAR / "public_insar_US_sites" / "coachella" / "Subsidence_coachella_continuous.tif"


def pixel_area_m2(lat_deg):
    lat = np.radians(lat_deg)
    return RES * DEG_TO_M_LON_EQ * np.cos(lat) * RES * DEG_TO_M_LAT


def read_valid(path, scale=1.0):
    with rasterio.open(path) as src:
        a = src.read(1).astype(np.float64)
        nd = src.nodata
    bad = ~np.isfinite(a)
    if nd is not None and np.isfinite(nd):
        bad |= a == nd
    return a[~bad] * scale


def predictors_valid(handles, win):
    """True where every predictor raster has a valid value in the window."""
    ok = None
    for src in handles:
        a = src.read(1, window=win).astype(np.float64)
        v = np.isfinite(a)
        if src.nodata is not None:
            v &= a != src.nodata
        ok = v if ok is None else ok & v
    return ok


def class_weights():
    """Prefactor-weighted area [km2] per rate class from the stored rasters.

    The stored lower and upper rasters hold, per pixel, the smallest and the
    largest rate in the conformal class set; the central raster is their
    midpoint. A pixel with lower class i and upper class j therefore adds half
    of its prefactor-weighted area to class i and half to class j.
    """
    ref = UQ_DIR / "GLOBAL_storage_loss_FINAL_q50.tif"
    with rasterio.open(ref) as src:
        h, w, t = src.height, src.width, src.transform
    pre = compute_spatial_prefactor(
        Path(PREDICTORS_DIR) / CLAY_RASTER_NAME,
        Path(PREDICTORS_DIR) / CONFINING_RASTER_NAME,
        ref_shape=(h, w),
    )
    pre = np.where(np.isfinite(pre), pre, PREFACTOR)
    w_lo, w_hi = np.zeros(3), np.zeros(3)
    set_counts = {}
    total_mid_m3 = 0.0
    resid = 0.0
    outside = 0
    n_domain = 0
    names = dict(
        q05="GLOBAL_storage_loss_FINAL_q05.tif",
        q50="GLOBAL_storage_loss_FINAL_q50.tif",
        q95="GLOBAL_storage_loss_FINAL_q95.tif",
        mask="LITHOLOGY_EXTENT_MASK.tif",
    )
    srcs = {k: rasterio.open(UQ_DIR / v) for k, v in names.items()}
    feats = [
        rasterio.open(p)
        for p in sorted(Path(PREDICTORS_DIR).glob("*.tif"))
        if p.stem != "Subsidence"
    ]
    for r0 in range(0, h, TILE_ROWS):
        nr = min(TILE_ROWS, h - r0)
        win = Window(0, r0, w, nr)

        def tile(key, win=win):
            a = srcs[key].read(1, window=win).astype(np.float64)
            nd = srcs[key].nodata
            return np.where(a == nd, 0.0, a)

        lo, mid, hi = tile("q05"), tile("q50"), tile("q95")
        msk = srcs["mask"].read(1, window=win) == 1
        valid = predictors_valid(feats, win)
        domain = msk & valid
        lats = t.f + (r0 + np.arange(nr) + 0.5) * t.e
        pa = pre[r0 : r0 + nr] * pixel_area_m2(lats)[:, None]
        total_mid_m3 += mid.sum()
        outside += int(((lo > 0) | (hi > 0))[~domain].sum())
        domain = domain | (lo > 0) | (hi > 0)
        n_domain += int(domain.sum())
        cls = {}
        for key, arr in (("lo", lo), ("hi", hi)):
            rate = arr / pa
            idx = np.digitize(rate, [NOMINAL_M[1] / 2, (NOMINAL_M[1] + NOMINAL_M[2]) / 2])
            resid = max(resid, float(np.abs(rate - NOMINAL_M[idx])[domain].max(initial=0)))
            cls[key] = idx
        for k in range(3):
            w_lo[k] += pa[domain & (cls["lo"] == k)].sum()
            w_hi[k] += pa[domain & (cls["hi"] == k)].sum()
        pair = cls["lo"] * 3 + cls["hi"]
        for code, cnt in zip(*np.unique(pair[domain], return_counts=True)):
            set_counts[f"{CLASS_NAMES[code // 3]}..{CLASS_NAMES[code % 3]}"] = set_counts.get(
                f"{CLASS_NAMES[code // 3]}..{CLASS_NAMES[code % 3]}", 0
            ) + int(cnt)
    for s in list(srcs.values()) + feats:
        s.close()
    w_lo, w_hi = w_lo / 1e6, w_hi / 1e6
    return dict(
        weights_lower_km2=w_lo.tolist(),
        weights_upper_km2=w_hi.tolist(),
        weights_central_km2=(0.5 * (w_lo + w_hi)).tolist(),
        stored_central_total_km3_yr=total_mid_m3 / 1e9,
        max_rate_residual_m_per_yr=resid,
        loss_pixels_outside_recomputed_predictor_domain=outside,
        domain_pixels=n_domain,
        pixel_counts_by_class_set=set_counts,
    )


def total_km3(rates_cm, weights_km2):
    """Total loss [km3/yr] for class rates in cm/yr and weights in km2."""
    return float(np.dot(np.asarray(rates_cm) * 1e-5, weights_km2))


def class_stats(rate):
    """Per-class pixel count and rate statistics (cm/yr)."""
    out = {}
    masks = (rate < 1, (rate >= 1) & (rate <= 5), rate > 5)
    for name, m in zip(CLASS_NAMES, masks):
        v = rate[m]
        if v.size == 0:
            out[name] = dict(n=0)
            continue
        d = dict(n=int(v.size), mean=float(v.mean()), median=float(np.median(v)))
        d.update({f"p{p:02d}": float(np.percentile(v, p)) for p in PERCENTILES})
        if name == "low_lt1":
            d["mean_clipped_at_zero"] = float(np.clip(v, 0, None).mean())
            d["n_negative"] = int((v < 0).sum())
        out[name] = d
    return out


def check_ca_conversion():
    """Compare the 2 km California raster with block means of the native one."""
    with rasterio.open(CA_NATIVE) as src:
        raw = src.read(1).astype(np.float64)
        nd = src.nodata
    with rasterio.open(CA_2KM) as src:
        c = src.read(1).astype(np.float64)
    raw = np.where(raw == nd, np.nan, raw)
    c = np.where(c == -9999, np.nan, c)
    h, w = c.shape
    blk = np.nanmean(raw.reshape(h, raw.shape[0] // h, w, raw.shape[1] // w), axis=(1, 3))
    ok = np.isfinite(blk) & np.isfinite(c)
    slope, icpt = np.polyfit(blk[ok], c[ok], 1)
    return dict(
        n_compared=int(ok.sum()),
        slope_cm_per_native_unit=float(slope),
        intercept=float(icpt),
        correlation=float(np.corrcoef(blk[ok], c[ok])[0, 1]),
    )


def check_iran_conversion(n_blocks=300):
    """Compare the 2 km Iran raster with block means of the native one."""
    rng = np.random.default_rng(SEED)
    with rasterio.open(IR_2KM) as src:
        c = src.read(1).astype(np.float64)
        t = src.transform
    ii, jj = np.where((c != -9999) & np.isfinite(c) & (c > 0))
    sel = rng.choice(len(ii), n_blocks, replace=False)
    ratios = []
    with rasterio.open(IR_NATIVE) as src:
        for k in sel:
            x0, y1 = t.c + jj[k] * RES, t.f - ii[k] * RES
            win = from_bounds(x0, y1 - RES, x0 + RES, y1, src.transform)
            a = src.read(1, window=win.round_offsets().round_lengths()).astype(np.float64)
            a = a[a != src.nodata]
            if a.size:
                ratios.append(a.mean() / c[ii[k], jj[k]])
    r = np.array(ratios)
    return dict(
        n_blocks=int(r.size),
        ratio_native_over_2km_median=float(np.median(r)),
        ratio_min=float(r.min()),
        ratio_max=float(r.max()),
    )


def build_regions():
    ca = read_valid(CA_2KM)
    ir_stored = read_valid(IR_2KM)
    co = read_valid(CO_2KM)
    with rasterio.open(IR_NATIVE) as src:
        meta_units = src.tags().get("UNITS")
    return (
        {
            "california_2km": ca,
            "iran_2km": ir_stored * 10.0,
            "coachella_2km": co,
        },
        dict(
            iran_2km_as_stored=ir_stored,
            california_native=-FT_TO_CM * read_valid(CA_NATIVE),
            iran_native=read_valid(IR_NATIVE),
        ),
        meta_units,
    )


def pooled_rates(region_stats, regions):
    """Class rates pooled by pixel and with equal weight per region."""
    allv = np.concatenate(list(regions.values()))
    px = class_stats(allv)
    eq = {}
    for name in CLASS_NAMES:
        means = [s[name]["mean"] for s in region_stats.values() if s[name]["n"] > 0]
        meds = [s[name]["median"] for s in region_stats.values() if s[name]["n"] > 0]
        eq[name] = dict(
            mean=float(np.mean(means)), median=float(np.mean(meds)), n_regions=len(means)
        )
    return px, eq


def rate_rows(region_stats, px, eq):
    """Candidate rate sets (low, mid, high) in cm/yr."""

    def low(d):
        return d["low_lt1"].get("mean_clipped_at_zero", 0.0)

    rows = {
        "published": PUBLISHED_RATES,
        "class_lower_bounds": (0.0, 1.0, 5.0),
        "published_low_at_interval_midpoint": (0.5, 3.0, 10.0),
        "interval_midpoints_open_class_7.5": (0.0, 3.0, 7.5),
        "interval_midpoints_open_class_15": (0.0, 3.0, 15.0),
        "observed_means_pooled_pixel_weighted": (
            low(px),
            px["mid_1to5"]["mean"],
            px["high_gt5"]["mean"],
        ),
        "observed_means_pooled_pixel_weighted_low_zero": (
            0.0,
            px["mid_1to5"]["mean"],
            px["high_gt5"]["mean"],
        ),
        "observed_means_pooled_region_equal": (
            float(np.mean([low(s) for s in region_stats.values()])),
            eq["mid_1to5"]["mean"],
            eq["high_gt5"]["mean"],
        ),
        "observed_medians_pooled_pixel_weighted": (
            0.0,
            px["mid_1to5"]["median"],
            px["high_gt5"]["median"],
        ),
        "observed_medians_pooled_region_equal": (
            0.0,
            eq["mid_1to5"]["median"],
            eq["high_gt5"]["median"],
        ),
    }
    for name, s in region_stats.items():
        hi = s["high_gt5"]["mean"] if s["high_gt5"]["n"] else float("nan")
        mi = s["mid_1to5"]["mean"] if s["mid_1to5"]["n"] else float("nan")
        rows[f"observed_means_{name}"] = (low(s), mi, hi)
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "analysis")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    t0 = time.time()

    cw = class_weights()
    w = np.array(cw["weights_central_km2"])
    print("central weights km2", w, "stored total", cw["stored_central_total_km3_yr"])
    recon = total_km3(PUBLISHED_RATES, w)
    print(f"reconstructed total {recon:.4f} vs published {PUBLISHED_TOTAL}")

    regions, extra, iran_units = build_regions()
    stats = {k: class_stats(v) for k, v in regions.items()}
    stats_extra = {k: class_stats(v) for k, v in extra.items()}
    px, eq = pooled_rates(stats, regions)
    rows = rate_rows(stats, px, eq)

    # Alternative: Iran as stored (without the factor of ten) in the pool.
    alt_regions = dict(regions, iran_2km=extra["iran_2km_as_stored"])
    alt_stats = {k: class_stats(v) for k, v in alt_regions.items()}
    px_alt, eq_alt = pooled_rates(alt_stats, alt_regions)
    alt_rows = rate_rows(alt_stats, px_alt, eq_alt)

    def table(rate_rows_):
        out = {}
        for name, r in rate_rows_.items():
            tot = {
                key: total_km3(r, np.array(cw[f"weights_{key}_km2"]))
                for key in ("lower", "central", "upper")
            }
            if not np.all(np.isfinite(r)):
                out[name] = dict(
                    rates_cm_per_yr=[None if not np.isfinite(x) else x for x in r],
                    note="a class has no pixels in this region; total not defined",
                )
                continue
            out[name] = dict(
                rates_cm_per_yr=list(r),
                total_central_km3_yr=tot["central"],
                ratio_to_published=tot["central"] / PUBLISHED_TOTAL,
                total_lower_km3_yr=tot["lower"],
                total_upper_km3_yr=tot["upper"],
            )
        return out

    res = dict(
        seed=SEED,
        published_total_km3_yr=PUBLISHED_TOTAL,
        reconstructed_published_total_km3_yr=recon,
        class_weights=cw,
        units_and_conversions=dict(
            california_2km="cm/yr, positive = subsidence, negative = uplift; equals -30.48 x "
            "block mean of the native raster, which is in feet/yr with "
            "negative = subsidence",
            california_conversion_check=check_ca_conversion(),
            iran_native_metadata_units=iran_units,
            iran_conversion_check=check_iran_conversion(),
            iran_note="the stored 2 km raster is one tenth of the native block mean; the "
            "native raster is tagged cm/year and peaks at 37, so the 2 km raster "
            "is multiplied by 10 for the primary results",
            coachella_2km="cm/yr, positive = subsidence, values below zero set to zero in "
            "preprocessing (cumulative vertical displacement in mm, 1995-2017, "
            "divided by 22 yr and 10)",
        ),
        value_ranges={
            k: [float(v.min()), float(v.max()), int(v.size)]
            for k, v in {**regions, **extra}.items()
        },
        class_statistics_cm_per_yr=dict(
            regions=stats,
            additional=stats_extra,
            pooled_pixel_weighted=px,
            pooled_region_equal_weighted=eq,
        ),
        sensitivity=table(rows),
        sensitivity_iran_as_stored=table(alt_rows),
        class_statistics_iran_as_stored_pool=dict(
            pooled_pixel_weighted=px_alt, pooled_region_equal_weighted=eq_alt
        ),
        runtime_seconds=time.time() - t0,
    )
    with open(args.out / "class_rate_sensitivity.json", "w") as f:
        json.dump(res, f, indent=1)
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
