"""Remaining "safe pumping budget" per country — groundwater-debt analogy.

For every 0.5 deg aquitard-eligible cell that is NOT already breached
by 2014 (h_eff(2014) > h_pc(2014)), computes the head-decline headroom
Delta_h_remaining = h_eff(2014) - h_pc(2014) still available before
the preconsolidation head is reached and irreversible compaction
starts.  Converts that head budget into an additional pumpable volume
V_safe = Delta_h * S_y * A_cell using a representative global specific
yield S_y = 0.12 typical of fine-grained unconfined aquifers (paper
Methods), then aggregates V_safe per country.

The resulting per-country numbers are the groundwater equivalent of a
"remaining carbon budget" — the cumulative additional volume of
extraction that the physics-calibrated model predicts can still be
pumped before irreversible compaction starts on the currently-
unbreached 22% of aquitard-eligible area.  They should be read as
order-of-magnitude envelopes, not site-specific allocations, because
(i) S_y is a single global scalar rather than a per-cell value and
(ii) the 0.5 deg forcing resolution smooths sub-grid pumping cones.

Inputs
------
- model_output/physics/hindcast/state_2014/{GCM}.nc  (5 GCMs;
  provides h_eff and h_pc at end of 1901-2014 hindcast, 0.5 deg grid)

Outputs
-------
- model_output/physics/safe_budget/safe_budget_country.csv
- figures/nat_commun/Fig15_safe_pumping_budget.{png,pdf,svg}
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr
import cartopy.io.shapereader as shpreader

REPO = Path(__file__).resolve().parents[1]
STATE_DIR = REPO / "model_output" / "physics" / "hindcast" / "state_2014"
OUT_DIR = REPO / "model_output" / "physics" / "safe_budget"
OUT_DIR.mkdir(parents=True, exist_ok=True)
FIG_DIR = REPO / "figures" / "nat_commun"
FIG_DIR.mkdir(parents=True, exist_ok=True)

SPECIFIC_YIELD = 0.12  # representative global scalar for fine-grained unconfined aquifers, paper Methods
# Reviewer-#8 response: S_y is a global scalar; per-cell uncertainty is at
# least ±50% (S_y in {0.06, 0.18} bracket).  We carry this explicitly as
# uncertainty bounds on V_safe and round country totals to one significant
# figure to discourage policymaker mis-use.
SPECIFIC_YIELD_LOW = 0.06
SPECIFIC_YIELD_HIGH = 0.18
EARTH_R_M = 6_371_000.0


def _round_to_1sf(x: float) -> float:
    """Round to one significant figure (used for country-level reporting)."""
    if x == 0 or not np.isfinite(x):
        return float(x)
    import math
    p = int(math.floor(math.log10(abs(x))))
    return float(round(x, -p))


def _bin_label(km3: float) -> str:
    """Order-of-magnitude bin used in the country table."""
    if km3 >= 100.0:
        return ">=100 km3"
    if km3 >= 10.0:
        return "10-100 km3"
    if km3 >= 1.0:
        return "1-10 km3"
    return "<1 km3"


def _cell_area_m2(lat_centers: np.ndarray, dlat: float, dlon: float) -> np.ndarray:
    """Area of a lat/lon cell at each latitude, metres^2."""
    phi = np.deg2rad(lat_centers)
    dphi = np.deg2rad(dlat)
    dlam = np.deg2rad(dlon)
    return (EARTH_R_M ** 2) * dlam * (np.sin(phi + dphi / 2) - np.sin(phi - dphi / 2))


def _load_ensemble_mean():
    ncs = sorted(STATE_DIR.glob("*.nc"))
    if not ncs:
        raise SystemExit(f"no state_2014 netcdfs found in {STATE_DIR}")
    h_eff_stack = []
    h_pc_stack = []
    d_inel_stack = []
    d_elas_stack = []
    for f in ncs:
        ds = xr.open_dataset(f)
        h_eff_stack.append(ds["h_eff"].values)
        h_pc_stack.append(ds["h_pc"].values)
        d_inel_stack.append(ds["delta_inel"].values)
        d_elas_stack.append(ds["delta_elas"].values)
        ds.close()
    h_eff = np.nanmean(np.stack(h_eff_stack), axis=0)
    h_pc = np.nanmean(np.stack(h_pc_stack), axis=0)
    d_inel = np.nanmean(np.stack(d_inel_stack), axis=0)
    d_elas = np.nanmean(np.stack(d_elas_stack), axis=0)
    # Grid: 360 x 720 at 0.5 deg, standard CF orientation (lat 90..-90).
    lat = np.linspace(89.75, -89.75, 360)
    lon = np.linspace(-179.75, 179.75, 720)
    return h_eff, h_pc, d_inel, d_elas, lat, lon


def main():
    h_eff, h_pc, d_inel, d_elas, lat, lon = _load_ensemble_mean()
    print(f"grid shape {h_eff.shape}, lat range {lat.min():.2f}..{lat.max():.2f}")

    # Aquitard-eligibility proxy: cells where the Terzaghi model
    # produced any meaningful elastic or inelastic compaction response
    # during the 1901-2014 hindcast.  Non-aquitard land (sandy aquifers
    # with no preconsolidation dynamics) and ocean cells give zero
    # response and are excluded.  Threshold 1e-6 m filters numerical
    # noise.
    aquitard_eligible = (
        np.isfinite(d_elas) & np.isfinite(d_inel)
        & ((np.abs(d_elas) > 1e-6) | (np.abs(d_inel) > 1e-6))
    )
    already_breached = np.isfinite(d_inel) & (d_inel > 1e-6)
    print(f"aquitard-eligible cells: {int(aquitard_eligible.sum()):,}")
    print(f"  already breached (delta_inel > 0): {int(already_breached.sum()):,}")

    # Head budget remaining: positive if still above the preconsolidation
    # threshold; negative/zero where already breached.
    dh = h_eff - h_pc
    unbreached = aquitard_eligible & ~already_breached & np.isfinite(dh) & (dh > 0)
    print(f"unbreached aquitard-eligible cells: {int(unbreached.sum()):,}")
    print(f"  dh stats (m): "
          f"mean={np.nanmean(dh[unbreached]):.2f}, "
          f"median={np.nanmedian(dh[unbreached]):.2f}, "
          f"p95={np.nanpercentile(dh[unbreached], 95):.2f}")

    # Per-cell area at each latitude
    area = _cell_area_m2(lat, 0.5, 0.5)  # (360,)
    area_2d = np.broadcast_to(area[:, None], (360, 720))

    # Safe pumping volume per cell, cubic metres.  Central uses S_y=0.12;
    # low and high bounds carry the ±50% S_y uncertainty into V_safe.
    V_safe = np.where(unbreached, dh * SPECIFIC_YIELD * area_2d, 0.0)
    V_safe_km3 = V_safe / 1.0e9
    V_safe_low_km3 = (
        np.where(unbreached, dh * SPECIFIC_YIELD_LOW * area_2d, 0.0) / 1.0e9
    )
    V_safe_high_km3 = (
        np.where(unbreached, dh * SPECIFIC_YIELD_HIGH * area_2d, 0.0) / 1.0e9
    )
    global_total = float(V_safe_km3[np.isfinite(V_safe_km3)].sum())
    global_total_low = float(V_safe_low_km3[np.isfinite(V_safe_low_km3)].sum())
    global_total_high = float(V_safe_high_km3[np.isfinite(V_safe_high_km3)].sum())
    print(
        f"global safe pumping budget: {global_total:.0f} km^3 "
        f"(low {global_total_low:.0f}, high {global_total_high:.0f}; "
        "unbreached only)"
    )

    # Per-country aggregation via Natural Earth country polygons.
    shpfile = shpreader.natural_earth(
        resolution="110m", category="cultural", name="admin_0_countries"
    )
    records = list(shpreader.Reader(shpfile).records())

    lon2d, lat2d = np.meshgrid(lon, lat)
    rows = []
    from shapely.geometry import Point
    from shapely.prepared import prep
    for rec in records:
        geom = rec.geometry
        name = rec.attributes.get("NAME_LONG") or rec.attributes.get("NAME")
        if name is None or not geom.is_valid:
            continue
        b = geom.bounds  # lon_min, lat_min, lon_max, lat_max
        lon_sel = (lon >= b[0] - 0.5) & (lon <= b[2] + 0.5)
        lat_sel = (lat >= b[1] - 0.5) & (lat <= b[3] + 0.5)
        if not lon_sel.any() or not lat_sel.any():
            continue
        sub_V = V_safe_km3[np.ix_(lat_sel, lon_sel)]
        sub_V_lo = V_safe_low_km3[np.ix_(lat_sel, lon_sel)]
        sub_V_hi = V_safe_high_km3[np.ix_(lat_sel, lon_sel)]
        sub_lon = lon2d[np.ix_(lat_sel, lon_sel)]
        sub_lat = lat2d[np.ix_(lat_sel, lon_sel)]
        sub_mask = unbreached[np.ix_(lat_sel, lon_sel)]
        if not sub_mask.any():
            continue
        # prepared polygon for fast point-in-polygon
        prepared = prep(geom)
        total = 0.0
        total_lo = 0.0
        total_hi = 0.0
        n_cells = 0
        for idx in zip(*np.where(sub_mask)):
            lo_p = float(sub_lon[idx])
            la_p = float(sub_lat[idx])
            if prepared.contains(Point(lo_p, la_p)):
                total += float(sub_V[idx])
                total_lo += float(sub_V_lo[idx])
                total_hi += float(sub_V_hi[idx])
                n_cells += 1
        if total > 0:
            rows.append(dict(
                country=name,
                safe_pumping_km3=total,
                safe_pumping_km3_low=total_lo,
                safe_pumping_km3_high=total_hi,
                safe_pumping_km3_1sf=_round_to_1sf(total),
                bin=_bin_label(total),
                n_cells=n_cells,
            ))

    df = pd.DataFrame(rows).sort_values("safe_pumping_km3", ascending=False)
    out_csv = OUT_DIR / "safe_budget_country.csv"
    df.to_csv(out_csv, index=False)
    print(f"\nwrote {out_csv.relative_to(REPO)} ({len(df)} countries)")
    print(df.head(15).to_string(index=False))

    # ---- Two-panel figure: per-cell global map (panel a) + enlarged
    # top-15 country bar (panel b).  Per-cell headroom is dilated by a
    # 2-iteration neighbour-max so 0.5 deg cells render visibly on the
    # Robinson projection (matches the dilation used in the other ED
    # global maps).  No in-figure text annotations: global totals and
    # uncertainty bounds belong in the caption.
    import cartopy.crs as ccrs
    import cartopy.feature as cfeature
    from matplotlib.colors import LogNorm
    from scipy.ndimage import maximum_filter
    try:
        from scripts.figure_style import apply_nature_rcparams
        apply_nature_rcparams()
    except Exception:
        pass

    plot_arr = np.where(unbreached & (V_safe_km3 > 1e-3), V_safe_km3, np.nan)
    plot_dil = plot_arr.copy()
    finite_mask = np.isfinite(plot_dil)
    # Forbid dilation into already-breached land cells: those represent
    # zero remaining headroom and must not be painted with a neighbour's
    # value (would visually contradict the country bar chart, which sums
    # only un-dilated unbreached cells).
    forbidden = already_breached
    for _ in range(2):
        max_filt = maximum_filter(np.where(finite_mask, plot_dil, 0.0),
                                   size=3, mode="nearest")
        new_mask = (max_filt > 0) & ~forbidden
        plot_dil = np.where(new_mask & ~finite_mask, max_filt, plot_dil)
        finite_mask = finite_mask | new_mask

    vmin = max(np.nanpercentile(plot_dil, 5), 1e-3)
    vmax = np.nanpercentile(plot_dil, 99)

    fig = plt.figure(figsize=(8.8, 9.6))
    gs = fig.add_gridspec(
        3, 1, height_ratios=[1.05, 0.04, 1.0], hspace=0.35,
        left=0.08, right=0.96, top=0.97, bottom=0.06,
    )

    ax_map = fig.add_subplot(gs[0, 0], projection=ccrs.Robinson())
    ax_map.set_global()
    ax_map.add_feature(cfeature.OCEAN, facecolor="#eaf2fb", zorder=0)
    ax_map.add_feature(cfeature.LAND, facecolor="#f5f3ef", zorder=1)
    ax_map.add_feature(cfeature.COASTLINE, linewidth=0.35,
                        edgecolor="#3a3a3a", zorder=2)
    pc = ax_map.pcolormesh(
        lon, lat, plot_dil,
        cmap="cividis", shading="nearest",
        norm=LogNorm(vmin=vmin, vmax=vmax),
        transform=ccrs.PlateCarree(), zorder=3,
    )
    ax_map.text(-0.005, 1.005, "a", transform=ax_map.transAxes,
                va="bottom", ha="left", fontsize=11, fontweight="bold")

    cax = fig.add_subplot(gs[1, 0])
    cb = fig.colorbar(pc, cax=cax, orientation="horizontal", extend="both")
    cb.set_label(
        r"per-cell remaining safe-pumping headroom (km$^3$, log scale)",
        fontsize=9, labelpad=2,
    )
    cb.ax.tick_params(labelsize=8, length=3, width=0.5,
                      direction="out", pad=2)
    cb.outline.set_linewidth(0.5)

    ax_bar = fig.add_subplot(gs[2, 0])
    top15 = df.head(15).iloc[::-1]
    y = np.arange(len(top15))
    ax_bar.barh(y, top15["safe_pumping_km3"].values,
                xerr=np.vstack([
                    top15["safe_pumping_km3"].values - top15["safe_pumping_km3_low"].values,
                    top15["safe_pumping_km3_high"].values - top15["safe_pumping_km3"].values,
                ]),
                color="#1b3b6f", error_kw=dict(ecolor="#5a7fa3",
                                                elinewidth=0.8, capsize=2),
                edgecolor="none")
    ax_bar.set_yticks(y)
    ax_bar.set_yticklabels(top15["country"].tolist(), fontsize=8)
    ax_bar.set_xlabel(r"remaining safe pumping budget (km$^3$)",
                      fontsize=9)
    ax_bar.tick_params(axis="x", labelsize=8)
    ax_bar.spines["top"].set_visible(False)
    ax_bar.spines["right"].set_visible(False)
    ax_bar.text(-0.18, 1.02, "b", transform=ax_bar.transAxes,
                va="bottom", ha="left", fontsize=11, fontweight="bold")

    for fmt in ("png", "pdf", "svg"):
        p = FIG_DIR / f"Fig15_safe_pumping_budget.{fmt}"
        fig.savefig(p, dpi=260, bbox_inches="tight")
        print(f"  wrote {p.relative_to(REPO)}")
    plt.close(fig)


if __name__ == "__main__":
    main()
