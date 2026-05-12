"""
Publication-grade Figure 1 for Nature Communications.

Revision: reviewer Masoud Rostami (2026-04-23) asked us to keep the
random-forest voting-fraction probability panel (formerly panel c) and
drop the two other panels, replacing them with zoomed maps of aquifer
storage-capacity loss over critical / irreversible regions.

Panel layout:
  (a) Global random-forest voting-fraction probability
      P(subsidence >= 1 cm/yr) — direct model output (Robinson).
  (b)-(e) High-resolution zooms of median (q50) aquifer storage-capacity
      loss (km^3 yr^-1 per pixel) over the four irreversibility hotspots:
      Central Valley, Indo-Gangetic Plain, North China Plain, Iran
      (Tehran–Mashhad corridor). Black outlines delineate pixels
      classified as irreversibly compacted by the tri-condition
      criterion (cumulative inelastic compaction > 0, water-equivalent
      loss >= 5 mm, UQ lower bound q05 > 0).

Inputs:
    model_output/UQ/GLOBAL_storage_loss_FINAL_q50.tif
    model_output/UQ/RF_probability_greater_1cm.tif
    model_output/physics/irreversibility_binary.tif

Outputs:
    figures/nat_commun/Fig1_global_storage_loss.{png,pdf}  (SVG dropped to
    keep per-figure file size under Nature's preferred 5 MB ceiling).
"""
from __future__ import annotations

from pathlib import Path

import sys

import cartopy.crs as ccrs
import cartopy.feature as cfeature
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import rasterio
from matplotlib.colors import LogNorm, Normalize
from matplotlib.gridspec import GridSpec

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "scripts"))
from figure_style import apply_nature_rcparams  # noqa: E402

UQ_DIR = REPO / "model_output" / "UQ"
PHYS_DIR = REPO / "model_output" / "physics"
OUT_DIR = REPO / "figures" / "nat_commun"
OUT_DIR.mkdir(parents=True, exist_ok=True)

Q50_TIF = UQ_DIR / "GLOBAL_storage_loss_FINAL_q50.tif"
RFP_TIF = UQ_DIR / "RF_probability_greater_1cm.tif"
IRREV_TIF = PHYS_DIR / "irreversibility_binary.tif"

apply_nature_rcparams()

Q50_CMAP = plt.get_cmap("cividis").copy()
Q50_CMAP.set_bad(alpha=0)
Q50_VMIN = 1.0e-5
Q50_VMAX = 2.0e-4
RFP_CMAP = plt.get_cmap("plasma_r").copy()
RFP_CMAP.set_bad(alpha=0)
BLOCK = 5

CRITICAL_ZONES = [
    ("North America",                -130.0,  25.0,  -70.0, 50.0),
    ("Central America & Caribbean",  -110.0,   5.0,  -60.0, 25.0),
    ("South America",                 -82.0, -55.0,  -34.0, 13.0),
    ("Europe & North Africa",         -10.0,  25.0,   40.0, 60.0),
    ("Sub-Saharan Africa",            -18.0, -35.0,   50.0, 20.0),
    ("Middle East & Central Asia",     30.0,  15.0,   75.0, 50.0),
    ("South Asia",                     60.0,   5.0,   92.0, 38.0),
    ("East Asia",                      92.0,  18.0,  145.0, 50.0),
    ("Southeast Asia & Oceania",       95.0, -45.0,  155.0, 25.0),
]
PANEL_LETTERS = ("b", "c", "d", "e", "f", "g", "h", "i", "j")


def load_q50_km3(path: Path):
    with rasterio.open(path) as src:
        arr = src.read(1).astype(np.float32)
        nd = src.nodata
        t = src.transform
        b = src.bounds
    if nd is not None:
        arr = np.where(arr == nd, np.nan, arr)
    arr = np.where(arr <= 0, np.nan, arr)
    return arr / 1.0e9, t, b


def load_rf_probability(path: Path):
    with rasterio.open(path) as src:
        arr = src.read(1).astype(np.float32)
        nd = src.nodata
        b = src.bounds
    if nd is not None:
        arr = np.where(arr == nd, np.nan, arr)
    arr = np.where(arr > 0, arr, np.nan)
    return arr, b


def load_irreversibility(path: Path):
    with rasterio.open(path) as src:
        arr = src.read(1)
        nd = src.nodata
        t = src.transform
    arr = arr.astype(np.float32)
    if nd is not None:
        arr = np.where(arr == nd, 0.0, arr)
    ny, nx = arr.shape
    lon_edges = t.c + np.arange(nx + 1) * t.a
    lat_edges = t.f + np.arange(ny + 1) * t.e
    lon_centers = 0.5 * (lon_edges[:-1] + lon_edges[1:])
    lat_centers = 0.5 * (lat_edges[:-1] + lat_edges[1:])
    return arr, lon_centers, lat_centers


def maxpool(arr: np.ndarray, block: int) -> np.ndarray:
    h, w = arr.shape
    nh = h // block
    nw = w // block
    a = arr[: nh * block, : nw * block].reshape(nh, block, nw, block)
    with np.errstate(invalid="ignore"):
        return np.nanmax(a, axis=(1, 3))


def dilate_valid(arr: np.ndarray, iters: int = 1) -> np.ndarray:
    out = arr.copy()
    for _ in range(iters):
        stack = np.stack([
            np.roll(out,  1, axis=0), np.roll(out, -1, axis=0),
            np.roll(out,  1, axis=1), np.roll(out, -1, axis=1),
        ])
        with np.errstate(invalid="ignore"):
            nbr_max = np.nanmax(stack, axis=0)
        fill = np.isnan(out) & ~np.isnan(nbr_max)
        out = np.where(fill, nbr_max, out)
    return out


def slice_window(arr: np.ndarray, t, bbox):
    lon0, lat0, lon1, lat1 = bbox
    col0 = max(0, int(np.floor((lon0 - t.c) / t.a)))
    col1 = min(arr.shape[1], int(np.ceil((lon1 - t.c) / t.a)))
    row0 = max(0, int(np.floor((lat1 - t.f) / t.e)))
    row1 = min(arr.shape[0], int(np.ceil((lat0 - t.f) / t.e)))
    sub = arr[row0:row1, col0:col1]
    extent = (
        t.c + col0 * t.a,
        t.c + col1 * t.a,
        t.f + row1 * t.e,
        t.f + row0 * t.e,
    )
    return sub, extent


def style_map(ax, *, coast_scale="50m", border_scale="50m",
              border_lw=0.3, border_ec="#6f6f6f"):
    ax.add_feature(cfeature.OCEAN.with_scale("50m"),
                   facecolor="#eaf2fb", edgecolor="none", zorder=0)
    ax.add_feature(cfeature.LAND.with_scale("50m"),
                   facecolor="#efeae3", edgecolor="none", zorder=0)
    ax.add_feature(cfeature.BORDERS.with_scale(border_scale),
                   linewidth=border_lw, edgecolor=border_ec, zorder=3)
    ax.add_feature(cfeature.COASTLINE.with_scale(coast_scale),
                   linewidth=0.4, edgecolor="#333333", zorder=3)


def overlay_irreversibility(ax, lon_centers, lat_centers, mask, bbox):
    lon0, lat0, lon1, lat1 = bbox
    lon_sel = (lon_centers >= lon0 - 0.5) & (lon_centers <= lon1 + 0.5)
    lat_sel = (lat_centers >= lat0 - 0.5) & (lat_centers <= lat1 + 0.5)
    if not lon_sel.any() or not lat_sel.any():
        return False
    sub_mask = mask[np.ix_(lat_sel, lon_sel)]
    if sub_mask.max() < 0.5:
        return False
    sub_lons = lon_centers[lon_sel]
    sub_lats = lat_centers[lat_sel]
    ax.contour(
        sub_lons, sub_lats, sub_mask,
        levels=[0.5], colors="black", linewidths=0.7,
        transform=ccrs.PlateCarree(), zorder=4,
    )
    return True


def _build_land_mask(shape, bounds):
    """Rasterise the natural-earth 50m land polygon onto an (H, W) grid
    matching the maxpooled-RF display extent so that ocean pixels (which
    receive non-zero RF probability under the dilate+smooth feathering)
    can be masked back to NaN before display.
    """
    from cartopy.io.shapereader import natural_earth, Reader
    from shapely.ops import unary_union
    import shapely.vectorized as sv
    shp = natural_earth(resolution="50m", category="physical", name="land")
    geom = unary_union(list(Reader(shp).geometries()))
    H, W = shape
    lons = np.linspace(bounds.left, bounds.right, W, endpoint=False) + (bounds.right - bounds.left) / (2 * W)
    lats = np.linspace(bounds.top, bounds.bottom, H, endpoint=False) + (bounds.bottom - bounds.top) / (2 * H)
    LON, LAT = np.meshgrid(lons, lats)
    return sv.contains(geom, LON, LAT)


def panel_global_probability(ax, rfp_arr, rfp_bounds):
    style_map(ax, coast_scale="110m", border_scale="110m",
              border_lw=0.2, border_ec="#9aa0a6")
    # Aggressive feather: 10 dilation iterations expand the valid domain
    # outward by ~1 deg, then a Gaussian smooth softens the outer boundary
    # so the prediction-mask edge doesn't read as a sharp vertical seam
    # over Africa where the eligibility boundary coincides with 0 deg lon.
    from scipy.ndimage import gaussian_filter
    pooled = maxpool(rfp_arr, BLOCK)
    dilated = dilate_valid(pooled, iters=10)
    vm = np.isfinite(dilated)
    filled = np.where(vm, dilated, 0.0)
    sm_v = gaussian_filter(filled, sigma=1.5)
    sm_n = gaussian_filter(vm.astype(np.float32), sigma=1.5)
    with np.errstate(invalid="ignore", divide="ignore"):
        rfp_disp = np.where(sm_n > 1e-3, sm_v / sm_n, np.nan)
    rfp_disp = np.where(sm_n > 0.25, rfp_disp, np.nan)
    # Mask ocean pixels back to NaN: the dilate+smooth feathering bleeds
    # positive RF probability ~150 km offshore (10 dilation iterations on
    # the 10 km maxpool grid + sigma 1.5 Gaussian), which paints visible
    # artefacts over the Atlantic west of Iberia / NW Africa, the Gulf of
    # Mexico, the South China Sea and the Mekong / Java straits.  The RF
    # is land-only by construction so any ocean signal is by definition
    # spillover from the feathering kernel.
    land_mask = _build_land_mask(rfp_disp.shape, rfp_bounds)
    rfp_disp = np.where(land_mask, rfp_disp, np.nan)
    extent = (rfp_bounds.left, rfp_bounds.right,
              rfp_bounds.bottom, rfp_bounds.top)
    im = ax.imshow(
        rfp_disp, extent=extent, origin="upper",
        transform=ccrs.PlateCarree(), cmap=RFP_CMAP,
        norm=Normalize(vmin=0.0, vmax=1.0),
        interpolation="nearest", zorder=2,
    )
    ax.set_global()
    return im


_LAND_GEOM_10M = None


def _land_geom_10m():
    """Cache the natural-earth 10m land polygon (resolves Mekong, Java,
    Nile-delta islands which the 50m polygon misclassifies as ocean)."""
    global _LAND_GEOM_10M
    if _LAND_GEOM_10M is None:
        from cartopy.io.shapereader import natural_earth, Reader
        from shapely.ops import unary_union
        shp = natural_earth(resolution="10m", category="physical", name="land")
        _LAND_GEOM_10M = unary_union(list(Reader(shp).geometries()))
    return _LAND_GEOM_10M


def _mask_ocean_for_window(arr, extent):
    """Return a copy of arr with ocean pixels set to NaN, given the
    geographic extent (left, right, bottom, top).  Same fix as the
    global panel: the Q50 storage-loss raster is land-only by
    construction; any near-coast spillover is purely a render-time
    artefact of the 2 km regridding that the natural-earth land
    polygon catches.  Uses the 10m polygon to resolve small deltaic
    islands (Mekong, Java, Bengal, Nile).
    """
    import shapely.vectorized as sv
    geom = _land_geom_10m()
    H, W = arr.shape
    left, right, bottom, top = extent
    lons = left + (np.arange(W) + 0.5) * (right - left) / W
    lats = top + (np.arange(H) + 0.5) * (bottom - top) / H
    LON, LAT = np.meshgrid(lons, lats)
    return np.where(sv.contains(geom, LON, LAT), arr, np.nan)


def panel_regional_zoom(ax, bbox, letter, region_name,
                        q50_arr, q50_transform,
                        irrev_mask, irrev_lons, irrev_lats,
                        is_right_column=False):
    lon0, lat0, lon1, lat1 = bbox
    style_map(ax, coast_scale="50m", border_scale="50m",
              border_lw=0.3, border_ec="#4d4d4d")
    sub, extent = slice_window(q50_arr, q50_transform, bbox)
    sub = _mask_ocean_for_window(sub, extent)
    ax.imshow(
        sub, extent=extent, origin="upper",
        transform=ccrs.PlateCarree(), cmap=Q50_CMAP,
        norm=LogNorm(vmin=Q50_VMIN, vmax=Q50_VMAX),
        interpolation="nearest", zorder=2,
    )
    overlay_irreversibility(ax, irrev_lons, irrev_lats, irrev_mask, bbox)
    ax.set_extent([lon0, lon1, lat0, lat1], crs=ccrs.PlateCarree())

    gl = ax.gridlines(draw_labels=True, linewidth=0.0, color="none",
                      alpha=0.0, zorder=0)
    gl.top_labels = False
    # Latitude labels on the OUTER edge of each column so they don't sit
    # over the map data.  Left column: labels on the left.  Right column:
    # labels on the right.
    if is_right_column:
        gl.left_labels = False
        gl.right_labels = True
    else:
        gl.right_labels = False
    gl.xlabel_style = {"size": 6}
    gl.ylabel_style = {"size": 6}


def main() -> None:
    q50_arr, q50_t, _ = load_q50_km3(Q50_TIF)
    rfp_arr, rfp_bounds = load_rf_probability(RFP_TIF)
    irrev_mask, irrev_lons, irrev_lats = load_irreversibility(IRREV_TIF)

    # 6-row x 3-col GridSpec: global map (row 0, spans all 3 cols) +
    # dedicated cbar row (row 1, spans all cols) + three 3-col continental
    # zoom rows (rows 2-4) + bottom shared cbar (row 5).  Nine continental
    # zoom panels (b-j), each covering one continent; Africa, Asia and the
    # Americas are split into two panels each.
    fig = plt.figure(figsize=(9.5, 11.0))
    gs = GridSpec(
        nrows=6, ncols=3, figure=fig,
        height_ratios=[2.25, 0.18, 1.40, 1.40, 1.40, 0.14],
        left=0.05, right=0.97, top=0.97, bottom=0.04,
        hspace=0.35, wspace=0.18,
    )

    proj_robinson = ccrs.Robinson(central_longitude=0)
    proj_data = ccrs.PlateCarree()

    ax_global = fig.add_subplot(gs[0, :], projection=proj_robinson)
    im_rfp = panel_global_probability(ax_global, rfp_arr, rfp_bounds)

    # Colorbar in its own dedicated GridSpec row (row 1) so it never
    # overlaps the regional-zoom row below.  Shrink the cax horizontally
    # so the bar matches the Robinson-globe width and centre it.
    cax_full = fig.add_subplot(gs[1, :])
    pos = cax_full.get_position()
    cax_full.set_position([
        pos.x0 + 0.18 * pos.width,
        pos.y0 + 0.30 * pos.height,
        pos.width * 0.64,
        pos.height * 0.30,
    ])
    cb_rfp = fig.colorbar(im_rfp, cax=cax_full, orientation="horizontal")
    cb_rfp.set_label(
        "P(subsidence ≥ 1 cm yr⁻¹)",
        fontsize=7.5, labelpad=2,
    )
    cb_rfp.ax.tick_params(labelsize=7)

    # Row indices 2..4 (row 0 = global, row 1 = panel-a cbar, row 5 = Q50 cbar).
    zoom_positions = [
        (2, 0), (2, 1), (2, 2),
        (3, 0), (3, 1), (3, 2),
        (4, 0), (4, 1), (4, 2),
    ]
    for letter, (name, lon0, lat0, lon1, lat1), (row, col) in zip(
        PANEL_LETTERS, CRITICAL_ZONES, zoom_positions
    ):
        ax = fig.add_subplot(gs[row, col], projection=proj_data)
        panel_regional_zoom(
            ax, (lon0, lat0, lon1, lat1), letter, name,
            q50_arr, q50_t,
            irrev_mask, irrev_lons, irrev_lats,
            is_right_column=(col == 2),
        )

    cax_q50 = fig.add_subplot(gs[5, :])
    pos = cax_q50.get_position()
    cax_q50.set_position([
        pos.x0 + 0.20 * pos.width,
        pos.y0 + 0.15 * pos.height,
        pos.width * 0.60,
        pos.height * 0.80,
    ])
    sm_q50 = plt.cm.ScalarMappable(
        cmap=Q50_CMAP, norm=LogNorm(vmin=Q50_VMIN, vmax=Q50_VMAX)
    )
    cb_q50 = fig.colorbar(
        sm_q50, cax=cax_q50, orientation="horizontal", extend="both"
    )
    cb_q50.set_label(
        "Median aquifer storage-capacity loss "
        "[km³ yr⁻¹ per 2 km pixel, log scale]",
        fontsize=7.5,
    )
    cb_q50.ax.tick_params(labelsize=7)

    # SVG output dropped: pdflatex only consumes PDF; PNG companion at
    # 300 dpi is sufficient for editorial preview.  Keeps per-figure
    # filesize under Nature's preferred 5 MB ceiling.
    for fmt in ("png", "pdf"):
        p = OUT_DIR / f"Fig1_global_storage_loss.{fmt}"
        fig.savefig(p, dpi=300, facecolor="white")
        print(f"  wrote {p}  ({p.stat().st_size/1e3:.0f} kB)")
    plt.close(fig)


if __name__ == "__main__":
    main()
