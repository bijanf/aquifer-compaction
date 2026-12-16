"""Helpers shared by the three main-text figure scripts (map base, legend boxes, layout in mm)."""

from __future__ import annotations

import cartopy.crs as ccrs
import cartopy.feature as cfeature

import figure_style_supplement as fs

LAT_MIN, LAT_MAX = -58.0, 85.0


def top_box(H, l, top, w, h):
    """(left, bottom, width, height) in mm from a box given by its top edge (mm from top of figure)."""
    return (l, H - top - h, w, h)


def robinson_aspect():
    """Height over width of the Robinson map cropped to LAT_MIN..LAT_MAX."""
    p = ccrs.Robinson()
    x1, y1 = p.transform_point(180, 0, ccrs.PlateCarree())
    _, ytop = p.transform_point(0, LAT_MAX, ccrs.PlateCarree())
    _, ybot = p.transform_point(0, LAT_MIN, ccrs.PlateCarree())
    return (ytop - ybot) / (2 * x1)


def map_axes(fig, size_mm, left, top, width):
    H = size_mm[1]
    h = width * robinson_aspect()
    ax = fs.axmm(fig, size_mm, top_box(H, left, top, width, h), projection=ccrs.Robinson())
    ax.set_extent([-180, 180, LAT_MIN, LAT_MAX], crs=ccrs.PlateCarree())
    ax.spines["geo"].set_linewidth(0.4)
    return ax, h


def base_features(ax, land="#efeae3", ocean="#ffffff"):
    ax.add_feature(cfeature.OCEAN.with_scale("110m"), facecolor=ocean, edgecolor="none", zorder=0)
    ax.add_feature(cfeature.LAND.with_scale("110m"), facecolor=land, edgecolor="none", zorder=0)
    ax.add_feature(
        cfeature.COASTLINE.with_scale("110m"), linewidth=0.3, edgecolor="#333333", zorder=3
    )


def legend_box(fig, size_mm, box_top, left, width, height, handles, labels, ncol=1, **kw):
    """Legend with opaque white frame in its own axes (never over a panel)."""
    H = size_mm[1]
    ax = fs.axmm(fig, size_mm, top_box(H, left, box_top, width, height))
    ax.axis("off")
    leg = ax.legend(
        handles,
        labels,
        loc="center",
        ncol=ncol,
        frameon=True,
        facecolor="white",
        edgecolor="#888888",
        framealpha=1.0,
        borderpad=0.5,
        labelspacing=0.45,
        handlelength=2.6,
        columnspacing=1.5,
        **kw,
    )
    leg.get_frame().set_linewidth(0.5)
    return leg


def bbox_overlaps(fig, items):
    """Return pairs of artists (with get_window_extent) whose bounding boxes intersect."""
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    boxes = [(n, a.get_window_extent(r)) for n, a in items]
    out = []
    for i in range(len(boxes)):
        for j in range(i + 1, len(boxes)):
            if boxes[i][1].overlaps(boxes[j][1]):
                out.append((boxes[i][0], boxes[j][0]))
    return out
