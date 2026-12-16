"""Figure: modelled year of first threshold crossing against documented onset of subsidence at 16 sites.

Reads preconsolidation_reference_sensitivity.json (and response_time_sensitivity.json as a cross-check).
Writes documented_onset_comparison.pdf and .png.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

import figure_style_supplement as fs

# (name in the results file, name in the key, documented onset year from the literature)
SITES = [
    ("Pixley CA", "San Joaquin Valley, Pixley", 1926),
    ("Santa Clara Valley CA", "Santa Clara Valley", 1918),
    ("Eloy AZ", "Eloy", 1945),
    ("Houston", "Houston-Galveston", 1943),
    ("Mexico City", "Mexico City", 1891),
    ("Venice", "Venice", 1930),
    ("Ravenna", "Ravenna", 1950),
    ("Bangkok", "Bangkok", 1957),
    ("Ho Chi Minh City", "Ho Chi Minh City", 1997),
    ("Hanoi", "Hanoi", 1990),
    ("Jakarta", "Jakarta", 1974),
    ("Taipei", "Taipei", 1955),
    ("Shanghai", "Shanghai", 1921),
    ("Beijing", "Beijing", 1935),
    ("Tokyo", "Tokyo", 1900),
    ("Osaka", "Osaka", 1928),
]
PANELS = [
    ("watergap", "R0", "WaterGAP2-2e, median rule"),
    ("watergap", "R1", "WaterGAP2-2e, own-minimum rule"),
    ("cwatm", "R0", "CWatM, median rule"),
    ("cwatm", "R1", "CWatM, own-minimum rule"),
]
LIM = (1880, 2020)


def first_crossing(p: dict, m: str, rule: str) -> list:
    out = []
    for key, _, _ in SITES:
        s = p[m]["s_1"][rule]["sites"][key]
        out.append(s.get("median_first_year_of_crossing_models") if s.get("eligible") else None)
    return out


def check_consistency(p: dict, r: dict) -> None:
    """The reference-rule values in both files must agree."""
    for m in fs.MODEL_NAMES:
        for i, (key, _, _) in enumerate(SITES):
            q = r[m]["s_1"]["sites"][key]
            if not q.get("eligible"):
                continue
            ys = [
                v["first_crossing_year"]
                for v in q["per_gcm"].values()
                if isinstance(v["first_crossing_year"], (int, float))
            ]
            ref = float(np.median(ys)) if ys else None
            assert ref == first_crossing(p, m, "R0")[i], (m, key)


INK = "#222222"
MARKER_R = 2.1  # marker radius in points
BOX_W, BOX_H = 7.4, 6.4


def seg_dist(a, b, p) -> float:
    """Distance from point p to the segment a-b."""
    t = np.clip(np.dot(p - a, b - a) / max(np.dot(b - a, b - a), 1e-9), 0, 1)
    return float(np.hypot(*(a + t * (b - a) - p)))


def seg_cross(a, b, c, d) -> bool:
    """True if segment a-b properly crosses segment c-d."""

    def o(p, q, r):
        return np.sign((q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0]))

    return o(a, b, c) != o(a, b, d) and o(c, d, a) != o(c, d, b)


def box_point_dist(box, p) -> float:
    dx = max(box[0] - p[0], 0, p[0] - box[2])
    dy = max(box[1] - p[1], 0, p[1] - box[3])
    return float(np.hypot(dx, dy))


def box_hits_seg(box, a, b) -> bool:
    return any(
        box[0] - 0.6 < q[0] < box[2] + 0.6 and box[1] - 0.6 < q[1] < box[3] + 0.6
        for q in (a + t * (b - a) for t in np.linspace(0, 1, 25))
    )


def groups_of(pts, xs, ys, nums):
    """Merge markers that touch into one group with a joint label such as '1, 16'."""
    n = len(pts)
    parent = list(range(n))

    def find(a):
        while parent[a] != a:
            a = parent[a]
        return a

    for a in range(n):
        for _b in range(a + 1, n):
            pass  # every marker keeps its own number; overlapping markers are separated by spread() instead
    out = {}
    for a in range(n):
        out.setdefault(find(a), []).append(a)
    res = []
    for mem in out.values():
        mem = sorted(mem, key=lambda q: nums[q])
        res.append(
            (
                mem,
                np.mean([pts[q] for q in mem], axis=0),
                float(np.mean([xs[q] for q in mem])),
                float(np.mean([ys[q] for q in mem])),
                ", ".join(str(nums[q]) for q in mem),
            )
        )
    return res


def place_numbers(ax, xs, ys, nums, strip=False):
    """Place one label per marker group: no marker or leader crossed, no label touching a marker, a leader or the 1:1 line."""
    k = 72.0 / ax.figure.dpi
    pts = [np.array(ax.transData.transform((x, y))) * k for x, y in zip(xs, ys)]
    bb = ax.get_window_extent()
    lo = np.array([bb.x0, bb.y0]) * k
    hi = np.array([bb.x1, bb.y1]) * k
    p0 = np.array(ax.transData.transform((LIM[0], LIM[0]))) * k
    p1 = np.array(ax.transData.transform((LIM[1], LIM[1]))) * k
    dd = p1 - p0
    angles = list(range(0, 360, 15)) if not strip else [0, 180]
    radii = [6.5, 8, 10, 12, 14, 17, 20, 24, 28] if not strip else [6.5, 8.5, 10.5, 13]
    grp = groups_of(pts, xs, ys, nums)
    grp.sort(key=lambda g: -sum(np.hypot(*(g[1] - q)) < 14 for q in pts))
    boxes, segs, out = [], [], []
    for mem, c, xc, yc, label in grp:
        bw = 3.4 * len(label) + 1.4
        others = [q for a, q in enumerate(pts) if a not in mem]
        side_c = np.sign(dd[0] * (c[1] - p0[1]) - dd[1] * (c[0] - p0[0]))
        dist_c = abs(dd[0] * (c[1] - p0[1]) - dd[1] * (c[0] - p0[0])) / np.hypot(*dd)
        best = None
        for rad in radii:
            for a in angles:
                d = np.array([np.cos(np.radians(a)), np.sin(np.radians(a))]) * rad
                ctr = c + d
                box = (ctr[0] - bw / 2, ctr[1] - BOX_H / 2, ctr[0] + bw / 2, ctr[1] + BOX_H / 2)
                if box[0] < lo[0] or box[2] > hi[0] or box[1] < lo[1] or box[3] > hi[1]:
                    continue
                if any(box_point_dist(box, q) < MARKER_R + 1.0 for q in pts):
                    continue
                if any(
                    not (
                        box[2] + 1.0 < b[0]
                        or box[0] - 1.0 > b[2]
                        or box[3] + 1.0 < b[1]
                        or box[1] - 1.0 > b[3]
                    )
                    for b in boxes
                ):
                    continue
                leader = rad >= 8 or len(mem) > 1
                end = ctr - d * (min(bw / 2 + 0.6, rad * 0.5) / rad) if leader else None
                if leader:
                    if any(seg_dist(c, end, q) < MARKER_R + 1.2 for q in others):
                        continue
                    if any(seg_cross(c, end, s0, s1) for s0, s1 in segs):
                        continue
                    if any(box_hits_seg(b, c, end) for b in boxes):
                        continue
                    if not strip and dist_c > 2.5 and seg_cross(c, end, p0, p1):
                        continue
                if any(box_hits_seg(box, s0, s1) for s0, s1 in segs):
                    continue
                if not strip:
                    dist = abs(dd[0] * (ctr[1] - p0[1]) - dd[1] * (ctr[0] - p0[0])) / np.hypot(*dd)
                    if dist < BOX_H / 2 + 1.5:
                        continue
                    if (
                        leader
                        and dist_c > 2.5
                        and np.sign(dd[0] * (ctr[1] - p0[1]) - dd[1] * (ctr[0] - p0[0])) != side_c
                    ):
                        continue
                if not leader and any(box_point_dist(box, q) < 2.6 + 1.2 for q in others):
                    continue
                if not leader and any(np.hypot(*(ctr - q)) < rad + 2.5 for q in others):
                    continue
                best = (d, box, (c, end) if leader else None)
                break
            if best:
                break
        if best is None:
            raise RuntimeError("no free place for label " + label)
        boxes.append(best[1])
        if best[2]:
            segs.append(best[2])
        out.append((xc, yc, label, best[0], bw))
    return out


def annotate(ax, xs, ys, nums, strip=False):
    for x, y, label, d, bw in place_numbers(ax, xs, ys, nums, strip=strip):
        ax.annotate(
            label,
            (x, y),
            xytext=tuple(d),
            textcoords="offset points",
            ha="center",
            va="center",
            fontsize=6,
        )
        rad = np.hypot(*d)
        if rad >= 8 or "," in label:
            cut = min(bw / 2 + 0.6, rad * 0.5)
            ax.annotate(
                "",
                (x, y),
                xytext=tuple(d * (1 - cut / rad)),
                textcoords="offset points",
                arrowprops=dict(arrowstyle="-", lw=0.35, color="#444444", shrinkA=0, shrinkB=0),
            )


def spread(xd, yd, sx, sy, dmin=2 * MARKER_R + 1.6):
    """Move markers that would overlap apart (display only, in points) until every pair is at least dmin points apart."""
    P = np.c_[np.array(xd, float) * sx, np.array(yd, float) * sy]
    for _ in range(200):
        moved = False
        for a in range(len(P)):
            for b in range(a + 1, len(P)):
                v = P[b] - P[a]
                d = float(np.hypot(*v))
                if d < dmin:
                    u = v / d if d > 1e-9 else np.array([1.0, 0.0])
                    P[a] -= u * (dmin - d) / 2
                    P[b] += u * (dmin - d) / 2
                    moved = True
        if not moved:
            break
    return P[:, 0] / sx, P[:, 1] / sy


def draw_panel(ax, strip, p, m, rule):
    x = np.array([s[2] for s in SITES], float)
    y = first_crossing(p, m, rule)
    ax.fill_between(
        LIM, [LIM[0] - 15, LIM[1] - 15], [LIM[0] + 15, LIM[1] + 15], color=fs.LIGHT, alpha=0.7, lw=0
    )
    ax.plot(LIM, LIM, color=fs.GREY, lw=0.6)
    idx = [i for i, v in enumerate(y) if v is not None]
    sx = 60 * 72 / 25.4 / (LIM[1] - LIM[0])
    sy = 54 * 72 / 25.4 / (LIM[1] - LIM[0])
    xd, yd = spread(x[idx], [y[i] for i in idx], sx, sy)
    ax.plot(xd, yd, ls="none", marker="o", ms=2 * MARKER_R, color=INK, mec=INK, mew=0.3)
    ax.set_xlim(LIM)
    ax.set_ylim(LIM)
    ax.set_xticks([1880, 1920, 1960, 2000])
    ax.set_yticks([1880, 1920, 1960, 2000])
    nc = [i for i, v in enumerate(y) if v is None]
    strip.set_xlim(LIM)
    strip.set_ylim(0, 1)
    strip.set_yticks([0.5])
    strip.set_yticklabels(["none"])
    strip.tick_params(labelbottom=False, bottom=False)
    strip.set_ylabel("First crossing\n(year)", labelpad=3)
    strip.plot(
        x[nc],
        [0.5] * len(nc),
        ls="none",
        marker="o",
        ms=2 * MARKER_R,
        mfc="white",
        mec=INK,
        mew=0.8,
    )
    return idx, nc, x, y, xd, yd


def strip_levels(x: np.ndarray, nc: list) -> list:
    """Assign each marker in the strip to one of two rows so that close years do not share a row."""
    lev, last = {}, {0: -99.0, 1: -99.0}
    for i in sorted(nc, key=lambda q: x[q]):
        row = 0 if x[i] - last[0] >= 12 else (1 if x[i] - last[1] >= 12 else 0)
        lev[i] = row
        last[row] = x[i]
    return [0.27 if lev[i] == 0 else 0.73 for i in nc]


def key_axes(ax) -> None:
    ax.axis("off")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 16)
    for i, (_, name, _) in enumerate(SITES):
        yy = 15.5 - i
        ax.text(0.0, yy, f"{i + 1}", ha="left", va="center", fontsize=6, fontweight="bold")
        ax.text(0.11, yy, name, ha="left", va="center", fontsize=6)


def legend_row(fig, size) -> None:
    h = [
        Line2D([], [], ls="none", marker="o", mfc=INK, mec=INK, ms=3.6),
        Line2D([], [], ls="none", marker="o", mfc="white", mec=INK, mew=0.8, ms=3.6),
        Line2D([], [], color=fs.GREY, lw=0.6),
        Patch(facecolor=fs.LIGHT, alpha=0.7),
    ]
    fig.legend(
        h,
        [
            "Model crosses by 2014",
            "No crossing by 2014 (strip above panel, at documented onset)",
            "1:1 line",
            "Plus or minus 15 years",
        ],
        ncol=4,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.5 / size[1]),
        columnspacing=1.8,
    )


def build() -> plt.Figure:
    fs.setup()
    p = fs.load("preconsolidation_reference_sensitivity.json")
    check_consistency(p, fs.load("response_time_sensitivity.json"))
    size = (183, 184)
    fig = plt.figure(figsize=(size[0] * fs.MM, size[1] * fs.MM))
    cols = (14, 86)
    pw, ph, sh, gap = 60, 54, 15, 1.5
    bottoms = (106, 19)
    info = []
    for k, (m, rule, label) in enumerate(PANELS):
        r, c = divmod(k, 2)
        b0 = bottoms[r]
        ax = fs.axmm(fig, size, (cols[c], b0, pw, ph))
        st = fs.axmm(fig, size, (cols[c], b0 + ph + gap, pw, sh))
        info.append((ax, st) + draw_panel(ax, st, p, m, rule))
        top_strip = b0 + ph + gap + sh
        fig.text(
            (cols[c] - 8.0) / size[0],
            (top_strip + 4.5) / size[1],
            label.replace("own-minimum rule", "own-minimum rule"),
            fontsize=6.5,
            ha="left",
            va="top",
            fontweight="normal",
        )
        fs.fig_label(fig, size, "abcd"[k], cols[c] - 12, size[1] - (top_strip + 4.5))
        ax.set_xlabel("Documented onset (year)")
        if c == 0:
            ax.set_ylabel("Modelled first crossing (year)")
    for ax, st, idx, nc, x, _y, xd, yd in info:
        annotate(ax, xd, yd, [i + 1 for i in idx])
        lv = strip_levels(x, nc)
        st.lines[-1].set_data(x[nc], lv)
        annotate(st, x[nc], lv, [i + 1 for i in nc], strip=True)
    key_axes(fs.axmm(fig, size, (150, 106 + 54 - 16 * 5.2, 33, 16 * 5.2)))
    legend_row(fig, size)
    return fig


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=fs.FIGDIR)
    args = ap.parse_args()
    fs.save(build(), args.out, "documented_onset_comparison")


if __name__ == "__main__":
    main()
