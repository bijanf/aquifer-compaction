"""Shared style for the supplementary figures: fonts, sizes, colours, markers, saving.

Widths follow the 89 mm and 183 mm column rules; text is 5 to 7 pt sans-serif; PDFs embed TrueType fonts.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "data" / "analysis"
FIGDIR = HERE.parent / "figures"
MM = 1.0 / 25.4
W1, W2 = 89 * MM, 183 * MM

# Okabe and Ito colour-blind-safe colours
BLUE, ORANGE, GREEN, PURPLE = "#0072B2", "#D55E00", "#009E73", "#CC79A7"
GREY, LIGHT, BLACK = "#7F7F7F", "#D9D9D9", "#000000"

MODEL_NAMES = {"watergap": "WaterGAP2-2e", "cwatm": "CWatM"}
NAVY, AMBER = "#1b3a6b", "#e69f00"
MODEL_COLOUR = {"watergap": NAVY, "cwatm": AMBER}
MODEL_LW = {"watergap": 1.6, "cwatm": 0.9}
MODEL_WEIGHT = {"watergap": "thick", "cwatm": "thin"}
MODEL_DX = {"watergap": -1.3, "cwatm": 1.3}  # horizontal offset in points, same in every panel
RULE_NAMES = {
    "R0": "Median rule",
    "R1": "Own-minimum rule 1901 to 1920",
    "R2": "Own-minimum rule 1901 to 1950",
}
RULE_STYLE = {"R0": ("-", "o"), "R1": ("--", "s"), "R2": (":", "^")}
SCALE_LABEL = {"s_1": "10$^{-9}$", "s_10": "10$^{-10}$", "s_100": "10$^{-11}$"}
SCALE_VALUE = {"s_1": 1.0, "s_10": 10.0, "s_100": 100.0}


def setup() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": [
                "Arial",
                "Helvetica",
                "Liberation Sans",
                "Nimbus Sans",
                "DejaVu Sans",
            ],
            "font.size": 6,
            "axes.labelsize": 6.5,
            "axes.titlesize": 6.5,
            "xtick.labelsize": 6,
            "ytick.labelsize": 6,
            "legend.fontsize": 6,
            "axes.linewidth": 0.5,
            "xtick.major.width": 0.5,
            "ytick.major.width": 0.5,
            "xtick.major.size": 2.5,
            "ytick.major.size": 2.5,
            "xtick.minor.size": 1.5,
            "ytick.minor.size": 1.5,
            "xtick.minor.width": 0.4,
            "ytick.minor.width": 0.4,
            "lines.linewidth": 1.0,
            "lines.markersize": 3.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "legend.frameon": True,
            "legend.facecolor": "white",
            "legend.edgecolor": "#BBBBBB",
            "legend.framealpha": 1.0,
            "hatch.linewidth": 0.7,
            "legend.fancybox": False,
            "legend.borderpad": 0.4,
            "mathtext.fontset": "custom",
            "mathtext.rm": "sans",
            "mathtext.it": "sans:italic",
            "mathtext.bf": "sans:bold",
            "mathtext.default": "regular",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "savefig.dpi": 300,
            "figure.dpi": 150,
        }
    )


def shifted(ax, dx_pt: float):
    """Transform that moves artists horizontally by dx_pt points, so that coinciding markers stay visible."""
    from matplotlib.transforms import ScaledTranslation

    return ax.transData + ScaledTranslation(dx_pt / 72.0, 0, ax.figure.dpi_scale_trans)


def model_handle(m: str):
    from matplotlib.lines import Line2D

    return Line2D([], [], color=MODEL_COLOUR[m], lw=MODEL_LW[m])


def model_label(m: str) -> str:
    return f"{MODEL_NAMES[m]}, {MODEL_WEIGHT[m]} line"


def load(name: str):
    with open(DATA / name) as fh:
        return json.load(fh)


def panel_label(ax, letter: str, dx: float = -0.0, dy: float = 0.0, fig=None) -> None:
    """Bold lower-case panel letter just outside the top-left corner of the axes."""
    ax.annotate(
        letter,
        xy=(0, 1),
        xycoords="axes fraction",
        xytext=(-22 + dx, 6 + dy),
        textcoords="offset points",
        fontsize=8,
        fontweight="bold",
        ha="left",
        va="bottom",
    )


def axmm(fig, size_mm: tuple, box_mm: tuple, **kw):
    """Axes from a box (left, bottom, width, height) in mm on a figure of size (width, height) in mm."""
    W, H = size_mm
    l, b, w, h = box_mm
    return fig.add_axes([l / W, b / H, w / W, h / H], **kw)


def fig_label(fig, size_mm: tuple, letter: str, x_mm: float, top_mm: float) -> None:
    """Bold lower-case panel letter at x_mm from the left and top_mm from the top edge of the figure."""
    fig.text(
        x_mm / size_mm[0],
        1 - top_mm / size_mm[1],
        letter,
        fontsize=8,
        fontweight="bold",
        ha="left",
        va="top",
    )


def save(fig, out: Path, stem: str) -> None:
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / f"{stem}.pdf")
    fig.savefig(out / f"{stem}.png", dpi=300)
    plt.close(fig)
