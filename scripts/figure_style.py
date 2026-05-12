"""Nature-portfolio rcParams for every figure script.

Call ``apply_nature_rcparams()`` at the top of each ``plot_*.py`` /
``make_*.py`` script so the figure stack shares one font, axis, and
spine convention.  The settings follow the Nature flagship visual
signature observed across the ten reference papers (Hasan 2023,
Jasechko 2024, Rodell 2018, Ohenhen 2024, Dalin 2017, Nicholls 2021,
Graham 2020, Messager 2016, Taylor 2013, Scanlon 2018):

    * sans-serif Helvetica/Arial,
    * L-spine only (no top/right),
    * inward tick-marks,
    * 7.5 pt tick / 9 pt label / 9 pt title,
    * frameless legends,
    * Type 42 fonts in PDF/PS for editorial text-mining.

The helper is intentionally idempotent so it can be called more than
once without surprise.
"""
from __future__ import annotations

import matplotlib as mpl


def apply_nature_rcparams() -> None:
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
            "font.size": 9,
            "axes.labelsize": 9,
            "axes.titlesize": 9,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.6,
            "xtick.labelsize": 7.5,
            "ytick.labelsize": 7.5,
            "xtick.direction": "in",
            "ytick.direction": "in",
            "xtick.major.width": 0.6,
            "ytick.major.width": 0.6,
            "xtick.minor.width": 0.4,
            "ytick.minor.width": 0.4,
            "legend.fontsize": 7.5,
            "legend.frameon": False,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
        }
    )
