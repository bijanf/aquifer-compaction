"""Per-cell observed-vs-predicted scatter at named GRACE-blind-spot hotspots.

Gemini-audit response (round 3): the prior `tables/blindspot_validation.tex`
used regional "typical envelopes" rather than exact per-cell model output,
which does not break the circularity the reviewer flagged.  This script
extracts the model's predicted capacity-loss rate at the EXACT 1 deg cell
containing each hotspot's centroid (read from
``model_output/grace/capacity_loss_1deg.tif``), pairs it with the
literature-published independent surface subsidence rate, converts the
observed mm/yr to cm/yr water-equivalent at the median porosity n=0.35
used in the irreversibility criterion, and renders a 1:1 scatter plot.

Cells used (lon, lat):
    Mexico City        -99.0  19.5     Chaussard 2021  ~250  mm/yr (range 50-380)
    Jakarta           107.0  -6.0      Chaussard 2013  ~200  mm/yr (range 150-280)
    Bangkok           100.5  13.75     Aobpaet 2013    ~40   mm/yr (range 30-50)
    Ho Chi Minh       106.7  10.8      Erban 2014      ~25   mm/yr (range 10-40)
    Dhaka              90.4  23.7      Higgins 2014    ~10   mm/yr (range 3-18)
    Mississippi delta -91.5  30.5      Dixon 2006      ~15   mm/yr (range 6-25)

Outputs
-------
- model_output/grace/blindspot_perCell_validation.json
- figures/nat_commun/FigED_blindspot_scatter.{pdf,png}
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import rasterio

REPO = Path(__file__).resolve().parents[1]
CAP_TIF = REPO / "model_output" / "grace" / "capacity_loss_1deg.tif"
OUT_DIR = REPO / "figures" / "nat_commun"
JSON_OUT = REPO / "model_output" / "grace" / "blindspot_perCell_validation.json"
OUT_DIR.mkdir(parents=True, exist_ok=True)

try:
    from scripts.figure_style import apply_nature_rcparams
    apply_nature_rcparams()
except Exception:
    pass

POROSITY = 0.35  # paper-text median porosity used in irreversibility criterion

HOTSPOTS = [
    # name,                 lon,    lat,    obs_mid_mm_yr, obs_lo, obs_hi, ref_short
    ("Mexico City",         -99.0,  19.5,   250.0,    50.0, 380.0, "Chaussard 2021"),
    ("Jakarta",              107.0,  -6.0,  200.0,   150.0, 280.0, "Chaussard 2013"),
    ("Bangkok",              100.5,  13.75,  40.0,    30.0,  50.0, "Aobpaet 2013"),
    ("Ho Chi Minh",          106.7,  10.8,   25.0,    10.0,  40.0, "Erban 2014"),
    ("Dhaka",                 90.4,  23.7,   10.0,     3.0,  18.0, "Higgins 2014"),
    ("Mississippi delta",    -91.5,  30.5,   15.0,     6.0,  25.0, "Dixon 2006"),
]


def _sample_raster(arr: np.ndarray, transform, lon: float, lat: float) -> float:
    """Return raster value at (lon, lat) via inverse-transform sampling."""
    inv = ~transform
    col, row = inv * (lon, lat)
    col_i, row_i = int(np.floor(col)), int(np.floor(row))
    H, W = arr.shape
    if not (0 <= row_i < H and 0 <= col_i < W):
        return float("nan")
    v = arr[row_i, col_i]
    return float(v) if np.isfinite(v) else float("nan")


def _obs_to_we_cmyr(mm_yr: float, n: float = POROSITY) -> float:
    """Observed surface subsidence (mm/yr) -> water-equivalent capacity loss (cm/yr).

    n * (m/yr surface) = m/yr w.e.  -> 100 * n * (mm/yr) / 1000 = cm/yr w.e.
    """
    return 0.1 * n * mm_yr


def main() -> None:
    print("=== Per-cell blind-spot validation scatter ===")
    with rasterio.open(CAP_TIF) as src:
        arr = src.read(1).astype(np.float64)
        nd = src.nodata
        transform = src.transform
    if nd is not None:
        arr = np.where(arr == nd, np.nan, arr)

    rows = []
    for name, lon, lat, obs_mid, obs_lo, obs_hi, ref in HOTSPOTS:
        pred_we = _sample_raster(arr, transform, lon, lat)
        obs_we_mid = _obs_to_we_cmyr(obs_mid)
        obs_we_lo = _obs_to_we_cmyr(obs_lo)
        obs_we_hi = _obs_to_we_cmyr(obs_hi)
        rows.append(dict(
            name=name, lon=lon, lat=lat,
            predicted_cmyr_we=pred_we,
            observed_mm_yr_mid=obs_mid,
            observed_mm_yr_lo=obs_lo,
            observed_mm_yr_hi=obs_hi,
            observed_cmyr_we_mid=obs_we_mid,
            observed_cmyr_we_lo=obs_we_lo,
            observed_cmyr_we_hi=obs_we_hi,
            reference=ref,
        ))
        print(f"  {name:22s} pred={pred_we:.4f} cm/yr w.e.  "
              f"obs={obs_we_mid:.3f} (range {obs_we_lo:.3f}-{obs_we_hi:.3f}) "
              f"-- {ref}")

    JSON_OUT.write_text(json.dumps(rows, indent=2))
    print(f"  wrote {JSON_OUT.relative_to(REPO)}")

    # ---- Figure: log-log 1:1 scatter ----
    fig, ax = plt.subplots(figsize=(5.6, 5.0))
    cmap = plt.get_cmap("tab10")
    for i, r in enumerate(rows):
        if not np.isfinite(r["predicted_cmyr_we"]):
            continue
        x = r["observed_cmyr_we_mid"]
        x_lo = r["observed_cmyr_we_lo"]
        x_hi = r["observed_cmyr_we_hi"]
        y = r["predicted_cmyr_we"]
        ax.errorbar(
            x, y, xerr=[[x - x_lo], [x_hi - x]],
            fmt="o", color=cmap(i), ms=8, capsize=3,
            ecolor=cmap(i), elinewidth=1.0, alpha=0.85,
            label=f"{r['name']}",
        )

    # 1:1 reference + 10x and 1/10x guides
    lo, hi = 1e-3, 50.0
    xs = np.array([lo, hi])
    ax.plot(xs, xs, color="#333", lw=1.0, ls="-", label="1:1")
    ax.plot(xs, 0.1 * xs, color="#888", lw=0.7, ls="--", label="1:10")
    ax.plot(xs, 10.0 * xs, color="#888", lw=0.7, ls=":", label="10:1")
    # Blind-spot threshold (cap > 0.02 cm/yr) horizontal floor — labelled
    # in the legend rather than inline so the marker doesn't sit on the data.
    ax.axhline(0.02, color="#9e2a2b", lw=0.6, alpha=0.5,
               label="blind-spot threshold (0.02 cm yr$^{-1}$ w.e.)")

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_xlabel(
        "Observed surface subsidence converted to capacity loss\n"
        f"(cm yr$^{{-1}}$ water-equivalent at $n$={POROSITY})",
        fontsize=8.5,
    )
    ax.set_ylabel(
        "Model predicted capacity loss\n(cm yr$^{-1}$ water-equivalent)",
        fontsize=8.5,
    )
    ax.tick_params(labelsize=7.5)
    ax.legend(
        loc="lower right", fontsize=6.5, frameon=False,
        handlelength=1.4, ncol=2,
    )

    fig.tight_layout()
    for ext in ("pdf", "png"):
        out = OUT_DIR / f"FigED_blindspot_scatter.{ext}"
        fig.savefig(out, dpi=260 if ext == "png" else None, bbox_inches="tight")
        print(f"  wrote {out.relative_to(REPO)}")
    plt.close(fig)


if __name__ == "__main__":
    main()
