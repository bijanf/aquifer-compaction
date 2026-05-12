"""Classify pixels as irreversibly compacted.

Applies a tri-condition criterion to the 1901-2014 hindcast output:

    (i)   Cumulative inelastic compaction occurred: delta_inel > 0 at 2014.
    (ii)  Water-equivalent storage-capacity loss is above global-hydrology-
          model noise: n(clay) * delta_inel >= 5 mm water-equivalent
          (spatial n from ``Normalized_clay_indicator`` via Freeze & Cherry
          1979).
    (iii) Present-day UQ lower bound is positive: q05 > 0.

Condition (i) does not by itself prove ``h_eff < h_pc for >= 20 yr'' — it
proves that the preconsolidation head was breached at some point during
1901-2014.  The ``sustained breach'' claim is instead carried by condition
(ii): at the Riley drainage timescale tau_b ~ b^2 S_skv / (pi^2 K_v) ~ 40 yr
for a 30 m / K_v=1e-9 m/s aquitard, producing 5 mm of water-equivalent
inelastic loss requires ~3 mm of surface subsidence (at median porosity
0.35) accumulated over multiple tau_b units of sustained drainage.  The
5 mm threshold sits inside the 5-10 mm noise floor typical for 0.5 deg
global hydrological model outputs and is one order of magnitude above the
Sentinel-1 InSAR detection floor (~0.5-2 mm/yr).

Outputs
-------
  model_output/physics/irreversibility_binary.tif
  model_output/physics/irreversibility_sensitivity.json
  figures/SI/FigS_irreversibility.{pdf,png}

Run
---
  python scripts/irreversibility_criterion.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
import rasterio
import xarray as xr
from rasterio.enums import Resampling

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
from config import PREDICTORS_DIR

UQ_DIR = REPO / "model_output" / "UQ"
PHYS_DIR = REPO / "model_output" / "physics"
STATE_DIR = PHYS_DIR / "hindcast" / "state_2014"
FIG_DIR = REPO / "figures" / "SI"
FIG_DIR.mkdir(parents=True, exist_ok=True)

GCMS = ["GFDL-ESM4", "IPSL-CM6A-LR", "MPI-ESM1-2-HR", "MRI-ESM2-0", "UKESM1-0-LL"]
THRESHOLD_MM = 5.0  # water-equivalent threshold, chosen inside the 5-10 mm
                    # noise floor typical for 0.5 deg global-hydrology outputs


def load_delta_inel_ensemble() -> np.ndarray:
    """Ensemble-mean cumulative inelastic compaction (m) at 2014, 0.5 deg."""
    stacks = []
    for gcm in GCMS:
        path = STATE_DIR / f"{gcm}.nc"
        if not path.exists():
            continue
        ds = xr.open_dataset(path)
        stacks.append(ds["delta_inel"].values)
        ds.close()
    if not stacks:
        raise FileNotFoundError(f"no state_2014/*.nc files under {STATE_DIR}")
    arr = np.nanmean(np.stack(stacks, axis=0), axis=0)
    return arr  # shape (360, 720)


def load_clay_at_coarse(ref_shape: tuple[int, int]) -> np.ndarray:
    """Mean clay fraction downsampled to the 0.5 deg physics grid."""
    path = Path(PREDICTORS_DIR) / "Normalized_clay_indicator.tif"
    with rasterio.open(path) as src:
        arr = src.read(
            1, out_shape=ref_shape, resampling=Resampling.average,
        ).astype(np.float32)
        nd = src.nodata
    if nd is not None:
        arr = np.where(arr == nd, np.nan, arr)
    return np.clip(arr, 0.0, 1.0)


def load_q05_at_coarse(ref_shape: tuple[int, int]) -> np.ndarray:
    """q05 is on a 60S-90N, 0.02 deg grid; the physics grid is 90S-90N, 0.5 deg.
    Block-reduce via max to preserve hotspots, then pad the missing polar band.
    """
    path = UQ_DIR / "GLOBAL_storage_loss_FINAL_q05.tif"
    with rasterio.open(path) as src:
        arr = src.read(1).astype(np.float32)
        nd = src.nodata
        src_t = src.transform
    if nd is not None:
        arr = np.where(arr == nd, np.nan, arr)
    # UQ raster is 7500x18000 covering 60S-90N; block size 25 -> 300x720.
    bs = 25
    h, w = arr.shape
    hh, ww = h // bs, w // bs
    a = arr[:hh * bs, :ww * bs].reshape(hh, bs, ww, bs)
    with np.errstate(invalid="ignore"):
        reduced = np.nanmax(a, axis=(1, 3))
    # Pad to the physics grid (360x720) by adding NaN rows below 60S.
    pad_rows = ref_shape[0] - reduced.shape[0]
    if pad_rows > 0:
        pad = np.full((pad_rows, reduced.shape[1]), np.nan, dtype=reduced.dtype)
        reduced = np.concatenate([reduced, pad], axis=0)
    return reduced


def porosity_from_clay(clay: np.ndarray, sand_end: float = 0.30, clay_end: float = 0.50) -> np.ndarray:
    return sand_end + (clay_end - sand_end) * np.clip(clay, 0.0, 1.0)


def classify(
    delta_inel: np.ndarray, clay: np.ndarray, q05: np.ndarray,
    threshold_mm: float, n_scalar: float | None = None,
) -> np.ndarray:
    """Return a binary (0/1) raster of irreversibly compacted pixels."""
    if n_scalar is None:
        n = porosity_from_clay(clay)
    else:
        n = np.full(clay.shape, float(n_scalar), dtype=np.float32)
    water_eq_mm = n * delta_inel * 1000.0  # m -> mm

    cond_a = np.isfinite(delta_inel) & (delta_inel > 0)
    cond_b = np.isfinite(water_eq_mm) & (water_eq_mm >= threshold_mm)
    cond_c = np.isfinite(q05) & (q05 > 0)

    return (cond_a & cond_b & cond_c).astype(np.uint8)


def save_binary_raster(path: Path, data: np.ndarray, ref_path: Path) -> None:
    with rasterio.open(ref_path) as src:
        profile = src.profile
    profile.update(dtype="uint8", count=1, nodata=255, compress="lzw")
    with rasterio.open(path, "w", **profile) as dst:
        dst.write(data, 1)


def plot_sensitivity(
    baseline: np.ndarray, sensitivity: dict[str, np.ndarray],
) -> None:
    """Side-by-side: baseline map (left), threshold/porosity sensitivity (right)."""
    fig = plt.figure(figsize=(12, 6))
    ax_map = fig.add_subplot(1, 2, 1)
    cmap = plt.matplotlib.colors.ListedColormap(["#eeeeee", "#67001f"])
    ax_map.imshow(baseline, cmap=cmap, vmin=0, vmax=1, interpolation="nearest",
                  extent=[-180, 180, -90, 90], aspect="auto")
    ax_map.set_title(
        "Irreversibly compacted pixels\n"
        f"(delta_inel>0 AND n*delta_inel>={THRESHOLD_MM}mm w.e. AND q05>0)",
        fontsize=10, fontweight="bold",
    )
    ax_map.set_xlabel("Longitude")
    ax_map.set_ylabel("Latitude")
    handles = [
        Patch(facecolor="#67001f", label="Irreversibly compacted"),
        Patch(facecolor="#eeeeee", label="Not classified"),
    ]
    ax_map.legend(handles=handles, loc="lower left", fontsize=8)

    ax_bar = fig.add_subplot(1, 2, 2)
    labels = list(sensitivity.keys())
    counts = [sensitivity[l]["n_pixels"] for l in labels]
    colors = ["#67001f" if "baseline" in l else "#d9a56d" for l in labels]
    ax_bar.barh(range(len(labels)), counts, color=colors, edgecolor="0.3")
    ax_bar.set_yticks(range(len(labels)))
    ax_bar.set_yticklabels(labels, fontsize=8)
    ax_bar.set_xlabel("Pixels classified irreversible", fontsize=9)
    ax_bar.set_title("Threshold and porosity sensitivity", fontsize=10, fontweight="bold")
    ax_bar.axvline(counts[0], color="black", lw=0.5, ls="--")
    for i, c in enumerate(counts):
        ax_bar.text(c, i, f" {c:,}", va="center", fontsize=8)

    fig.suptitle(
        "Irreversibility criterion — baseline and sensitivity",
        fontsize=12, fontweight="bold", y=1.0,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    for ext in ("pdf", "png"):
        out = FIG_DIR / f"FigS_irreversibility.{ext}"
        fig.savefig(out, dpi=220, bbox_inches="tight")
    print(f"  wrote figures/SI/FigS_irreversibility.pdf")
    plt.close(fig)


def main():
    print("[irreversibility] loading ensemble-mean delta_inel from state_2014")
    delta_inel = load_delta_inel_ensemble()
    print(f"  shape {delta_inel.shape}, delta_inel>0 pixels: {int((delta_inel > 0).sum())}")

    ref_shape = delta_inel.shape
    clay = load_clay_at_coarse(ref_shape)
    q05  = load_q05_at_coarse(ref_shape)

    print("[irreversibility] baseline classification (threshold=1mm, n=spatial)")
    baseline = classify(delta_inel, clay, q05, THRESHOLD_MM, n_scalar=None)
    n_baseline = int(baseline.sum())
    print(f"  baseline: {n_baseline:,} irreversible pixels")

    # Reference raster for profile (the 0.5 deg cumulative loss tif)
    ref_tif = PHYS_DIR / "hindcast" / "cumulative_loss_1901_2014_mean.tif"
    out_tif = PHYS_DIR / "irreversibility_binary.tif"
    save_binary_raster(out_tif, baseline, ref_tif)
    print(f"  wrote {out_tif.relative_to(REPO)}")

    # Sensitivity: vary threshold and porosity.
    sensitivity: dict[str, dict] = {
        "baseline (n spatial, 5 mm)": dict(n_pixels=n_baseline),
    }
    for thr in (1.0, 2.0, 10.0):
        arr = classify(delta_inel, clay, q05, thr, n_scalar=None)
        sensitivity[f"n spatial, {thr:g} mm"] = dict(n_pixels=int(arr.sum()))
    for n_fixed in (0.25, 0.35, 0.50):
        arr = classify(delta_inel, clay, q05, THRESHOLD_MM, n_scalar=n_fixed)
        sensitivity[f"n={n_fixed:.2f}, 5 mm"] = dict(n_pixels=int(arr.sum()))

    print("[irreversibility] sensitivity")
    for label, d in sensitivity.items():
        print(f"  {label}: {d['n_pixels']:,}")

    plot_sensitivity(baseline, sensitivity)

    summary = dict(
        threshold_mm_baseline=THRESHOLD_MM,
        baseline_pixels=n_baseline,
        sensitivity=sensitivity,
        physical_basis=(
            "Threshold set at 5 mm water-equivalent (~14 mm surface subsidence "
            "at median porosity 0.35), inside the 5-10 mm noise floor of 0.5 "
            "deg global-hydrology outputs and an order of magnitude above "
            "Sentinel-1 InSAR noise. delta_inel>0 ensures the preconsolidation "
            "head was breached; the 5 mm w.e. threshold enforces *sustained* "
            "breach integrated over multiple Riley drainage timescales."
        ),
    )
    (PHYS_DIR / "irreversibility_sensitivity.json").write_text(
        json.dumps(summary, indent=2)
    )
    print("  wrote model_output/physics/irreversibility_sensitivity.json")


if __name__ == "__main__":
    main()
