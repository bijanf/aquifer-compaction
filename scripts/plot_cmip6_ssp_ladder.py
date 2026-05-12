"""
5-panel Robinson projection ladder: ensemble-mean storage loss per SSP.
"""
from pathlib import Path
import numpy as np
import rasterio
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import cartopy.feature as cfeature

REPO = Path(__file__).resolve().parent.parent
UQ_DIR = REPO / "model_output" / "UQ"
FIG_DIR = REPO / "figures"
FIG_DIR.mkdir(exist_ok=True)

SSPS = ["ssp119", "ssp126", "ssp245", "ssp370", "ssp585"]
SSP_LABELS = {
    "ssp119": "SSP1-1.9", "ssp126": "SSP1-2.6", "ssp245": "SSP2-4.5",
    "ssp370": "SSP3-7.0", "ssp585": "SSP5-8.5",
}

VMIN, VMAX = 0, 5e-8
STEP = 10


def load_loss(ssp):
    p = UQ_DIR / f"GLOBAL_storage_loss_{ssp}_mean.tif"
    with rasterio.open(p) as src:
        data = src.read(1)
        t = src.transform
        h, w = data.shape
        nodata = src.nodata
    data = np.where(data == nodata, np.nan, data)
    data = np.where(data <= 0, np.nan, data)
    data = data[::STEP, ::STEP]
    sh, sw = data.shape
    lons = t.c + np.arange(sw + 1) * t.a * STEP
    lats = t.f + np.arange(sh + 1) * t.e * STEP
    return data, lons, lats


def main():
    fig, axes = plt.subplots(
        5, 1, figsize=(10, 18),
        subplot_kw={"projection": ccrs.Robinson()},
    )
    cmap = plt.cm.YlOrRd.copy()
    cmap.set_bad("white", alpha=0)

    for ax, ssp in zip(axes, SSPS):
        data, lons, lats = load_loss(ssp)
        ax.set_global()
        ax.add_feature(cfeature.COASTLINE, linewidth=0.3, color="grey")
        ax.add_feature(cfeature.BORDERS, linewidth=0.15, color="grey")
        im = ax.pcolormesh(
            lons, lats, data, transform=ccrs.PlateCarree(),
            cmap=cmap, vmin=VMIN, vmax=VMAX, shading="flat",
        )
        ax.set_title(SSP_LABELS[ssp], fontsize=12, fontweight="bold")

    cbar = fig.colorbar(
        im, ax=axes, orientation="horizontal", fraction=0.03, pad=0.04,
        label="Permanent aquifer storage-capacity loss (m\u00b3 yr\u207b\u00b9 per pixel)",
    )
    fig.suptitle(
        "CMIP6 Multi-Model Ensemble Mean: 2041\u20132060 vs 1995\u20132014",
        fontsize=14, fontweight="bold", y=0.98,
    )
    fig.tight_layout(rect=[0, 0.03, 1, 0.96])
    for ext in ["png", "pdf"]:
        fig.savefig(FIG_DIR / f"cmip6_ssp_ladder.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved cmip6_ssp_ladder.png/pdf")


if __name__ == "__main__":
    main()
