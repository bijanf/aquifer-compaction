"""
SSP5-8.5 ensemble mean + inter-model standard deviation map.
Two-panel Robinson figure.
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


STEP = 10


def load_raster(name):
    p = UQ_DIR / name
    with rasterio.open(p) as src:
        data = src.read(1)
        t = src.transform
        h, w = data.shape
        nodata = src.nodata
    data = np.where(data == nodata, np.nan, data)
    data = data[::STEP, ::STEP]
    sh, sw = data.shape
    lons = t.c + np.arange(sw + 1) * t.a * STEP
    lats = t.f + np.arange(sh + 1) * t.e * STEP
    return data, lons, lats


def main():
    mean_data, lons, lats = load_raster("GLOBAL_storage_loss_ssp585_mean.tif")
    std_data, _, _ = load_raster("GLOBAL_storage_loss_ssp585_std.tif")

    mean_data = np.where(mean_data <= 0, np.nan, mean_data)
    std_data = np.where(std_data <= 0, np.nan, std_data)

    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(12, 10),
        subplot_kw={"projection": ccrs.Robinson()},
    )

    cmap_mean = plt.cm.YlOrRd.copy()
    cmap_mean.set_bad("white", alpha=0)
    cmap_std = plt.cm.Purples.copy()
    cmap_std.set_bad("white", alpha=0)

    for ax in [ax1, ax2]:
        ax.set_global()
        ax.add_feature(cfeature.COASTLINE, linewidth=0.3, color="grey")
        ax.add_feature(cfeature.BORDERS, linewidth=0.15, color="grey")

    vmax_mean = np.nanpercentile(mean_data[np.isfinite(mean_data)], 99)
    im1 = ax1.pcolormesh(
        lons, lats, mean_data, transform=ccrs.PlateCarree(),
        cmap=cmap_mean, vmin=0, vmax=vmax_mean, shading="flat",
    )
    ax1.set_title("SSP5-8.5 Ensemble Mean", fontsize=12, fontweight="bold")
    fig.colorbar(im1, ax=ax1, orientation="horizontal", fraction=0.03, pad=0.04,
                 label="Storage-capacity loss (m\u00b3 yr\u207b\u00b9 per pixel)")

    vmax_std = np.nanpercentile(std_data[np.isfinite(std_data)], 99)
    im2 = ax2.pcolormesh(
        lons, lats, std_data, transform=ccrs.PlateCarree(),
        cmap=cmap_std, vmin=0, vmax=vmax_std, shading="flat",
    )
    ax2.set_title("SSP5-8.5 Inter-Model Standard Deviation", fontsize=12, fontweight="bold")
    fig.colorbar(im2, ax=ax2, orientation="horizontal", fraction=0.03, pad=0.04,
                 label="Std. dev. of storage-capacity loss (m\u00b3 yr\u207b\u00b9 per pixel)")

    fig.suptitle(
        "CMIP6 28-Model Ensemble: SSP5-8.5 (2041\u20132060 vs 1995\u20132014)",
        fontsize=14, fontweight="bold", y=0.98,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    for ext in ["png", "pdf"]:
        fig.savefig(FIG_DIR / f"cmip6_ssp_uncertainty.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("Saved cmip6_ssp_uncertainty.png/pdf")


if __name__ == "__main__":
    main()
