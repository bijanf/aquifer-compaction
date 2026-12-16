"""Annual-mean tas and pr anomalies (2041-2060 minus 1995-2014) for the CMIP6 models
and SSPs (119, 126, 245, 370, 585) from the monthly archive under $CMIP6_ROOT; run
identifiers differ per model and are overridden where needed.
Output: /tmp/cmip6_anomalies/<ssp>/<model>_<var>_anom.nc
"""
import os
import sys
import glob
import json
import numpy as np
import xarray as xr
import traceback

BASE = os.environ.get("CMIP6_ROOT", "CMIP6")
OUTDIR = "/tmp/cmip6_anomalies"
os.makedirs(OUTDIR, exist_ok=True)

MODELS = {
    "ACCESS-CM2":       {"cmip": "CSIRO-ARCCSS", "ssp": "CSIRO-ARCCSS", "run": "r1i1p1f1"},
    "ACCESS-ESM1-5":    {"cmip": "CSIRO",        "ssp": "CSIRO",        "run": "r1i1p1f1"},
    "AWI-CM-1-1-MR":    {"cmip": "AWI",          "ssp": "AWI",          "run": "r1i1p1f1"},
    "BCC-CSM2-MR":      {"cmip": "BCC",          "ssp": "BCC",          "run": "r1i1p1f1"},
    "CAMS-CSM1-0":      {"cmip": "CAMS",         "ssp": "CAMS",         "run": "r1i1p1f1"},
    "CanESM5":          {"cmip": "CCCma",        "ssp": "CCCma",        "run": "r1i1p1f1"},
    "CanESM5-CanOE":    {"cmip": "CCCma",        "ssp": "CCCma",        "run": "r1i1p2f1"},
    "CESM2-WACCM":      {"cmip": "NCAR",         "ssp": "NCAR",         "run": "r1i1p1f1"},
    "CNRM-CM6-1":       {"cmip": "CNRM-CERFACS", "ssp": "CNRM-CERFACS", "run": "r1i1p1f2"},
    "CNRM-ESM2-1":      {"cmip": "CNRM-CERFACS", "ssp": "CNRM-CERFACS", "run": "r1i1p1f2"},
    "EC-Earth3":        {"cmip": "EC-Earth-Consortium", "ssp": "EC-Earth-Consortium", "run": "r1i1p1f1"},
    "EC-Earth3-Veg":    {"cmip": "EC-Earth-Consortium", "ssp": "EC-Earth-Consortium", "run": "r1i1p1f1"},
    "EC-Earth3-Veg-LR": {"cmip": "EC-Earth-Consortium", "ssp": "EC-Earth-Consortium", "run": "r1i1p1f1"},
    "FGOALS-f3-L":      {"cmip": "CAS",          "ssp": "CAS",          "run": "r1i1p1f1"},
    "FGOALS-g3":        {"cmip": "CAS",          "ssp": "CAS",          "run": "r1i1p1f1"},
    "GFDL-ESM4":        {"cmip": "NOAA-GFDL",    "ssp": "NOAA-GFDL",    "run": "r1i1p1f1"},
    "INM-CM4-8":        {"cmip": "INM",           "ssp": "INM",          "run": "r1i1p1f1"},
    "INM-CM5-0":        {"cmip": "INM",           "ssp": "INM",          "run": "r1i1p1f1"},
    "IPSL-CM6A-LR":     {"cmip": "IPSL",          "ssp": "IPSL",         "run": "r1i1p1f1"},
    "MCM-UA-1-0":       {"cmip": "UA",            "ssp": "UA",           "run": "r1i1p1f2"},
    "MIROC6":           {"cmip": "MIROC",         "ssp": "MIROC",        "run": "r1i1p1f1"},
    "MIROC-ES2L":       {"cmip": "MIROC",         "ssp": "MIROC",        "run": "r1i1p1f2"},
    "MPI-ESM1-2-HR":    {"cmip": "MPI-M",         "ssp": "DKRZ",         "run": "r1i1p1f1"},
    "MPI-ESM1-2-LR":    {"cmip": "MPI-M",         "ssp": "MPI-M",        "run": "r1i1p1f1"},
    "MRI-ESM2-0":       {"cmip": "MRI",           "ssp": "MRI",          "run": "r1i1p1f1"},
    "NorESM2-LM":       {"cmip": "NCC",           "ssp": "NCC",          "run": "r1i1p1f1"},
    "NorESM2-MM":       {"cmip": "NCC",           "ssp": "NCC",          "run": "r1i1p1f1"},
    "UKESM1-0-LL":      {"cmip": "MOHC",          "ssp": "MOHC",         "run": "r1i1p1f2"},
}

SSP119_MODELS = [
    "CAMS-CSM1-0", "CanESM5", "CNRM-ESM2-1", "EC-Earth3",
    "EC-Earth3-Veg", "EC-Earth3-Veg-LR", "GFDL-ESM4", "IPSL-CM6A-LR",
    "MIROC6", "MIROC-ES2L", "MRI-ESM2-0", "UKESM1-0-LL",
]

SSP_RUN_OVERRIDE = {
    ("ACCESS-ESM1-5", "ssp585"): "r10i1p1f1",
    ("CanESM5", "ssp585"): "r10i1p1f1",
    ("EC-Earth3", "ssp119"): "r4i1p1f1",
    ("EC-Earth3", "ssp585"): "r101i1p1f1",
}


def find_nc_files(vardir):
    pattern = os.path.join(vardir, "**", "*.nc")
    files = sorted(glob.glob(pattern, recursive=True))
    return files


def load_and_timmean(vardir, var, start_year, end_year):
    files = find_nc_files(vardir)
    if not files:
        raise FileNotFoundError(f"No NC files in {vardir}")

    datasets = []
    for f in files:
        datasets.append(xr.open_dataset(f, engine="h5netcdf"))

    if len(datasets) == 1:
        ds = datasets[0]
    else:
        ds = xr.concat(datasets, dim="time")
        ds = ds.sortby("time")

    da = ds[var]
    da = da.sel(time=slice(f"{start_year}-01-01", f"{end_year}-12-31"))
    if da.sizes["time"] == 0:
        raise ValueError(f"No data in {start_year}-{end_year} for {vardir}")
    mean = da.mean(dim="time").load()
    for d in datasets:
        d.close()
    return mean


def main():
    ssps = ["ssp119", "ssp126", "ssp245", "ssp370", "ssp585"]
    results = {"ok": [], "fail": [], "skip": []}

    for ssp in ssps:
        ssp_dir = os.path.join(OUTDIR, ssp)
        os.makedirs(ssp_dir, exist_ok=True)

        model_list = SSP119_MODELS if ssp == "ssp119" else list(MODELS.keys())

        for model in model_list:
            info = MODELS[model]
            run = info["run"]
            ssp_run = SSP_RUN_OVERRIDE.get((model, ssp), run)

            for var in ["tas", "pr"]:
                outfile = os.path.join(ssp_dir, f"{model}_{var}_anom.nc")
                if os.path.exists(outfile):
                    results["ok"].append(f"{model} {ssp} {var}")
                    continue

                hist_dir = os.path.join(
                    BASE, "CMIP", info["cmip"], model,
                    "historical", run, "Amon", var
                )
                ssp_path = os.path.join(
                    BASE, "ScenarioMIP", info["ssp"], model,
                    ssp, ssp_run, "Amon", var
                )

                if not os.path.isdir(hist_dir):
                    results["skip"].append(f"{model} {ssp} {var}: no hist dir")
                    continue
                if not os.path.isdir(ssp_path):
                    results["skip"].append(f"{model} {ssp} {var}: no ssp dir")
                    continue

                try:
                    hist_mean = load_and_timmean(hist_dir, var, 1995, 2014)
                    fut_mean = load_and_timmean(ssp_path, var, 2041, 2060)
                    anom = fut_mean - hist_mean
                    anom_ds = anom.to_dataset(name=var)
                    anom_ds.to_netcdf(outfile, engine="h5netcdf")
                    results["ok"].append(f"{model} {ssp} {var}")
                    print(f"OK {model} {ssp} {var}", flush=True)
                except Exception as e:
                    results["fail"].append(f"{model} {ssp} {var}: {e}")
                    print(f"FAIL {model} {ssp} {var}: {e}", flush=True)
                    traceback.print_exc()

    print(f"\nSUMMARY: ok={len(results['ok'])} fail={len(results['fail'])} skip={len(results['skip'])}")
    print(f"OUTPUT_DIR={OUTDIR}")

    for f in results["fail"]:
        print(f"  FAIL: {f}")
    for s in results["skip"]:
        print(f"  SKIP: {s}")

    with open(os.path.join(OUTDIR, "results.json"), "w") as fh:
        json.dump(results, fh, indent=2)


if __name__ == "__main__":
    main()
