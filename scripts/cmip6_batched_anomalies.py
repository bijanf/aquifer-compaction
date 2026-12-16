"""Per-model batched CMIP6 anomaly driver. For each of the 28 models: rsync the
historical and SSP monthly NetCDFs from the remote server, compute the anomaly
files locally with cdo, then delete the raw monthly files to keep disk use small.
"""
import json
import logging
import os
import shutil
import subprocess
import sys
from pathlib import Path

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
log = logging.getLogger(__name__)

CLUSTER_BASE = os.environ.get("CMIP6_ROOT", "CMIP6")
SSH_HOST = os.environ.get("CMIP6_SSH_HOST", "")
SSH_OPTS = os.environ.get("CMIP6_SSH_OPTS", "ssh")

CACHE = Path(os.environ.get("MR_GWASSER_DATA", "./data")) / "cmip6"
ANOM_DIR = CACHE / "anomalies"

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

SSPS = ["ssp119", "ssp126", "ssp245", "ssp370", "ssp585"]
VARS = ["tas", "pr"]
HIST_SEL = "1995-01-01,2014-12-31"
FUT_SEL = "2041-01-01,2060-12-31"


def rsync_dir(remote_path, local_dir):
    if not SSH_HOST:
        log.error("set CMIP6_SSH_HOST to the server that holds the CMIP6 archive")
        return False
    local_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        "rsync", "-az", "--include=*.nc", "--include=*/", "--exclude=*",
        "-e", SSH_OPTS,
        f"{SSH_HOST}:{remote_path}/",
        str(local_dir) + "/",
    ]
    log.info("rsync %s -> %s", remote_path, local_dir)
    result = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
    if result.returncode != 0:
        log.error("rsync failed: %s", result.stderr.strip())
        return False
    return True


def find_nc_files(local_dir):
    return sorted(local_dir.rglob("*.nc"))


def cdo_timmean(nc_files, date_sel, outfile):
    if len(nc_files) == 1:
        cmd = ["cdo", "-s", "-timmean", f"-seldate,{date_sel}", str(nc_files[0]), str(outfile)]
    else:
        file_list = " ".join(str(f) for f in nc_files)
        cmd = f"cdo -s -timmean -seldate,{date_sel} -cat {file_list} {outfile}"
        result = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=300)
        return result.returncode == 0
    result = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
    if result.returncode != 0:
        log.error("cdo timmean failed: %s", result.stderr.strip())
    return result.returncode == 0


def cdo_sub(a, b, out):
    cmd = ["cdo", "-s", "sub", str(a), str(b), str(out)]
    result = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
    if result.returncode != 0:
        log.error("cdo sub failed: %s", result.stderr.strip())
    return result.returncode == 0


def process_model(model):
    info = MODELS[model]
    model_cache = CACHE / model
    results = {"ok": [], "fail": [], "skip": []}

    ssps_for_model = SSPS if model not in SSP119_MODELS else SSPS
    ssp_list = []
    for ssp in SSPS:
        if ssp == "ssp119" and model not in SSP119_MODELS:
            continue
        ssp_list.append(ssp)

    hist_remote = f"{CLUSTER_BASE}/CMIP/{info['cmip']}/{model}/historical/{info['run']}/Amon"
    hist_local = model_cache / "historical"
    hist_synced = False

    for ssp in ssp_list:
        ssp_run = SSP_RUN_OVERRIDE.get((model, ssp), info["run"])
        ssp_remote = f"{CLUSTER_BASE}/ScenarioMIP/{info['ssp']}/{model}/{ssp}/{ssp_run}/Amon"

        for var in VARS:
            anom_out = ANOM_DIR / ssp / f"{model}_{var}_anom.nc"
            if anom_out.exists():
                results["ok"].append(f"{model} {ssp} {var}")
                log.info("EXISTS %s %s %s", model, ssp, var)
                continue

            if not hist_synced:
                for v in VARS:
                    if not rsync_dir(f"{hist_remote}/{v}", hist_local / v):
                        for s2 in ssp_list:
                            for v2 in VARS:
                                results["fail"].append(f"{model} {s2} {v2}: rsync hist failed")
                        return results
                hist_synced = True

            ssp_local = model_cache / ssp
            if not rsync_dir(f"{ssp_remote}/{var}", ssp_local / var):
                results["fail"].append(f"{model} {ssp} {var}: rsync ssp failed")
                continue

            hist_ncs = find_nc_files(hist_local / var)
            ssp_ncs = find_nc_files(ssp_local / var)

            if not hist_ncs:
                results["skip"].append(f"{model} {ssp} {var}: no hist NC files")
                continue
            if not ssp_ncs:
                results["skip"].append(f"{model} {ssp} {var}: no ssp NC files")
                continue

            anom_out.parent.mkdir(parents=True, exist_ok=True)
            hist_tmp = model_cache / f"hist_{var}.nc"
            fut_tmp = model_cache / f"fut_{ssp}_{var}.nc"

            if not cdo_timmean(hist_ncs, HIST_SEL, hist_tmp):
                results["fail"].append(f"{model} {ssp} {var}: cdo hist timmean failed")
                hist_tmp.unlink(missing_ok=True)
                continue

            if not cdo_timmean(ssp_ncs, FUT_SEL, fut_tmp):
                results["fail"].append(f"{model} {ssp} {var}: cdo ssp timmean failed")
                hist_tmp.unlink(missing_ok=True)
                fut_tmp.unlink(missing_ok=True)
                continue

            if cdo_sub(fut_tmp, hist_tmp, anom_out):
                results["ok"].append(f"{model} {ssp} {var}")
                log.info("OK %s %s %s", model, ssp, var)
            else:
                results["fail"].append(f"{model} {ssp} {var}: cdo sub failed")
                anom_out.unlink(missing_ok=True)

            hist_tmp.unlink(missing_ok=True)
            fut_tmp.unlink(missing_ok=True)

    if model_cache.exists():
        for item in model_cache.iterdir():
            if item.name not in ("anomalies",):
                if item.is_dir():
                    shutil.rmtree(item)
                else:
                    item.unlink()
        log.info("Cleaned raw files for %s", model)

    return results


def main():
    ANOM_DIR.mkdir(parents=True, exist_ok=True)
    manifest = {"models": {}, "summary": {"ok": 0, "fail": 0, "skip": 0}}
    all_ok = []
    all_fail = []
    all_skip = []

    for i, model in enumerate(MODELS, 1):
        log.info("=== [%d/%d] %s ===", i, len(MODELS), model)
        results = process_model(model)
        manifest["models"][model] = results
        all_ok.extend(results["ok"])
        all_fail.extend(results["fail"])
        all_skip.extend(results["skip"])

    manifest["summary"]["ok"] = len(all_ok)
    manifest["summary"]["fail"] = len(all_fail)
    manifest["summary"]["skip"] = len(all_skip)

    anomaly_files = sorted(str(p) for p in ANOM_DIR.rglob("*.nc"))
    manifest["anomaly_files"] = anomaly_files

    manifest_path = ANOM_DIR / "manifest.json"
    with open(manifest_path, "w") as fh:
        json.dump(manifest, fh, indent=2)
    log.info("Manifest written to %s", manifest_path)

    log.info("DONE: ok=%d fail=%d skip=%d", len(all_ok), len(all_fail), len(all_skip))
    if all_fail:
        log.warning("Failures:")
        for f in all_fail:
            log.warning("  %s", f)
    if all_skip:
        log.info("Skips:")
        for s in all_skip:
            log.info("  %s", s)


if __name__ == "__main__":
    main()
