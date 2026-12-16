"""Stage WaterGAP2-2e groundwstor annual time series per (GCM, scenario): historical
1901-2014 (histsoc) and future 2015-2100 (2015soc) for ssp126, ssp370 and ssp585.
cdo yearmean on the remote server reduces monthly to annual data before copying.
groundwstor is in kg m-2 (mm of water column).
Output: $MR_GWASSER_DATA/isimip3b/heads/<gcm>/{historical,ssp126,ssp370,ssp585}_groundwstor_yearly.nc
Usage: python scripts/isimip3b_stage_heads.py [<GCM> <SSP> | --probe | --status]
"""
from __future__ import annotations

import os

import shlex
import subprocess
import sys
from pathlib import Path

import numpy as np
import xarray as xr

ISIMIP_ROOT = os.environ.get("ISIMIP_ROOT", "ISIMIP3b")
REMOTE_HOST = os.environ.get("REMOTE_HOST", "remote")

CLUSTER_BASE = (
    ISIMIP_ROOT + "/OutputData/water_global/WaterGAP2-2e"
)
CLUSTER_TMP = "/tmp/isimip3b_heads"
CACHE_ROOT = (
    Path(os.environ.get("MR_GWASSER_DATA", "./data")) / "isimip3b" / "heads"
)

VAR = "groundwstor"
SOC_HIST = "histsoc"                     # real 20C pumping for realistic h_pc
SOC_FUTURE = "2015soc-from-histsoc"      # CONTINUOUS from histsoc at 2014->2015;
                                         # holds socio-economic forcing at 2015 levels
                                         # for the future branch.  Avoids the
                                         # histsoc->2015soc-restart discontinuity
                                         # (20-ish kg/m2 jump in aquitard cells)
                                         # that showed up in the first projection run.

# Historical window we actually want to retain.  WaterGAP runs begin 1850
# but the reanalysis-forced portion starts in 1901; anything earlier is
# model spin-up.  Truncate at the cluster stage to reduce file size.
HIST_START = "1901-01-01"
HIST_END = "2014-12-31"
FUT_START = "2015-01-01"
FUT_END = "2100-12-31"


def ssh_interactive(cmd: str) -> None:
    subprocess.run(["ssh", REMOTE_HOST, f"bash -lc {shlex.quote(cmd)}"], check=True)


def ssh_capture(cmd: str) -> str:
    result = subprocess.run(
        ["ssh", REMOTE_HOST, f"bash -lc {shlex.quote(cmd)}"],
        check=True, capture_output=True, text=True,
    )
    return result.stdout


def rsync_from_cluster(remote: str, local: Path) -> None:
    local.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        ["rsync", "-azL", "--partial", f"{REMOTE_HOST}:{remote}", str(local)],
        check=True,
    )


def _remote_path(gcm_lc: str, scenario: str) -> str:
    if scenario == "historical":
        return (
            f"{CLUSTER_BASE}/{gcm_lc}/historical/"
            f"watergap2-2e_{gcm_lc}_w5e5_historical_{SOC_HIST}_default_"
            f"{VAR}_global_monthly_1850_2014.nc"
        )
    return (
        f"{CLUSTER_BASE}/{gcm_lc}/future/"
        f"watergap2-2e_{gcm_lc}_w5e5_{scenario}_{SOC_FUTURE}_default_"
        f"{VAR}_global_monthly_2015_2100.nc"
    )


def probe_all() -> dict:
    """List availability of every (GCM, scenario) groundwstor file on the remote server."""
    status: dict[tuple[str, str], bool] = {}
    for gcm in GCMS:
        gcm_lc = gcm.lower()
        for scenario in SCENARIOS:
            remote = _remote_path(gcm_lc, scenario)
            out = ssh_capture(f"ls -la {shlex.quote(remote)} 2>&1 || true")
            exists = "No such file" not in out and remote in out
            status[(gcm, scenario)] = exists
            flag = "OK" if exists else "MISSING"
            print(f"  [{flag:7s}] {gcm:15s} {scenario:12s}  {remote}")
    return status


def stage_one(gcm: str, scenario: str) -> Path:
    """Pull ``groundwstor`` for one (GCM, scenario) combination, yearly-averaged."""
    gcm_lc = gcm.lower()
    out_dir = CACHE_ROOT / gcm
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{scenario}_groundwstor_yearly.nc"
    if out_path.exists():
        print(f"  [cache] {out_path} exists, skipping")
        return out_path

    remote_monthly = _remote_path(gcm_lc, scenario)
    remote_yearly = f"{CLUSTER_TMP}/{gcm}_{scenario}_groundwstor_yearly.nc"

    if scenario == "historical":
        start, end = HIST_START, HIST_END
    else:
        start, end = FUT_START, FUT_END

    script = f"""
set -euo pipefail
module load cdo >/dev/null 2>&1
mkdir -p {CLUSTER_TMP}

if [[ ! -f {remote_monthly} ]]; then
  echo "MISSING: {remote_monthly}" >&2
  exit 1
fi

# Windowed yearmean: ~1.8 GB monthly -> ~80 MB yearly at 0.5 deg.
nice -n 19 ionice -c3 cdo -O -s -yearmean \\
  -seldate,{start},{end} {remote_monthly} {remote_yearly}
ls -la {remote_yearly}
"""
    print(f"  [remote] cdo yearmean  {gcm}  {scenario}  ...")
    ssh_interactive(script)
    rsync_from_cluster(remote_yearly, out_path)
    subprocess.run(["ssh", REMOTE_HOST, f"rm -f {remote_yearly}"], check=False)

    # Quick sanity print
    ds = xr.open_dataset(out_path, decode_times=False)
    arr = ds[VAR].values
    finite = np.isfinite(arr)
    if finite.any():
        v = arr[finite]
        print(
            f"    [{gcm} {scenario}] groundwstor  "
            f"T={arr.shape[0]}  shape={arr.shape[1:]}  "
            f"median={np.median(v):.2f}  p05={np.percentile(v, 5):.2f}  "
            f"p95={np.percentile(v, 95):.2f}  units={ds[VAR].attrs.get('units', '?')}"
        )
    ds.close()
    return out_path


GCMS = ["GFDL-ESM4", "IPSL-CM6A-LR", "MPI-ESM1-2-HR", "MRI-ESM2-0", "UKESM1-0-LL"]
SCENARIOS = ["historical", "ssp126", "ssp370", "ssp585"]


def status_local() -> list[tuple[str, str, bool, int]]:
    """Return (gcm, scenario, cached, size_bytes) for every combination."""
    rows: list[tuple[str, str, bool, int]] = []
    for gcm in GCMS:
        for scenario in SCENARIOS:
            path = CACHE_ROOT / gcm / f"{scenario}_groundwstor_yearly.nc"
            cached = path.exists()
            size = path.stat().st_size if cached else 0
            rows.append((gcm, scenario, cached, size))
    return rows


def print_status() -> int:
    """Print local cache tally. Returns exit code (0 all cached, 1 missing)."""
    rows = status_local()
    cached = [r for r in rows if r[2]]
    pending = [r for r in rows if not r[2]]
    total_mb = sum(r[3] for r in rows) / 1e6
    print(f"Cache root: {CACHE_ROOT}")
    print(f"  {len(cached):2d}/{len(rows)} combinations cached  ({total_mb:,.0f} MB)")
    if pending:
        print(f"  {len(pending)} pending (would be staged on next run):")
        for gcm, scenario, _, _ in pending:
            print(f"    - {gcm:15s} {scenario}")
        return 1
    print("  All cached; re-running stage is a no-op.")
    return 0


def main() -> None:
    argv = sys.argv[1:]
    if argv == ["--probe"]:
        print("Probing cluster for groundwstor availability (no transfer)...")
        status = probe_all()
        missing = [k for k, v in status.items() if not v]
        if missing:
            print(f"\n{len(missing)} combinations MISSING:")
            for gcm, scn in missing:
                print(f"  - {gcm} {scn}")
            sys.exit(1)
        print(f"\nAll {len(status)} combinations available.")
        return

    if argv == ["--status"]:
        sys.exit(print_status())

    if len(argv) == 2:
        gcm, scenario = argv
        stage_one(gcm, scenario)
        return

    if len(argv) == 0:
        # Pre-flight tally before any SSH/cdo/rsync runs.
        rows = status_local()
        pending = [r for r in rows if not r[2]]
        if not pending:
            print("All combinations already cached — nothing to stage.")
            return
        print(f"Pre-flight: {len(rows) - len(pending)}/{len(rows)} cached, "
              f"{len(pending)} to stage:")
        for gcm, scenario, _, _ in pending:
            print(f"    - {gcm:15s} {scenario}")
        for gcm in GCMS:
            for scenario in SCENARIOS:
                stage_one(gcm, scenario)
        return

    print(
        "Usage:\n"
        "  isimip3b_stage_heads.py                     # stage all 5 GCMs x 4 scenarios\n"
        "  isimip3b_stage_heads.py <GCM> <scenario>    # stage one combination\n"
        "  isimip3b_stage_heads.py --probe             # cluster availability (no transfer)\n"
        "  isimip3b_stage_heads.py --status            # local cache tally (no network)",
        file=sys.stderr,
    )
    sys.exit(2)


if __name__ == "__main__":
    main()
