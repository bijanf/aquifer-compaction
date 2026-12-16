"""Stage CWatM groundwstor annual time series per (GCM, scenario): same variable,
yearly-mean reduction on the remote server, five GCMs and three SSPs as in
isimip3b_stage_heads.py, from $ISIMIP_ROOT/OutputData/water_global/CWatM/. CWatM uses
the same histsoc to 2015soc-from-histsoc chain as WaterGAP2-2e, so no splice is
needed. Logs go to model_output/logs/.
Output: $MR_GWASSER_DATA/isimip3b/heads_cwatm/<gcm>/{historical,ssp126,ssp370,ssp585}_groundwstor_yearly.nc
Usage: python scripts/isimip3b_stage_heads_cwatm.py [GCM SSP | --probe]
"""

from __future__ import annotations

import os
import shlex
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import xarray as xr
from tqdm import tqdm

ISIMIP_ROOT = os.environ.get("ISIMIP_ROOT", "ISIMIP3b")
REMOTE_HOST = os.environ.get("REMOTE_HOST", "remote")

CLUSTER_BASE = ISIMIP_ROOT + "/OutputData/water_global/CWatM"
CLUSTER_TMP = "/tmp/isimip3b_cwatm_heads"
REPO = Path(__file__).resolve().parents[1]
CACHE_ROOT = Path(os.environ.get("MR_GWASSER_DATA", "./data")) / "isimip3b" / "heads_cwatm"
LOG_DIR = REPO / "logs"  # gitignored (see .gitignore: logs/) — local progress only

VAR = "groundwstor"
SOC_HIST = "histsoc"
SOC_FUTURE = "2015soc-from-histsoc"

HIST_START = "1901-01-01"
HIST_END = "2014-12-31"
FUT_START = "2015-01-01"
FUT_END = "2100-12-31"

GCMS = ["GFDL-ESM4", "IPSL-CM6A-LR", "MPI-ESM1-2-HR", "MRI-ESM2-0", "UKESM1-0-LL"]
SCENARIOS = ["historical", "ssp126", "ssp370", "ssp585"]


class _Tee:
    """Minimal tee that duplicates stdout writes to a log file."""

    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self._fh = path.open("a", buffering=1)  # line-buffered
        self._stdout = sys.stdout
        self.path = path

    def write(self, s: str) -> int:
        self._stdout.write(s)
        self._fh.write(s)
        return len(s)

    def flush(self) -> None:
        self._stdout.flush()
        self._fh.flush()

    def close(self) -> None:
        self._fh.close()


def _ts() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def ssh_interactive(cmd: str) -> None:
    subprocess.run(["ssh", REMOTE_HOST, f"bash -lc {shlex.quote(cmd)}"], check=True)


def ssh_capture(cmd: str) -> str:
    result = subprocess.run(
        ["ssh", REMOTE_HOST, f"bash -lc {shlex.quote(cmd)}"],
        check=True,
        capture_output=True,
        text=True,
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
            f"cwatm_{gcm_lc}_w5e5_historical_{SOC_HIST}_default_"
            f"{VAR}_global_monthly_1850_2014.nc"
        )
    return (
        f"{CLUSTER_BASE}/{gcm_lc}/future/"
        f"cwatm_{gcm_lc}_w5e5_{scenario}_{SOC_FUTURE}_default_"
        f"{VAR}_global_monthly_2015_2100.nc"
    )


def probe_all() -> dict:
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


def stage_one(gcm: str, scenario: str, idx: int = 0, total: int = 1) -> Path:
    """Pull ``groundwstor`` for one (GCM, scenario) combination, yearly-averaged.

    Runs a *single* ``cdo yearmean`` on the login node with ``nice``,
    ``ionice``, and ``CDO_NUM_THREADS=1`` so we don't tax shared resources
    while compute nodes are in maintenance.
    """
    gcm_lc = gcm.lower()
    out_dir = CACHE_ROOT / gcm
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{scenario}_groundwstor_yearly.nc"
    prefix = f"[{_ts()}] [{idx:2d}/{total:2d}] {gcm:15s} {scenario:12s}"

    if out_path.exists():
        size_mb = out_path.stat().st_size / 1e6
        print(f"{prefix}  CACHED ({size_mb:.1f} MB) — skip")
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

# Single-threaded, deprioritised.  Compute nodes are down; we must not
# fan out on the login node.
export OMP_NUM_THREADS=1
export CDO_NUM_THREADS=1

nice -n 19 ionice -c3 cdo -O -s -yearmean \\
  -seldate,{start},{end} {remote_monthly} {remote_yearly}
ls -la {remote_yearly}
"""
    t0 = time.monotonic()
    print(f"{prefix}  cdo yearmean + rsync ...")
    ssh_interactive(script)
    rsync_from_cluster(remote_yearly, out_path)
    subprocess.run(["ssh", REMOTE_HOST, f"rm -f {remote_yearly}"], check=False)
    elapsed = time.monotonic() - t0

    ds = xr.open_dataset(out_path, decode_times=False)
    arr = ds[VAR].values
    finite = np.isfinite(arr)
    size_mb = out_path.stat().st_size / 1e6
    if finite.any():
        v = arr[finite]
        print(
            f"{prefix}  OK {size_mb:6.1f} MB  elapsed {elapsed:5.1f}s  "
            f"T={arr.shape[0]:4d}  med={np.median(v):8.2f}  "
            f"p95={np.percentile(v, 95):8.2f}  "
            f"units={ds[VAR].attrs.get('units', '?')}"
        )
    else:
        print(f"{prefix}  OK {size_mb:6.1f} MB  elapsed {elapsed:5.1f}s  (all-NaN!?)")
    ds.close()
    return out_path


def status_local() -> list[tuple[str, str, bool, int]]:
    rows: list[tuple[str, str, bool, int]] = []
    for gcm in GCMS:
        for scenario in SCENARIOS:
            path = CACHE_ROOT / gcm / f"{scenario}_groundwstor_yearly.nc"
            cached = path.exists()
            size = path.stat().st_size if cached else 0
            rows.append((gcm, scenario, cached, size))
    return rows


def print_status() -> int:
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


def _open_logfile(tag: str) -> _Tee:
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    path = LOG_DIR / f"{tag}_{stamp}.log"
    tee = _Tee(path)
    sys.stdout = tee  # subsequent print()s also land in the log file
    print(f"[{_ts()}] log: {path.relative_to(REPO)}")
    print(f"[{_ts()}] cache root: {CACHE_ROOT}")
    print(f"[{_ts()}] cluster base: {CLUSTER_BASE}")
    return tee


def main() -> None:
    argv = sys.argv[1:]
    if argv == ["--probe"]:
        tee = _open_logfile("cwatm_probe")
        try:
            print("Probing cluster for CWatM groundwstor availability (no transfer)...")
            status = probe_all()
            missing = [k for k, v in status.items() if not v]
            if missing:
                print(f"\n{len(missing)} combinations MISSING:")
                for gcm, scn in missing:
                    print(f"  - {gcm} {scn}")
                sys.exit(1)
            print(f"\nAll {len(status)} combinations available.")
        finally:
            sys.stdout = tee._stdout
            tee.close()
        return

    if argv == ["--status"]:
        sys.exit(print_status())

    if len(argv) == 2:
        gcm, scenario = argv
        tee = _open_logfile("cwatm_stage")
        try:
            stage_one(gcm, scenario, idx=1, total=1)
        finally:
            sys.stdout = tee._stdout
            tee.close()
        return

    if len(argv) == 0:
        tee = _open_logfile("cwatm_stage")
        t_total = time.monotonic()
        try:
            rows = status_local()
            pending = [r for r in rows if not r[2]]
            if not pending:
                print("All combinations already cached — nothing to stage.")
                return
            print(
                f"Pre-flight: {len(rows) - len(pending)}/{len(rows)} cached, "
                f"{len(pending)} to stage"
            )
            # Sequential single-CPU pull — one cdo at a time.
            combos = [(g, s) for g in GCMS for s in SCENARIOS]
            bar = tqdm(
                combos,
                desc="cwatm stage",
                unit="combo",
                file=sys.stderr,
                disable=not sys.stderr.isatty(),
            )
            for i, (gcm, scenario) in enumerate(bar, start=1):
                stage_one(gcm, scenario, idx=i, total=len(combos))
            total_elapsed = time.monotonic() - t_total
            mins, secs = divmod(int(total_elapsed), 60)
            total_mb = sum(p.stat().st_size for p in CACHE_ROOT.rglob("*.nc")) / 1e6
            print(
                f"\n[{_ts()}] DONE — {len(combos)}/{len(combos)} combinations "
                f"in {mins}m{secs:02d}s, total cache {total_mb:,.0f} MB"
            )
        finally:
            sys.stdout = tee._stdout
            tee.close()
        return

    print(
        "Usage:\n"
        "  isimip3b_stage_heads_cwatm.py                     # stage all 20 combinations\n"
        "  isimip3b_stage_heads_cwatm.py <GCM> <scenario>    # stage one combination\n"
        "  isimip3b_stage_heads_cwatm.py --probe             # cluster availability\n"
        "  isimip3b_stage_heads_cwatm.py --status            # local cache tally",
        file=sys.stderr,
    )
    sys.exit(2)


if __name__ == "__main__":
    main()
