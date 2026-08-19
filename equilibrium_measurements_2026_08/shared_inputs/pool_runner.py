#!/usr/bin/env python3
"""
pool_runner.py -- run a list of independent GROMACS mdrun jobs N-at-a-time.

Each job is a directory containing <deffnm>.tpr.  Jobs are launched in the order
given, at most --concurrency at once, each pinned to --ntomp OpenMP threads (and
optionally round-robined across a set of GPUs).  A job whose <deffnm>.gro already
exists is treated as finished and skipped, so the runner is restartable.

Written for this GROMACS 2025.3 build, which is real-MPI and compiled WITHOUT
thread-MPI: "-ntmpi" is a fatal error with gmx_mpi and must be omitted.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path


def mdrun_cmd(gmx, deffnm, ntomp, gpu_id=None, extra=None):
    cmd = [str(gmx), "mdrun", "-deffnm", str(deffnm), "-ntomp", str(ntomp), "-pin", "off"]
    if not Path(gmx).name.endswith("gmx_mpi"):
        cmd[2:2] = ["-ntmpi", "1"]
    if gpu_id is None:
        cmd += ["-nb", "cpu"]
    else:
        cmd += ["-nb", "gpu", "-gpu_id", str(gpu_id)]
    if extra:
        cmd += list(extra)
    return cmd


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--jobs", required=True,
                   help="file with one job directory per line, or a JSON list")
    p.add_argument("--deffnm", default="umb")
    p.add_argument("--concurrency", type=int, default=12)
    p.add_argument("--ntomp", type=int, default=3)
    p.add_argument("--gpus", default="", help="comma-separated GPU ids; empty = CPU only")
    p.add_argument("--gmx", default="/home/go34rit/programs/gromacs-2025.3/bin/gmx_mpi")
    p.add_argument("--extra", default="", help="extra mdrun args, space separated")
    p.add_argument("--status", default="", help="optional path for a JSON status file")
    a = p.parse_args()

    text = Path(a.jobs).read_text().strip()
    jobs = json.loads(text) if text.startswith("[") else [l for l in text.splitlines() if l.strip()]
    jobs = [Path(j.strip()) for j in jobs]

    gpus = [g.strip() for g in a.gpus.split(",") if g.strip()] or [None]
    extra = a.extra.split() if a.extra else None

    todo, done_already = [], []
    for j in jobs:
        (done_already if (j / f"{a.deffnm}.gro").exists() else todo).append(j)
    print(f"[pool] {len(jobs)} jobs: {len(done_already)} already finished, {len(todo)} to run",
          flush=True)
    print(f"[pool] concurrency={a.concurrency} ntomp={a.ntomp} gpus={gpus}", flush=True)

    t0 = time.time()
    running, failed, finished = [], [], list(done_already)
    slot = 0
    pending = list(todo)
    while pending or running:
        while pending and len(running) < a.concurrency:
            j = pending.pop(0)
            gpu = gpus[slot % len(gpus)]
            slot += 1
            cmd = mdrun_cmd(a.gmx, a.deffnm, a.ntomp, gpu, extra)
            log = open(j / "mdrun.log", "ab")
            proc = subprocess.Popen(cmd, cwd=j, stdout=log, stderr=subprocess.STDOUT)
            running.append((j, proc, log, time.time()))
            print(f"[pool] +{j}  (gpu={gpu})", flush=True)
        time.sleep(10)
        still = []
        for j, proc, log, ts in running:
            rc = proc.poll()
            if rc is None:
                still.append((j, proc, log, ts))
                continue
            log.close()
            dt = time.time() - ts
            if rc != 0:
                failed.append(str(j))
                print(f"[pool] !! FAILED rc={rc} after {dt/60:.1f} min: {j}", flush=True)
            else:
                finished.append(j)
                print(f"[pool] -{j}  ok in {dt/60:.1f} min "
                      f"({len(finished)}/{len(jobs)} done, {len(pending)} queued)", flush=True)
        running = still
        if a.status:
            Path(a.status).write_text(json.dumps({
                "total": len(jobs), "finished": len(finished), "failed": failed,
                "running": [str(j) for j, *_ in running], "queued": len(pending),
                "elapsed_min": (time.time() - t0) / 60.0,
            }, indent=2) + "\n")

    print(f"[pool] ALL DONE in {(time.time()-t0)/60:.1f} min; {len(failed)} failed", flush=True)
    if failed:
        print("[pool] failed jobs:\n  " + "\n  ".join(failed), flush=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
