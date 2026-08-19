#!/usr/bin/env python3
"""
grompp_stage.py -- grompp one stage across many system directories.

Each system directory is expected to hold topol.top, index.ndx, the #include'd
.itp files, and the structure named by --start.  Writes <deffnm>.tpr into the
same directory, so pool_runner.py can then execute them all with mdrun.
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--systems", required=True, help="file with one system dir per line")
    p.add_argument("--mdp", required=True)
    p.add_argument("--start", required=True, help="structure filename inside each system dir")
    p.add_argument("--deffnm", required=True)
    p.add_argument("--maxwarn", type=int, default=5)
    p.add_argument("--gmx", default="/home/go34rit/programs/gromacs-2025.3/bin/gmx_mpi")
    a = p.parse_args()

    dirs = [Path(l.strip()) for l in Path(a.systems).read_text().splitlines() if l.strip()]
    mdp = Path(a.mdp).resolve()
    failed = []
    for d in dirs:
        d = d.resolve()
        tpr = d / f"{a.deffnm}.tpr"
        if tpr.exists():
            print(f"[grompp] skip existing {tpr}", flush=True)
            continue
        start = d / a.start
        if not start.exists():
            print(f"[grompp] !! missing start structure {start}", flush=True)
            failed.append(str(d))
            continue
        shutil.copyfile(mdp, d / f"{a.deffnm}.mdp")
        cmd = [a.gmx, "grompp", "-f", f"{a.deffnm}.mdp", "-c", a.start,
               "-p", "topol.top", "-n", "index.ndx", "-o", f"{a.deffnm}.tpr",
               "-maxwarn", str(a.maxwarn)]
        with open(d / f"grompp_{a.deffnm}.log", "wb") as fh:
            rc = subprocess.run([str(c) for c in cmd], cwd=d,
                                stdout=fh, stderr=subprocess.STDOUT).returncode
        if rc != 0:
            print(f"[grompp] !! FAILED {d} (rc={rc})", flush=True)
            failed.append(str(d))
        else:
            print(f"[grompp] ok {d.name}", flush=True)

    if failed:
        print(f"[grompp] {len(failed)} failures:\n  " + "\n  ".join(failed), flush=True)
        sys.exit(1)
    print("[grompp] all ok", flush=True)


if __name__ == "__main__":
    main()
