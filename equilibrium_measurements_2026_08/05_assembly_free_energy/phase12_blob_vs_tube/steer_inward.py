#!/usr/bin/env python3
"""
steer_inward.py -- Phase 12 follow-up: bracket the two currently-unresolved
detachment-PMF wells (M2.1-E's blob, M3's tube) from BELOW r_start, since
run_detach_pmf.py's own steer stage only ever pulls OUTWARD from r_start and
therefore cannot reach the compressed side of the well.

Does not modify run_detach_pmf.py -- imports its own already-validated
pull_block/write_mdp/stage_copy/mdrun_cmd/centres helpers so the mdp/pull
setup is byte-identical in every respect except the direction and target of
the steer. Two systems only need this:

  * M3 tube (windows_martini3_restrained): r_start=2.7942 nm, current floor
    2.70 nm (barely below r_start's own thermal fluctuation) -- steer down
    to r-target, slowly, same pull-rate/k as the outward steer.
  * M2.1-E blob does NOT need this script -- its own existing outward steer
    already reached r=2.015 nm (below r_start=2.1305 nm) as thermal
    fluctuation during the eq-then-ramp transition, so new inward windows
    can be extracted directly from the EXISTING steer.xtc via
    run_detach_pmf.py's own "windows" stage with --r-min lowered. Handled
    separately, not by this script.

Usage:
  python steer_inward.py --ffdir windows_martini3_restrained --r-target 2.30
"""
from __future__ import annotations

import argparse
from pathlib import Path

from run_detach_pmf import mdrun_cmd, pull_block, run, stage_copy, write_mdp  # noqa: F401


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ffdir", required=True)
    p.add_argument("--r-target", type=float, required=True, help="compress down to this r (nm), must be < r_start")
    p.add_argument("--k", type=float, default=600.0)
    p.add_argument("--pull-rate", type=float, default=0.0005, help="nm/ps, same magnitude as the outward steer")
    p.add_argument("--pull-nstout", type=int, default=100)
    p.add_argument("--ntomp", type=int, default=6)
    p.add_argument("--gpu", default=None)
    p.add_argument("--gmx", default="/home/go34rit/programs/gromacs-2025.3/bin/gmx_mpi")
    a = p.parse_args()

    ff = Path(a.ffdir).resolve()
    wp, wa = Path(ff / "pull_weights.txt").read_text().splitlines()[:2]
    meta = dict(l.split() for l in (ff / "meta.txt").read_text().splitlines())
    r_start = float(meta["r_start"])
    pbcatom = int(meta["pbcatom"]) if "pbcatom" in meta else None
    posres = "posres_k" in meta

    if a.r_target >= r_start:
        raise SystemExit(f"--r-target {a.r_target} must be below r_start {r_start}")

    st = ff / "steer_inward"
    stage_copy(ff, st)
    span = r_start - a.r_target
    nsteps = int(round(span / a.pull_rate / 0.020))
    print(f"[inward] steer {r_start:.4f} -> {a.r_target} nm (compressing) = {nsteps} steps", flush=True)
    # Negative rate: pull-coord1-init starts at r_start, moves DOWN toward r_target.
    write_mdp(st / "steer_inward.mdp", nsteps, wp, wa, r_start, -a.pull_rate, a.k, a.pull_nstout,
              xtc=100, pbcatom=pbcatom, posres=posres)
    run([a.gmx, "grompp", "-f", "steer_inward.mdp", "-c", ff / "eq" / "eq.gro", "-p", "topol.top",
         "-n", "index.ndx", "-r", ff / "em.gro", "-o", "steer_inward.tpr", "-maxwarn", "5"],
        cwd=st, log=st / "grompp.log")
    run(mdrun_cmd(a.gmx, "steer_inward", a.ntomp, a.gpu), cwd=st, log=st / "mdrun.log")
    print(f"[inward] done -- steer_inward_pullx.xvg ready for windows extraction", flush=True)


if __name__ == "__main__":
    main()
