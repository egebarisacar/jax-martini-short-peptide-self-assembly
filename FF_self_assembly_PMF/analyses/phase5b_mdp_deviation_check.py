#!/usr/bin/env python3
"""phase5b_mdp_deviation_check.py -- Phase 5b check 2 (plan_FF_PMF.md SS8.3b
/ Phase 5b): does the fork's .mdp deviation (dt 20fs + C-rescale + lincs 8/2)
change the measured stock-M3 depth versus the source papers' own settings
(dt 25fs + Berendsen + lincs 4/1)?

Re-uses the frozen forward starting-structure bank
(targets/ff_dimer_303K/windows/_frames/*.gro) so only the PRODUCTION physics
changes, not the starting structures -- isolating the mdp effect. Reuses
PMF_prework/binding_free_energy/two_molecule_umbrella/run_dimer_pmf.py's own pull_block/
mdrun_cmd/run helpers by import (no edits to that protected script); only
its module-level BASE_MDP constant is rebound at runtime to the papers'
md_standard.mdp, exactly the mechanism run_dimer_pmf.py already uses to build
an mdp from a base template plus an appended pull block.

One correction is needed on top of the reused write_mdp(): md_standard.mdp
already sets gen_vel=yes with a FIXED gen_seed (474529), so write_mdp's
gen_vel=no -> yes replacement (written for martini_base.mdp, which has
gen_vel=no) is a silent no-op here and every window would otherwise draw
identical initial velocities. gen_seed is force-set to -1 per window after
write_mdp runs, restoring independent per-window velocity draws.

nsteps is chosen to match 20 ns of PHYSICAL time, not step count, since the
timestep itself differs (800_000 steps * 0.025 ps = 20 ns, vs the fork's
1_000_000 steps * 0.020 ps = 20 ns).
"""
from __future__ import annotations

import argparse
import shutil
import sys
import time
from pathlib import Path

WEEK = Path("/ds/students/go34rit_ege_baris_acar/Thesis/jax-martini/PMF_prework")
DIMER_TASK = WEEK / "binding_free_energy/two_molecule_umbrella"
sys.path.insert(0, str(DIMER_TASK))
import run_dimer_pmf as rdp  # noqa: E402  (path insert must precede this)

PAPERS_MDP = WEEK / "shared_inputs" / "martini21E" / "md_standard.mdp"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--forward-target-dir", required=True,
                    help="targets/ff_dimer_303K (source of build/ and windows/_frames)")
    p.add_argument("--k-umb", type=float, default=1000.0)
    p.add_argument("--dt", type=float, default=0.025)
    p.add_argument("--prod-ns", type=float, default=20.0)
    p.add_argument("--ntomp-window", type=int, default=1)
    p.add_argument("--concurrency", type=int, default=31)
    p.add_argument("--gmx", default="/home/go34rit/programs/gromacs-2025.3/bin/gmx_mpi")
    a = p.parse_args()

    fwd = Path(a.forward_target_dir).resolve()
    ffdir = Path(a.out_dir).resolve()

    class RunArgs:
        gmx = a.gmx
        ntomp_window = a.ntomp_window
        concurrency = a.concurrency

    ffdir.mkdir(parents=True, exist_ok=True)
    build = ffdir / "build"
    build.mkdir(exist_ok=True)
    for f in ("topol.top", "index.ndx", "FF_cg.itp"):
        shutil.copyfile(fwd / f, build / f)
    for f in fwd.glob("martini_*.itp"):
        shutil.copyfile(f, build / f.name)

    rdp.BASE_MDP = PAPERS_MDP
    prod_steps = int(round(a.prod_ns * 1000.0 / a.dt))
    pull_nstout = int(round(1000 * 0.020 / a.dt))  # match ~20 ps cadence in physical time

    wdir = ffdir / "windows"
    wdir.mkdir(exist_ok=True)
    names = []
    frames_src = fwd / "windows" / "_frames"
    import re
    for gro in sorted(frames_src.glob("w*.gro")):
        name = gro.stem
        centre = float(name[1:].replace("p", "."))
        w = wdir / name
        w.mkdir(exist_ok=True)
        for f in ("topol.top", "index.ndx", "FF_cg.itp"):
            shutil.copyfile(build / f, w / f)
        for f in build.glob("martini_*.itp"):
            shutil.copyfile(f, w / f.name)
        mdp_path = w / "umb.mdp"
        rdp.write_mdp(mdp_path, nsteps=prod_steps, ff="m3", init_nm=centre,
                       rate=0.0, k=a.k_umb, nstout=pull_nstout, gen_vel=True)
        text = mdp_path.read_text()
        text = re.sub(r"gen_seed\s*=\s*\d+", "gen_seed                 = -1", text)
        # md_standard.mdp already has its own "nsteps = 50000000" line; write_mdp
        # appends a second one (it was written against martini_base.mdp, which
        # has none). GROMACS 2025.3 grompp treats a doubly-defined nsteps as a
        # FATAL error, not last-value-wins, so drop every nsteps line except the
        # appended one (last occurrence = the intended override).
        lines = text.splitlines(keepends=True)
        nsteps_idx = [i for i, ln in enumerate(lines) if re.match(r"\s*nsteps\s*=", ln)]
        for i in nsteps_idx[:-1]:
            lines[i] = ""
        text = "".join(lines)
        mdp_path.write_text(text)
        rdp.run([a.gmx, "grompp", "-f", "umb.mdp", "-c", str(gro),
                 "-p", "topol.top", "-n", "index.ndx", "-o", "umb.tpr", "-maxwarn", "5"],
                cwd=w, log=w / "grompp.log")
        names.append(name)

    print(f"[mdp-check] {len(names)} windows grompp'd at dt={a.dt}, {prod_steps} steps "
          f"({a.prod_ns} ns), pull-nstout={pull_nstout}", flush=True)
    t0 = time.time()
    rdp.stage_run(RunArgs(), wdir, names)
    print(f"[mdp-check] all windows done in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
