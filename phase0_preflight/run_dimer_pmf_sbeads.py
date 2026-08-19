#!/usr/bin/env python3
"""VARIANT of equilibrium_measurements_2026_08/03_dimer_free_energy/run_dimer_pmf.py with one
addition: the force-field key "m3s" for Martini 3 sets whose two ring beads are
S rather than T.  `ff` enters this script ONLY through MASSES[ff] -> the
pull-group weights (verified by grepping every use of `ff`), so this is the
whole diff.  The original is left untouched; it is campaign provenance.


run_dimer_pmf.py -- Task A: equilibrate, steer, and launch the umbrella windows
for the FF dimerization PMF.

Stages
  eq      NPT with the two molecules held at the initial separation while water relaxes
  steer   slow constant-velocity pull from r_min to r_max, saving frames
  windows extract one starting frame per umbrella centre, grompp each
  run     execute the windows N-at-a-time on the CPU

Reaction coordinate: the distance between the GEOMETRIC centres of the two
molecules.  GROMACS multiplies pull-group weights by the atom masses, so passing
w_i = 1/m_i yields a uniform effective weight per bead.  This matters because
the two force fields do NOT share a mass distribution -- Martini 3 assigns
72/54/36/36 per residue (Q5/SC4/TC5/TC5) whereas Martini 2.1 assigns 72/45/45/45
(Qd|Qa/SC4/SC4/SC4) -- so a mass-weighted COM would place the reference point at
a different spot inside the molecule in each model and the two PMFs would not be
measured along the same coordinate.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import time
from pathlib import Path

WEEK = Path("/ds/students/go34rit_ege_baris_acar/Thesis/jax-martini/equilibrium_measurements_2026_08")
BASE_MDP = WEEK / "shared_inputs" / "mdp" / "martini_base.mdp"

# Per-bead masses, in FF_cg.itp atom order (BB SC1 SC2 SC3) x 2.
MASSES = {
    "m3":   [72.0, 54.0, 36.0, 36.0, 72.0, 54.0, 36.0, 36.0],
    # "m3s" = a Martini 3 S-ONLY ring set (e.g. the paper's chosen SC4/SC4-Q4,
    # or SC3/SC3-Q3).  Same topology and bonded terms as "m3"; the two ring
    # T beads (36 amu) become S beads (54 amu), so the 1/m_i pull weights that
    # define the GEOMETRIC-centre coordinate differ and must be recomputed --
    # otherwise the reaction coordinate is not the same one the other force
    # fields were measured along.  Added 2026-08-13 for the SC4/SC4-Q4 run.
    "m3s":  [72.0, 54.0, 54.0, 54.0, 72.0, 54.0, 54.0, 54.0],
    "m21E": [72.0, 45.0, 45.0, 45.0, 72.0, 45.0, 45.0, 45.0],
    # m21C shares m21E's bead types and masses; only the BB-BB bond differs.
    "m21C": [72.0, 45.0, 45.0, 45.0, 72.0, 45.0, 45.0, 45.0],
}


def run(cmd, cwd, log=None, check=True, stdin=None):
    print("+ " + " ".join(str(c) for c in cmd), flush=True)
    kw = {}
    if stdin is not None:
        kw = dict(input=stdin, text=True)
    if log is None:
        return subprocess.run([str(c) for c in cmd], cwd=cwd, check=check, **kw)
    with open(log, "ab") as fh:
        if stdin is not None:
            # text=True and a binary stdout handle cannot be mixed
            proc = subprocess.run([str(c) for c in cmd], cwd=cwd, check=check,
                                  input=stdin.encode(), stdout=fh,
                                  stderr=subprocess.STDOUT)
            return proc
        return subprocess.run([str(c) for c in cmd], cwd=cwd, check=check,
                              stdout=fh, stderr=subprocess.STDOUT)


def mdrun_cmd(gmx, deffnm, ntomp, gpu_id=None, extra=None):
    cmd = [gmx, "mdrun", "-deffnm", deffnm, "-ntomp", str(ntomp), "-pin", "off"]
    if not Path(gmx).name.endswith("gmx_mpi"):
        cmd[2:2] = ["-ntmpi", "1"]
    if gpu_id is None:
        cmd += ["-nb", "cpu"]
    else:
        cmd += ["-nb", "gpu", "-gpu_id", str(gpu_id)]
    if extra:
        cmd += list(extra)
    return cmd


def pull_weights(ff: str) -> str:
    """w_i = 1/m_i, normalised so the smallest weight is 1 (scale is irrelevant)."""
    m = MASSES[ff]
    w = [1.0 / v for v in m]
    lo = min(w)
    return " ".join(f"{v / lo:.6f}" for v in w)


def pull_block(ff, init_nm, rate_nm_per_ps, k, nstout):
    return "\n".join([
        "",
        "; ---- COM pulling (geometric-centre distance, see module docstring) ----",
        "pull                       = yes",
        "pull-ngroups               = 2",
        "pull-ncoords               = 1",
        "pull-group1-name           = molA",
        f"pull-group1-weights        = {pull_weights(ff)}",
        "pull-group2-name           = molB",
        f"pull-group2-weights        = {pull_weights(ff)}",
        "pull-coord1-type           = umbrella",
        "pull-coord1-geometry       = distance",
        "pull-coord1-groups         = 1 2",
        "pull-coord1-dim            = Y Y Y",
        "pull-coord1-start          = no",
        f"pull-coord1-init           = {init_nm:.4f}",
        f"pull-coord1-rate           = {rate_nm_per_ps:.6f}",
        f"pull-coord1-k              = {k:.1f}",
        "pull-pbc-ref-prev-step-com = yes",
        f"pull-nstxout               = {nstout}",
        f"pull-nstfout               = {nstout}",
        "",
    ])


def write_mdp(path: Path, nsteps: int, ff: str, init_nm: float,
              rate: float, k: float, nstout: int, gen_vel: bool = False,
              nstxout_compressed: int | None = None):
    text = BASE_MDP.read_text()
    text += f"\nnsteps                   = {nsteps}\n"
    if gen_vel:
        text = text.replace("gen_vel                  = no",
                            "gen_vel                  = yes\ngen_temp                 = 303\ngen_seed                 = -1")
    if nstxout_compressed is not None:
        text = text.replace("nstxout-compressed       = 25000",
                            f"nstxout-compressed       = {nstxout_compressed}")
    text += pull_block(ff, init_nm, rate, k, nstout)
    path.write_text(text)


def stage_eq(args, ffdir: Path, ff: str):
    build = ffdir / "build"
    eq = ffdir / "eq"
    eq.mkdir(exist_ok=True)
    for f in ("topol.top", "index.ndx", "FF_cg.itp"):
        shutil.copyfile(build / f, eq / f)
    for f in build.glob("martini_*.itp"):
        shutil.copyfile(f, eq / f.name)
    write_mdp(eq / "eq.mdp", nsteps=args.eq_steps, ff=ff, init_nm=args.r_min,
              rate=0.0, k=args.k, nstout=5000, gen_vel=True)
    run([args.gmx, "grompp", "-f", "eq.mdp", "-c", build / "em.gro", "-p", "topol.top",
         "-n", "index.ndx", "-o", "eq.tpr", "-maxwarn", "5"], cwd=eq, log=eq / "grompp.log")
    run(mdrun_cmd(args.gmx, "eq", args.ntomp_setup), cwd=eq, log=eq / "mdrun.log")
    return eq / "eq.gro"


def stage_steer(args, ffdir: Path, ff: str, start_gro: Path):
    st = ffdir / "steer"
    st.mkdir(exist_ok=True)
    for f in ("topol.top", "index.ndx", "FF_cg.itp"):
        shutil.copyfile(ffdir / "build" / f, st / f)
    for f in (ffdir / "build").glob("martini_*.itp"):
        shutil.copyfile(f, st / f.name)
    span = args.r_max - args.r_min
    ps = span / args.pull_rate
    nsteps = int(round(ps / 0.020))
    print(f"[steer] {ff}: {args.r_min} -> {args.r_max} nm at {args.pull_rate} nm/ps "
          f"= {ps:.0f} ps = {nsteps} steps", flush=True)
    # Save a frame every 2 ps so every umbrella centre has a nearby snapshot.
    write_mdp(st / "steer.mdp", nsteps=nsteps, ff=ff, init_nm=args.r_min,
              rate=args.pull_rate, k=args.k, nstout=100, nstxout_compressed=100)
    run([args.gmx, "grompp", "-f", "steer.mdp", "-c", start_gro, "-p", "topol.top",
         "-n", "index.ndx", "-o", "steer.tpr", "-maxwarn", "5"], cwd=st, log=st / "grompp.log")
    run(mdrun_cmd(args.gmx, "steer", args.ntomp_setup), cwd=st, log=st / "mdrun.log")
    return st


def centres(args):
    out, r = [], args.r_min
    while r <= args.r_max + 1e-9:
        out.append(round(r, 4))
        r += args.spacing
    return out


def stage_windows(args, ffdir: Path, ff: str, steer_dir: Path):
    """Pick, for each umbrella centre, the steered frame whose pull distance is closest."""
    import numpy as np

    pullx = steer_dir / "steer_pullx.xvg"
    rows = []
    for line in pullx.read_text().splitlines():
        if line.startswith(("#", "@")):
            continue
        parts = line.split()
        if len(parts) >= 2:
            rows.append((float(parts[0]), float(parts[1])))
    times = np.array([r[0] for r in rows])
    dists = np.array([r[1] for r in rows])
    print(f"[windows] {ff}: steered pullx covers {dists.min():.3f}-{dists.max():.3f} nm "
          f"over {len(rows)} records", flush=True)

    wdir = ffdir / "windows"
    wdir.mkdir(exist_ok=True)
    chosen = []
    for c in centres(args):
        idx = int(np.argmin(np.abs(dists - c)))
        chosen.append((c, times[idx], dists[idx]))

    # Dump the selected frames in one trjconv pass, then split.
    conf_dir = wdir / "_frames"
    conf_dir.mkdir(exist_ok=True)
    for c, t, d in chosen:
        name = f"w{c:.2f}".replace(".", "p")
        gro = conf_dir / f"{name}.gro"
        if not gro.exists():
            # No -n: use trjconv's default groups and select "System" (0) so the
            # dumped frame carries every bead and still matches topol.top.
            run([args.gmx, "trjconv", "-s", steer_dir / "steer.tpr",
                 "-f", steer_dir / "steer.xtc", "-o", gro,
                 "-dump", f"{t:.3f}"],
                cwd=conf_dir, log=conf_dir / "trjconv.log", stdin="0\n")
        print(f"[windows] {ff}: centre {c:.2f} nm <- t={t:.0f} ps (actual {d:.3f} nm)", flush=True)

    # grompp every window
    for c, t, d in chosen:
        name = f"w{c:.2f}".replace(".", "p")
        w = wdir / name
        w.mkdir(exist_ok=True)
        for f in ("topol.top", "index.ndx", "FF_cg.itp"):
            shutil.copyfile(ffdir / "build" / f, w / f)
        for f in (ffdir / "build").glob("martini_*.itp"):
            shutil.copyfile(f, w / f.name)
        write_mdp(w / "umb.mdp", nsteps=args.prod_steps, ff=ff, init_nm=c,
                  rate=0.0, k=args.k, nstout=args.pull_nstout, gen_vel=True)
        run([args.gmx, "grompp", "-f", "umb.mdp", "-c", conf_dir / f"{name}.gro",
             "-p", "topol.top", "-n", "index.ndx", "-o", "umb.tpr", "-maxwarn", "5"],
            cwd=w, log=w / "grompp.log")
    return wdir, [f"w{c:.2f}".replace('.', 'p') for c, _, _ in chosen]


def stage_run(args, wdir: Path, names: list[str]):
    """Run windows N-at-a-time on the CPU."""
    pending = [n for n in names if not (wdir / n / "umb.gro").exists()]
    print(f"[run] {len(pending)}/{len(names)} windows to run, {args.concurrency} at a time", flush=True)
    running = []
    while pending or running:
        while pending and len(running) < args.concurrency:
            n = pending.pop(0)
            w = wdir / n
            log = open(w / "mdrun.log", "ab")
            cmd = mdrun_cmd(args.gmx, "umb", args.ntomp_window)
            print(f"[run] start {w}", flush=True)
            running.append((n, subprocess.Popen([str(c) for c in cmd], cwd=w,
                                                stdout=log, stderr=subprocess.STDOUT), log))
        time.sleep(5)
        still = []
        for n, proc, log in running:
            rc = proc.poll()
            if rc is None:
                still.append((n, proc, log))
            else:
                log.close()
                if rc != 0:
                    print(f"[run] !! window {n} exited {rc}", flush=True)
                else:
                    print(f"[run] done {n}", flush=True)
        running = still
    print("[run] all windows finished", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ff", choices=["m3", "m3s", "m21E", "m21C"], required=True)
    p.add_argument("--ffdir", required=True)
    p.add_argument("--r-min", type=float, default=0.30)
    p.add_argument("--r-max", type=float, default=2.20)
    p.add_argument("--spacing", type=float, default=0.05)
    p.add_argument("--k", type=float, default=1000.0)
    p.add_argument("--pull-rate", type=float, default=0.0005, help="nm/ps for the steered stage")
    p.add_argument("--eq-steps", type=int, default=250_000, help="20 fs steps (250k = 5 ns)")
    p.add_argument("--prod-steps", type=int, default=5_000_000, help="20 fs steps (5M = 100 ns)")
    p.add_argument("--pull-nstout", type=int, default=250, help="pull output stride (250 = 5 ps)")
    p.add_argument("--concurrency", type=int, default=16)
    p.add_argument("--ntomp-setup", type=int, default=8)
    p.add_argument("--ntomp-window", type=int, default=2)
    p.add_argument("--stages", default="eq,steer,windows,run")
    p.add_argument("--gmx", default="/home/go34rit/programs/gromacs-2025.3/bin/gmx_mpi")
    a = p.parse_args()

    ffdir = Path(a.ffdir).resolve()
    stages = set(s.strip() for s in a.stages.split(","))

    start_gro = ffdir / "eq" / "eq.gro"
    if "eq" in stages:
        start_gro = stage_eq(a, ffdir, a.ff)
    steer_dir = ffdir / "steer"
    if "steer" in stages:
        steer_dir = stage_steer(a, ffdir, a.ff, start_gro)
    if "windows" in stages:
        wdir, names = stage_windows(a, ffdir, a.ff, steer_dir)
    else:
        wdir = ffdir / "windows"
        names = [f"w{c:.2f}".replace('.', 'p') for c in centres(a)]
    if "run" in stages:
        stage_run(a, wdir, names)


if __name__ == "__main__":
    main()
