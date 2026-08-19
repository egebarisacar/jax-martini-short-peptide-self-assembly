#!/usr/bin/env python3
"""
run_detach_pmf.py -- Task C-primary: equilibrate, steer and set up the umbrella
windows for pulling one FF molecule off a preformed aggregate.

Same three-stage shape as the dimer PMF (eq at the starting separation, slow
steered pull outward, one window per centre), with two pull groups:
  puller     the 8 beads of molecule 0 (the outermost molecule of the carve)
  aggregate  the remaining N-1 molecules

Both groups carry w_i = 1/m_i so the coordinate is a GEOMETRIC-centre distance,
identical in the two force fields despite their different bead masses.
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
from pathlib import Path

import numpy as np

WEEK = Path("/ds/students/go34rit_ege_baris_acar/Thesis/jax-martini/equilibrium_measurements_2026_08")
BASE_MDP = WEEK / "shared_inputs" / "mdp" / "martini_base.mdp"


def run(cmd, cwd, log=None, check=True, stdin=None):
    print("+ " + " ".join(str(c) for c in cmd), flush=True)
    if log is None:
        return subprocess.run([str(c) for c in cmd], cwd=cwd, check=check,
                              input=stdin.encode() if stdin else None)
    with open(log, "ab") as fh:
        return subprocess.run([str(c) for c in cmd], cwd=cwd, check=check,
                              input=stdin.encode() if stdin else None,
                              stdout=fh, stderr=subprocess.STDOUT)


def mdrun_cmd(gmx, deffnm, ntomp, gpu_id=None):
    cmd = [gmx, "mdrun", "-deffnm", deffnm, "-ntomp", str(ntomp), "-pin", "off"]
    if not Path(gmx).name.endswith("gmx_mpi"):
        cmd[2:2] = ["-ntmpi", "1"]
    cmd += ["-nb", "cpu"] if gpu_id is None else ["-nb", "gpu", "-gpu_id", str(gpu_id)]
    return cmd


def pull_block(weights_puller, weights_agg, init, rate, k, nstout, pbcatom=None):
    lines = [
        "",
        "; ---- monomer detachment: geometric-centre distance ----",
        "pull                       = yes",
        "pull-ngroups               = 2",
        "pull-ncoords               = 1",
        "pull-group1-name           = puller",
        f"pull-group1-weights        = {weights_puller}",
        "pull-group2-name           = aggregate",
        f"pull-group2-weights        = {weights_agg}",
    ]
    if pbcatom is not None:
        # The aggregate spans more than half the box, so GROMACS requires an
        # explicit, centrally placed PBC reference atom for that group.
        lines.append(f"pull-group2-pbcatom        = {pbcatom}")
    return "\n".join(lines + [
        "pull-coord1-type           = umbrella",
        "pull-coord1-geometry       = distance",
        "pull-coord1-groups         = 1 2",
        "pull-coord1-dim            = Y Y Y",
        "pull-coord1-start          = no",
        f"pull-coord1-init           = {init:.4f}",
        f"pull-coord1-rate           = {rate:.6f}",
        f"pull-coord1-k              = {k:.1f}",
        "pull-pbc-ref-prev-step-com = yes",
        f"pull-nstxout               = {nstout}",
        f"pull-nstfout               = {nstout}",
        "",
    ])


def write_mdp(path, nsteps, wp, wa, init, rate, k, nstout, gen_vel=False, xtc=None,
              pbcatom=None, posres=False):
    t = BASE_MDP.read_text() + f"\nnsteps                   = {nsteps}\n"
    if gen_vel:
        t = t.replace("gen_vel                  = no",
                      "gen_vel                  = yes\ngen_temp                 = 303\ngen_seed                 = -1")
    if xtc is not None:
        t = t.replace("nstxout-compressed       = 25000", f"nstxout-compressed       = {xtc}")
    if posres:
        # refcoord-scaling is required whenever position restraints are combined
        # with pressure coupling, or the reference positions drift out of the box.
        t = ("define                   = -DPOSRES\n"
             "refcoord-scaling         = com\n") + t
    Path(path).write_text(t + pull_block(wp, wa, init, rate, k, nstout, pbcatom))


def stage_copy(src: Path, dst: Path):
    dst.mkdir(exist_ok=True, parents=True)
    for name in ("topol.top", "index.ndx"):
        shutil.copyfile(src / name, dst / name)
    for pattern in ("FF_*.itp", "martini_*.itp"):
        for f in src.glob(pattern):
            shutil.copyfile(f, dst / f.name)


def centres(r_min, r_max, spacing):
    out, r = [], r_min
    while r <= r_max + 1e-9:
        out.append(round(r, 4))
        r += spacing
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ffdir", required=True)
    p.add_argument("--r-min", type=float, default=2.0)
    p.add_argument("--r-max", type=float, default=5.0)
    p.add_argument("--spacing", type=float, default=0.10)
    p.add_argument("--k", type=float, default=600.0)
    p.add_argument("--pull-rate", type=float, default=0.0005)
    p.add_argument("--eq-steps", type=int, default=250_000)
    p.add_argument("--prod-steps", type=int, default=1_500_000, help="20 fs steps (1.5M = 30 ns)")
    p.add_argument("--pull-nstout", type=int, default=250)
    p.add_argument("--ntomp", type=int, default=6)
    p.add_argument("--gpu", default=None)
    p.add_argument("--stages", default="eq,steer,windows")
    p.add_argument("--gmx", default="/home/go34rit/programs/gromacs-2025.3/bin/gmx_mpi")
    a = p.parse_args()

    ff = Path(a.ffdir).resolve()
    stages = set(s.strip() for s in a.stages.split(","))
    wp, wa = Path(ff / "pull_weights.txt").read_text().splitlines()[:2]
    meta = dict(l.split() for l in (ff / "meta.txt").read_text().splitlines())
    r_start = float(meta["r_start"])
    pbcatom = int(meta["pbcatom"]) if "pbcatom" in meta else None
    posres = "posres_k" in meta

    if "eq" in stages:
        eq = ff / "eq"
        stage_copy(ff, eq)
        write_mdp(eq / "eq.mdp", a.eq_steps, wp, wa, r_start, 0.0, a.k, 5000, gen_vel=True,
                  pbcatom=pbcatom, posres=posres)
        run([a.gmx, "grompp", "-f", "eq.mdp", "-c", ff / "em.gro", "-p", "topol.top",
             "-n", "index.ndx", "-r", ff / "em.gro", "-o", "eq.tpr", "-maxwarn", "5"],
            cwd=eq, log=eq / "grompp.log")
        run(mdrun_cmd(a.gmx, "eq", a.ntomp, a.gpu), cwd=eq, log=eq / "mdrun.log")

    if "steer" in stages:
        st = ff / "steer"
        stage_copy(ff, st)
        span = a.r_max - r_start
        nsteps = int(round(span / a.pull_rate / 0.020))
        print(f"[detach] steer {r_start:.2f} -> {a.r_max} nm = {nsteps} steps", flush=True)
        write_mdp(st / "steer.mdp", nsteps, wp, wa, r_start, a.pull_rate, a.k, 100, xtc=100,
                  pbcatom=pbcatom, posres=posres)
        run([a.gmx, "grompp", "-f", "steer.mdp", "-c", ff / "eq" / "eq.gro", "-p", "topol.top",
             "-n", "index.ndx", "-r", ff / "em.gro", "-o", "steer.tpr", "-maxwarn", "5"],
            cwd=st, log=st / "grompp.log")
        run(mdrun_cmd(a.gmx, "steer", a.ntomp, a.gpu), cwd=st, log=st / "mdrun.log")

    if "windows" in stages:
        st = ff / "steer"
        rows = [l.split() for l in (st / "steer_pullx.xvg").read_text().splitlines()
                if not l.startswith(("#", "@"))]
        times = np.array([float(r[0]) for r in rows])
        dists = np.array([float(r[1]) for r in rows])
        print(f"[detach] steered range {dists.min():.3f}-{dists.max():.3f} nm", flush=True)
        wdir = ff / "windows"
        frames = wdir / "_frames"
        frames.mkdir(parents=True, exist_ok=True)
        names = []
        for c in centres(a.r_min, a.r_max, a.spacing):
            name = f"w{c:.2f}".replace(".", "p")
            names.append(name)
            i = int(np.argmin(np.abs(dists - c)))
            gro = frames / f"{name}.gro"
            if not gro.exists():
                run([a.gmx, "trjconv", "-s", st / "steer.tpr", "-f", st / "steer.xtc",
                     "-o", gro, "-dump", f"{times[i]:.3f}"],
                    cwd=frames, log=frames / "trjconv.log", stdin="0\n")
            w = wdir / name
            stage_copy(ff, w)
            write_mdp(w / "umb.mdp", a.prod_steps, wp, wa, c, 0.0, a.k, a.pull_nstout,
                      gen_vel=True, xtc=25000, pbcatom=pbcatom, posres=posres)
            run([a.gmx, "grompp", "-f", "umb.mdp", "-c", gro, "-p", "topol.top",
                 "-n", "index.ndx", "-r", ff / "em.gro", "-o", "umb.tpr", "-maxwarn", "5"],
                cwd=w, log=w / "grompp.log")
            print(f"[detach] window {c:.2f} <- t={times[i]:.0f} ps (actual {dists[i]:.3f})", flush=True)
        (ff / "window_list.txt").write_text("\n".join(str(wdir / n) for n in names) + "\n")


if __name__ == "__main__":
    main()
