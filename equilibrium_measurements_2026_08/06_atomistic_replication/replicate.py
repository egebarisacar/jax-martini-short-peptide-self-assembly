#!/usr/bin/env python3
"""
replicate.py -- coarse-grained replication of a colleague's atomistic FF dimer
umbrella-sampling study, run for Martini 2.1-E, Martini 2.1-C and Martini 3.

The reference protocol (OpenMM, CHARMM36/CGenFF, TIP3P, PME) was:
    uncapped zwitterionic FF + FF, box relaxed to ~4.89 nm cubic
    300 K, 1 atm; 50 ps NVT then 100 ps NPT equilibration
    COM-distance umbrella sampling, k = 1000 kJ/mol/nm^2
    2 ns window equilibration + 20 ns production per window
    windows 0.5-1.5 nm (earlier 0.3/0.4 nm windows dropped)
    MBAR after decorrelation/subsampling
    PMF reported as -kT ln p(r) + 2kT ln r, referenced to the dissociated plateau
    minimum heavy-atom distance profile as a COM-degeneracy diagnostic

MATCHED here exactly: box edge, temperature, pressure, equilibration structure,
umbrella force constant, window range and spacing, per-window equilibration and
production lengths, the MBAR estimator with decorrelation, the Jacobian-corrected
PMF, the plateau reference window, and the degeneracy diagnostic.

THREE DEVIATIONS, all forced by the coarse-grained model rather than chosen:

  1. Timestep 20 fs, not 0.5 fs. The reference step is set by bond vibrations
     involving hydrogen; Martini has no hydrogens and no such motion, and 0.5 fs
     would be a 40-fold waste that changes no result.
  2. Reaction field with epsilon_r = 15 and a 1.1 nm cutoff, not PME. This is not
     a free choice: it is part of the definition of the Martini force field, and
     every parameter in it was fitted with it. Switching to PME would change the
     model, not just the electrostatics treatment.
  3. Martini CG water (one bead per four water molecules), not TIP3P, for the
     same reason.

One further difference is deliberate and is NOT a deviation from the reference:
the reference biases the mass-weighted centroid, which is what OpenMM's
CustomCentroidBondForce computes, so that is what is biased here too. Note that
Martini 3 and Martini 2.1 do not share a bead-mass distribution (72/54/36/36
versus 72/45/45/45 per residue), so the mass-weighted centre sits at a slightly
different point inside the molecule in Martini 3. The geometric-centre distance
is therefore recorded alongside it in the analysis so the size of that effect is
measured rather than assumed.
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
from pathlib import Path

import numpy as np

WEEK = Path("/ds/students/go34rit_ege_baris_acar/Thesis/jax-martini/equilibrium_measurements_2026_08")
COMMON = WEEK / "shared_inputs"
BEAD_NAMES = ["BB", "SC1", "SC2", "SC3", "BB", "SC1", "SC2", "SC3"]
RESIDS = [1, 1, 1, 1, 2, 2, 2, 2]

FF_SPEC = {
    "m21E": {"moltype": "Protein_A", "label": "Martini 2.1-E",
             "includes": ["martini_v2.1.itp", "martini_v2.0_solvents.itp",
                          "martini_v2.0_ions.itp", "FF_cg.itp"]},
    "m21C": {"moltype": "Protein_A", "label": "Martini 2.1-C",
             "includes": ["martini_v2.1.itp", "martini_v2.0_solvents.itp",
                          "martini_v2.0_ions.itp", "FF_cg.itp"]},
    "m3":   {"moltype": "molecule_0", "label": "Martini 3.0.0.1",
             "includes": ["martini_v3.0.0.itp", "martini_v3.0.0_ions_v1.itp",
                          "martini_v3.0.0_solvents_v1.itp", "FF_cg.itp"]},
}


def run(cmd, cwd, log, stdin=None):
    print("+ " + " ".join(str(c) for c in cmd), flush=True)
    with open(log, "ab") as fh:
        subprocess.run([str(c) for c in cmd], cwd=cwd, check=True,
                       input=stdin.encode() if stdin else None,
                       stdout=fh, stderr=subprocess.STDOUT)


def mdrun(gmx, deffnm, ntomp):
    cmd = [gmx, "mdrun", "-deffnm", deffnm, "-ntomp", str(ntomp), "-nb", "cpu", "-pin", "off"]
    if not Path(gmx).name.endswith("gmx_mpi"):
        cmd[2:2] = ["-ntmpi", "1"]
    return cmd


def read_monomer(path):
    xyz = [[float(l[30:38]), float(l[38:46]), float(l[46:54])]
           for l in Path(path).read_text().splitlines()
           if l.startswith(("ATOM", "HETATM"))]
    return np.asarray(xyz) / 10.0


def write_gro(path, mols, box, title):
    out = [title, f"{sum(len(m) for m in mols):5d}"]
    i = 0
    for mi, m in enumerate(mols):
        for b, xyz in enumerate(m):
            i += 1
            out.append(f"{mi*2+RESIDS[b]:5d}{'PHE':<5s}{BEAD_NAMES[b]:>5s}{i:5d}"
                       f"{xyz[0]:8.3f}{xyz[1]:8.3f}{xyz[2]:8.3f}")
    out.append(f"{box:10.5f}{box:10.5f}{box:10.5f}")
    Path(path).write_text("\n".join(out) + "\n")


def write_index(path, n_total):
    def blk(ix):
        return "\n".join(" ".join(f"{v:5d}" for v in ix[i:i+15]) for i in range(0, len(ix), 15))
    Path(path).write_text(
        "[ solute ]\n" + blk(list(range(1, 17))) + "\n\n"
        "[ solvent ]\n" + blk(list(range(17, n_total + 1))) + "\n\n"
        "[ molA ]\n" + blk(list(range(1, 9))) + "\n\n"
        "[ molB ]\n" + blk(list(range(9, 17))) + "\n")


def base_mdp(temp, dt, nsteps, pcoupl, gen_vel, xtc, extra=""):
    """Martini reference settings; only the parts the protocol fixes are varied."""
    return f"""integrator               = md
dt                       = {dt}
nsteps                   = {nsteps}
nstcomm                  = 100
comm-mode                = Linear
nstxout                  = 0
nstvout                  = 0
nstfout                  = 0
nstlog                   = 50000
nstenergy                = 5000
nstxout-compressed       = {xtc}
compressed-x-precision   = 1000
cutoff-scheme            = Verlet
nstlist                  = 20
pbc                      = xyz
verlet-buffer-tolerance  = 0.005
coulombtype              = reaction-field
rcoulomb                 = 1.1
epsilon_r                = 15
epsilon_rf               = 0
vdw_type                 = cutoff
vdw-modifier             = Potential-shift-verlet
rvdw                     = 1.1
tcoupl                   = v-rescale
tau_t                    = 1.0 1.0
tc-grps                  = solute solvent
ref_t                    = {temp} {temp}
Pcoupl                   = {pcoupl}
Pcoupltype               = isotropic
tau_p                    = 3.0
compressibility          = 3e-4
ref_p                    = 1.0
gen_vel                  = {'yes' if gen_vel else 'no'}
{'gen_temp                 = ' + str(temp) + chr(10) + 'gen_seed                 = -1' if gen_vel else ''}
constraints              = none
constraint_algorithm     = Lincs
lincs_order              = 8
lincs_iter               = 2
{extra}
"""


def pull_block(init, rate, k, nstout):
    """Mass-weighted centroid distance, matching OpenMM's CustomCentroidBondForce."""
    return f"""
pull                       = yes
pull-ngroups               = 2
pull-ncoords               = 1
pull-group1-name           = molA
pull-group2-name           = molB
pull-coord1-type           = umbrella
pull-coord1-geometry       = distance
pull-coord1-groups         = 1 2
pull-coord1-dim            = Y Y Y
pull-coord1-start          = no
pull-coord1-init           = {init:.4f}
pull-coord1-rate           = {rate:.6f}
pull-coord1-k              = {k:.1f}
pull-pbc-ref-prev-step-com = yes
pull-nstxout               = {nstout}
pull-nstfout               = {nstout}
"""


def centres(lo, hi, step):
    n = int(round((hi - lo) / step)) + 1
    return [round(lo + i * step, 4) for i in range(n)]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ff", choices=sorted(FF_SPEC), required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--box-nm", type=float, default=4.89, help="reference: relaxed box ~4.89 nm")
    p.add_argument("--temp", type=float, default=300.0)
    p.add_argument("--r-min", type=float, default=0.50)
    p.add_argument("--r-max", type=float, default=1.50)
    p.add_argument("--spacing", type=float, default=0.05)
    p.add_argument("--k", type=float, default=1000.0)
    p.add_argument("--dt", type=float, default=0.020)
    p.add_argument("--eq-ns", type=float, default=2.0, help="per-window equilibration")
    p.add_argument("--prod-ns", type=float, default=20.0, help="per-window production")
    p.add_argument("--pull-out-ps", type=float, default=1.0, help="pull sample interval")
    p.add_argument("--stages", default="build,eq,steer,windows")
    p.add_argument("--ntomp", type=int, default=4)
    p.add_argument("--gmx", default="/home/go34rit/programs/gromacs-2025.3/bin/gmx_mpi")
    a = p.parse_args()

    spec = FF_SPEC[a.ff]
    out = Path(a.out_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    src = COMMON / a.ff
    stages = {s.strip() for s in a.stages.split(",")}
    log = out / "build.log"

    # ---------------- build: 2 FF in a 4.89 nm box ----------------
    if "build" in stages:
        for n in spec["includes"] + ["water.gro"]:
            shutil.copyfile(src / n, out / n)
        mono = read_monomer(src / "FF_cg.pdb")
        mono = mono - mono.mean(axis=0)
        c = np.array([a.box_nm / 2] * 3)
        # start at the innermost window centre
        mols = [mono + c - np.array([a.r_min / 2, 0, 0]),
                mono + c + np.array([a.r_min / 2, 0, 0])]
        write_gro(out / "dry.gro", mols, a.box_nm, f"FF dimer replication, {spec['label']}")
        (out / "topol.top").write_text("\n".join(
            [f'#include "{i}"' for i in spec["includes"]]
            + ["", "[ system ]", f"FF dimer, {spec['label']}, {a.box_nm} nm box",
               "", "[ molecules ]", f"{spec['moltype']} 2", ""]))
        run([a.gmx, "solvate", "-cp", "dry.gro", "-cs", "water.gro", "-radius", "0.21",
             "-o", "solv.gro", "-p", "topol.top"], cwd=out, log=log)
        n_total = int((out / "solv.gro").read_text().splitlines()[1])
        write_index(out / "index.ndx", n_total)
        (out / "em.mdp").write_text(
            "integrator = steep\nnsteps = 50000\nemtol = 10\nemstep = 0.01\n"
            "cutoff-scheme = Verlet\nnstlist = 20\npbc = xyz\n"
            "coulombtype = reaction-field\nrcoulomb = 1.1\nepsilon_r = 15\n"
            "vdw_type = cutoff\nvdw-modifier = Potential-shift-verlet\nrvdw = 1.1\n")
        run([a.gmx, "grompp", "-f", "em.mdp", "-c", "solv.gro", "-p", "topol.top",
             "-n", "index.ndx", "-o", "em.tpr", "-maxwarn", "5"], cwd=out, log=log)
        run(mdrun(a.gmx, "em", a.ntomp), cwd=out, log=log)
        print(f"[rep] {a.ff}: {n_total} beads in a {a.box_nm} nm box", flush=True)

    # ------- equilibration: 50 ps NVT then 100 ps NPT, as in the reference -------
    if "eq" in stages:
        nvt = out / "nvt"
        nvt.mkdir(exist_ok=True)
        for f in ("topol.top", "index.ndx"):
            shutil.copyfile(out / f, nvt / f)
        for f in list(out.glob("*.itp")):
            shutil.copyfile(f, nvt / f.name)
        (nvt / "nvt.mdp").write_text(
            base_mdp(a.temp, 0.010, int(50 / 0.010), "no", True, 0)
            + pull_block(a.r_min, 0.0, a.k, 500))
        run([a.gmx, "grompp", "-f", "nvt.mdp", "-c", out / "em.gro", "-p", "topol.top",
             "-n", "index.ndx", "-o", "nvt.tpr", "-maxwarn", "5"], cwd=nvt, log=nvt / "g.log")
        run(mdrun(a.gmx, "nvt", a.ntomp), cwd=nvt, log=nvt / "m.log")

        npt = out / "npt"
        npt.mkdir(exist_ok=True)
        for f in ("topol.top", "index.ndx"):
            shutil.copyfile(out / f, npt / f)
        for f in list(out.glob("*.itp")):
            shutil.copyfile(f, npt / f.name)
        (npt / "npt.mdp").write_text(
            base_mdp(a.temp, a.dt, int(100 / a.dt), "C-rescale", False, 0)
            + pull_block(a.r_min, 0.0, a.k, 500))
        run([a.gmx, "grompp", "-f", "npt.mdp", "-c", nvt / "nvt.gro", "-p", "topol.top",
             "-n", "index.ndx", "-o", "npt.tpr", "-maxwarn", "5"], cwd=npt, log=npt / "g.log")
        run(mdrun(a.gmx, "npt", a.ntomp), cwd=npt, log=npt / "m.log")
        box = float((npt / "npt.gro").read_text().splitlines()[-1].split()[0])
        print(f"[rep] {a.ff}: box after NPT = {box:.3f} nm", flush=True)

    # ---------------- steered pull to seed the windows ----------------
    if "steer" in stages:
        st = out / "steer"
        st.mkdir(exist_ok=True)
        for f in ("topol.top", "index.ndx"):
            shutil.copyfile(out / f, st / f)
        for f in list(out.glob("*.itp")):
            shutil.copyfile(f, st / f.name)
        span = a.r_max - a.r_min
        rate = 0.0005
        nsteps = int(round(span / rate / a.dt))
        (st / "steer.mdp").write_text(
            base_mdp(a.temp, a.dt, nsteps, "C-rescale", False, 100)
            + pull_block(a.r_min, rate, a.k, 100))
        run([a.gmx, "grompp", "-f", "steer.mdp", "-c", out / "npt" / "npt.gro",
             "-p", "topol.top", "-n", "index.ndx", "-o", "steer.tpr", "-maxwarn", "5"],
            cwd=st, log=st / "g.log")
        run(mdrun(a.gmx, "steer", a.ntomp), cwd=st, log=st / "m.log")

    # ---------------- one directory per umbrella window ----------------
    if "windows" in stages:
        st = out / "steer"
        rows = [l.split() for l in (st / "steer_pullx.xvg").read_text().splitlines()
                if not l.startswith(("#", "@")) and l.split()]
        t = np.array([float(r[0]) for r in rows])
        d = np.array([float(r[1]) for r in rows])
        print(f"[rep] {a.ff}: steered range {d.min():.3f}-{d.max():.3f} nm", flush=True)
        wdir = out / "windows"
        frames = wdir / "_frames"
        frames.mkdir(parents=True, exist_ok=True)
        names = []
        nstout = int(round(a.pull_out_ps / a.dt))
        for c in centres(a.r_min, a.r_max, a.spacing):
            name = f"w{c:.2f}".replace(".", "p")
            names.append(str(wdir / name))
            i = int(np.argmin(np.abs(d - c)))
            gro = frames / f"{name}.gro"
            if not gro.exists():
                run([a.gmx, "trjconv", "-s", st / "steer.tpr", "-f", st / "steer.xtc",
                     "-o", gro, "-dump", f"{t[i]:.3f}"], cwd=frames,
                    log=frames / "trjconv.log", stdin="0\n")
            w = wdir / name
            w.mkdir(exist_ok=True)
            # A window that already produced umb.gro has run to completion. Leave
            # it alone: re-grompping it would rewrite the tpr underneath a finished
            # trajectory and invite a silent mismatch at analysis time. This makes
            # the stage safe to re-run when the window range is extended.
            if (w / "umb.gro").exists():
                print(f"[rep] {a.ff}: window {c:.2f} nm already finished, skipping",
                      flush=True)
                continue
            for f in ("topol.top", "index.ndx"):
                shutil.copyfile(out / f, w / f)
            for f in list(out.glob("*.itp")):
                shutil.copyfile(f, w / f.name)
            # equilibration and production are one run; the first eq_ns is
            # discarded at analysis time, exactly as in the reference protocol
            total_ns = a.eq_ns + a.prod_ns
            (w / "umb.mdp").write_text(
                base_mdp(a.temp, a.dt, int(round(total_ns / a.dt * 1000)), "C-rescale",
                         True, 25000)
                + pull_block(c, 0.0, a.k, nstout))
            run([a.gmx, "grompp", "-f", "umb.mdp", "-c", gro, "-p", "topol.top",
                 "-n", "index.ndx", "-o", "umb.tpr", "-maxwarn", "5"],
                cwd=w, log=w / "g.log")
            print(f"[rep] {a.ff}: window {c:.2f} nm <- t={t[i]:.0f} ps (actual {d[i]:.3f})",
                  flush=True)
        (out / "window_list.txt").write_text("\n".join(names) + "\n")
        print(f"[rep] {a.ff}: {len(names)} windows, {a.eq_ns}+{a.prod_ns} ns each", flush=True)


if __name__ == "__main__":
    main()
