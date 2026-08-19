#!/usr/bin/env python3
"""
build_detach.py -- Task C-primary: monomer-detachment PMF from a real aggregate.

This is the supervisor's "free energy profile of FF assembly" item, with the
reaction coordinate changed (WEEKPLAN SS3.4).  Biasing the radius of gyration of
N molecules is a poor coordinate: at large Rg the free energy is dominated by
translational entropy and depends on the box, and at fixed Rg the system can sit
in many arrangements whose interconversion is orthogonal to the coordinate.
Pulling ONE molecule off a preformed aggregate is well posed -- a single moving
body, whose orthogonal degrees of freedom relax on the sampling timescale -- and
it yields a genuine per-molecule assembly free energy.  It also has a published
all-atom counterpart: Anderson, Lake & McCullagh (J. Phys. Chem. B 2018) compute
exactly this for monomeric addition to the FF nanotube.

The aggregate is a contiguous fragment carved out of a real Martini 2.1-E
production trajectory, and the SAME carved coordinates are used for both force
fields, so the two PMFs differ only by the force field.

Reaction coordinate: distance between the geometric centre of the pulled molecule
and the geometric centre of the remaining N-1 molecules.  Geometric rather than
mass-weighted because the two force fields do not share a bead-mass distribution
(see 03_dimer_free_energy/run_dimer_pmf.py).
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
from pathlib import Path

import numpy as np

BEADS_PER_MOL = 8
BEAD_NAMES = ["BB", "SC1", "SC2", "SC3", "BB", "SC1", "SC2", "SC3"]
RESIDS = [1, 1, 1, 1, 2, 2, 2, 2]
MASSES = {"m3": [72., 54., 36., 36., 72., 54., 36., 36.],
          "m21E": [72., 45., 45., 45., 72., 45., 45., 45.]}
FF_SPEC = {
    "m3": {"moltype": "molecule_0",
           "includes": ["martini_v3.0.0.itp", "martini_v3.0.0_ions_v1.itp",
                        "martini_v3.0.0_solvents_v1.itp", "FF_cg.itp"],
           "label": "Martini 3.0.0.1"},
    "m21E": {"moltype": "Protein_A",
             "includes": ["martini_v2.1.itp", "martini_v2.0_solvents.itp",
                          "martini_v2.0_ions.itp", "FF_cg.itp"],
             "label": "Martini 2.1 (E)"},
}


def run(cmd, cwd, log, stdin=None):
    print("+ " + " ".join(str(c) for c in cmd), flush=True)
    with open(log, "ab") as fh:
        subprocess.run([str(c) for c in cmd], cwd=cwd, check=True,
                       input=stdin.encode() if stdin else None,
                       stdout=fh, stderr=subprocess.STDOUT)


def read_gro_mols(path):
    lines = Path(path).read_text().splitlines()
    n = int(lines[1])
    xyz = np.array([[float(l[20:28]), float(l[28:36]), float(l[36:44])]
                    for l in lines[2:2 + n]])
    return xyz.reshape(-1, BEADS_PER_MOL, 3)


def write_gro(path, coords, box, title):
    n_mol = coords.shape[0]
    out = [title, f"{n_mol * BEADS_PER_MOL:5d}"]
    idx = 0
    for m in range(n_mol):
        for b in range(BEADS_PER_MOL):
            idx += 1
            out.append(f"{(m*2+RESIDS[b])%100000:5d}{'PHE':<5s}{BEAD_NAMES[b]:>5s}"
                       f"{idx%100000:5d}{coords[m,b,0]:8.3f}{coords[m,b,1]:8.3f}{coords[m,b,2]:8.3f}")
    out.append(f"{box:10.5f}{box:10.5f}{box:10.5f}")
    Path(path).write_text("\n".join(out) + "\n")


def write_index(path, n_mol, n_total):
    def block(ix):
        return "\n".join(" ".join(f"{v:5d}" for v in ix[i:i+15]) for i in range(0, len(ix), 15))
    n_pep = n_mol * BEADS_PER_MOL
    puller = list(range(1, BEADS_PER_MOL + 1))                  # molecule 0
    rest = list(range(BEADS_PER_MOL + 1, n_pep + 1))            # molecules 1..N-1
    Path(path).write_text(
        "[ solute ]\n" + block(list(range(1, n_pep + 1))) + "\n\n"
        "[ solvent ]\n" + block(list(range(n_pep + 1, n_total + 1))) + "\n\n"
        "[ puller ]\n" + block(puller) + "\n\n"
        "[ aggregate ]\n" + block(rest) + "\n")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--carve", required=True, help="contiguous N-molecule carve from extract_seeds.py")
    p.add_argument("--ff", choices=sorted(FF_SPEC), required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--box-nm", type=float, default=14.0)
    p.add_argument("--common-dir",
                   default="/ds/students/go34rit_ege_baris_acar/Thesis/jax-martini/equilibrium_measurements_2026_08/common")
    p.add_argument("--ntomp", type=int, default=6)
    p.add_argument("--gmx", default="/home/go34rit/programs/gromacs-2025.3/bin/gmx_mpi")
    a = p.parse_args()

    spec = FF_SPEC[a.ff]
    out = Path(a.out_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    log = out / "build.log"
    common = Path(a.common_dir).resolve() / a.ff
    for name in spec["includes"] + ["water.gro"]:
        shutil.copyfile(common / name, out / name)
    shutil.copyfile(Path(a.common_dir).resolve() / "m3" / "em.mdp", out / "em.mdp")

    mols = read_gro_mols(a.carve)
    n_mol = mols.shape[0]
    centres = mols.mean(axis=1)
    centroid = centres.mean(axis=0)
    d = np.linalg.norm(centres - centroid, axis=1)
    # The pulled molecule must start ON THE SURFACE: take the outermost one.
    surface = int(np.argmax(d))
    order = [surface] + [i for i in range(n_mol) if i != surface]
    mols = mols[order]
    # Recentre the whole aggregate in the box.
    mols = mols - mols.reshape(-1, 3).mean(axis=0) + a.box_nm / 2.0
    r0 = np.linalg.norm(mols[0].mean(axis=0) - mols[1:].reshape(-1, 3).mean(axis=0))
    extent = mols.reshape(-1, 3).max(axis=0) - mols.reshape(-1, 3).min(axis=0)
    print(f"[detach] {a.ff}: N={n_mol}, aggregate extent {np.round(extent,2)} nm, "
          f"puller starts at r = {r0:.3f} nm", flush=True)

    dry = out / "conf_dry.gro"
    write_gro(dry, mols, a.box_nm, f"FF detachment seed N={n_mol}, {spec['label']}")

    topol = out / "topol.top"
    topol.write_text("\n".join(
        [f'#include "{i}"' for i in spec["includes"]]
        + ["", "[ system ]", f"FF monomer detachment, {spec['label']}, N={n_mol}",
           "", "[ molecules ]", f"{spec['moltype']} {n_mol}", ""]))

    solv = out / "conf_solv.gro"
    run([a.gmx, "solvate", "-cp", dry, "-cs", out / "water.gro", "-radius", "0.21",
         "-o", solv, "-p", topol], cwd=out, log=log)
    n_total = int(Path(solv).read_text().splitlines()[1])
    write_index(out / "index.ndx", n_mol, n_total)

    run([a.gmx, "grompp", "-f", "em.mdp", "-c", solv, "-p", topol, "-n", "index.ndx",
         "-o", "em.tpr", "-maxwarn", "5"], cwd=out, log=log)
    md = [a.gmx, "mdrun", "-deffnm", "em", "-ntomp", str(a.ntomp), "-nb", "cpu", "-pin", "off"]
    if not Path(a.gmx).name.endswith("gmx_mpi"):
        md[2:2] = ["-ntmpi", "1"]
    run(md, cwd=out, log=log)

    # Weights file fragment for the pull block, written for run_detach_pmf.py.
    w = [1.0 / m for m in MASSES[a.ff]]
    lo = min(w)
    (out / "pull_weights.txt").write_text(
        " ".join(f"{v/lo:.6f}" for v in w) + "\n"
        + " ".join(f"{v/lo:.6f}" for v in w * (n_mol - 1)) + "\n")
    (out / "meta.txt").write_text(f"n_mol {n_mol}\nr_start {r0:.4f}\nbox {a.box_nm}\n"
                                  f"n_total {n_total}\nff {a.ff}\n")
    print(f"[detach] built {out}: {n_total} beads", flush=True)


if __name__ == "__main__":
    main()
