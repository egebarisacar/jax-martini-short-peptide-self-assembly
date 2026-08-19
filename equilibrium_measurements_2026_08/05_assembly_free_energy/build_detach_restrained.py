#!/usr/bin/env python3
"""
build_detach_restrained.py -- Task C-primary, second attempt.

The first attempt pulled a monomer off a free 80-molecule aggregate.  That is
measurable in Martini 2.1 (the aggregate is unchanged after 5 ns) but NOT in
Martini 3, which disintegrates the same aggregate into 13 fragments over the
same 5 ns -- largest cluster 80/80 -> 6/80.  A detachment free energy needs the
object being detached from to still be there, so the free version has no
Martini 3 counterpart to compare against.

The dissolution is reported separately as a result in its own right (it is the
cleanest available evidence that Martini 3's failure is thermodynamic rather
than kinetic: dissolving a preformed aggregate crosses no barrier).  For the
PMF, the aggregate's BACKBONE beads are position-restrained, which:

  * makes the same measurement well posed in both force fields, on the same
    reference structure, so the difference is attributable to the force field;
  * leaves every side chain free, so the aggregate can still respond locally to
    the departing molecule;
  * changes what is measured, and this must be stated: it is the binding free
    energy of one monomer to a FIXED aggregate architecture, not the full
    thermodynamics including the aggregate's own relaxation.

Implementation note: position restraints in GROMACS are defined per
moleculetype, so restraining 79 of 80 identical copies requires splitting the
topology into two moleculetypes with identical parameters -- FF_pull (1 copy,
unrestrained) and FF_agg (79 copies, restrained).  The .gro already orders the
pulled molecule first, so no coordinate reordering is needed.
"""

from __future__ import annotations

import argparse
import re
import shutil
import subprocess
from pathlib import Path

import numpy as np

BEADS_PER_MOL = 8
BB_LOCAL = [1, 5]          # 1-based bead indices of the two backbone beads
MASSES = {"m3": [72., 54., 36., 36., 72., 54., 36., 36.],
          "m21E": [72., 45., 45., 45., 72., 45., 45., 45.]}
FF_SPEC = {
    "m3": {"moltype": "molecule_0",
           "includes": ["martini_v3.0.0.itp", "martini_v3.0.0_ions_v1.itp",
                        "martini_v3.0.0_solvents_v1.itp", "FF_split.itp"],
           "label": "Martini 3.0.0.1"},
    "m21E": {"moltype": "Protein_A",
             "includes": ["martini_v2.1.itp", "martini_v2.0_solvents.itp",
                          "martini_v2.0_ions.itp", "FF_split.itp"],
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


def split_topology(src_itp: Path, old_name: str, dst: Path, posres_k: float):
    """Emit FF_pull (free) and FF_agg (backbone-restrained) from one moleculetype."""
    text = src_itp.read_text()
    # Rename the moleculetype in each copy; everything else is byte-identical.
    def renamed(new_name):
        out, done = [], False
        in_block = False
        for line in text.splitlines():
            if re.match(r"^\s*\[\s*moleculetype\s*\]", line):
                in_block = True
                out.append(line)
                continue
            if in_block and line.strip() and not line.strip().startswith(";"):
                out.append(re.sub(re.escape(old_name), new_name, line, count=1))
                in_block, done = False, True
                continue
            out.append(line)
        if not done:
            raise ValueError(f"could not find the moleculetype name {old_name} in {src_itp}")
        return "\n".join(out)

    posres = ["", "[ position_restraints ]",
              "; backbone beads only -- side chains stay free (see module docstring)"]
    for b in BB_LOCAL:
        posres.append(f"{b:5d}     1 {posres_k:.1f} {posres_k:.1f} {posres_k:.1f}")
    dst.write_text(renamed("FF_pull") + "\n\n" + renamed("FF_agg")
                   + "\n" + "\n".join(posres) + "\n")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source-dir", required=True, help="dir built by build_detach.py")
    p.add_argument("--ff", choices=sorted(FF_SPEC), required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--posres-k", type=float, default=1000.0)
    p.add_argument("--box-nm", type=float, default=14.0)
    p.add_argument("--common-dir",
                   default="/ds/students/go34rit_ege_baris_acar/Thesis/jax-martini/equilibrium_measurements_2026_08/common")
    p.add_argument("--ntomp", type=int, default=4)
    p.add_argument("--gmx", default="/home/go34rit/programs/gromacs-2025.3/bin/gmx_mpi")
    a = p.parse_args()

    spec = FF_SPEC[a.ff]
    src = Path(a.source_dir).resolve()
    out = Path(a.out_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    log = out / "build.log"
    common = Path(a.common_dir).resolve() / a.ff

    for name in spec["includes"][:-1] + ["water.gro"]:
        shutil.copyfile(common / name, out / name)
    shutil.copyfile(Path(a.common_dir).resolve() / "m3" / "em.mdp", out / "em.mdp")
    split_topology(common / "FF_cg.itp", spec["moltype"], out / "FF_split.itp", a.posres_k)

    shutil.copyfile(src / "conf_dry.gro", out / "conf_dry.gro")
    mols = read_gro_mols(out / "conf_dry.gro")
    n_mol = mols.shape[0]

    topol = out / "topol.top"
    topol.write_text("\n".join(
        [f'#include "{i}"' for i in spec["includes"]]
        + ["", "[ system ]", f"FF monomer detachment (restrained aggregate), {spec['label']}",
           "", "[ molecules ]", "FF_pull 1", f"FF_agg {n_mol - 1}", ""]))

    solv = out / "conf_solv.gro"
    run([a.gmx, "solvate", "-cp", out / "conf_dry.gro", "-cs", out / "water.gro",
         "-radius", "0.21", "-o", solv, "-p", topol], cwd=out, log=log)
    n_total = int(Path(solv).read_text().splitlines()[1])

    # index groups
    def block(ix):
        return "\n".join(" ".join(f"{v:5d}" for v in ix[i:i + 15]) for i in range(0, len(ix), 15))
    n_pep = n_mol * BEADS_PER_MOL
    (out / "index.ndx").write_text(
        "[ solute ]\n" + block(list(range(1, n_pep + 1))) + "\n\n"
        "[ solvent ]\n" + block(list(range(n_pep + 1, n_total + 1))) + "\n\n"
        "[ puller ]\n" + block(list(range(1, BEADS_PER_MOL + 1))) + "\n\n"
        "[ aggregate ]\n" + block(list(range(BEADS_PER_MOL + 1, n_pep + 1))) + "\n")

    # PBC reference atom for the (large) aggregate group: the aggregate bead
    # closest to the aggregate's own geometric centre, as a GLOBAL 1-based index.
    agg = mols[1:].reshape(-1, 3)
    centre = agg.mean(axis=0)
    pbcatom = int(np.argmin(np.linalg.norm(agg - centre, axis=1))) + BEADS_PER_MOL + 1
    r_start = float(np.linalg.norm(mols[0].mean(axis=0) - agg.mean(axis=0)))

    run([a.gmx, "grompp", "-f", "em.mdp", "-c", solv, "-p", topol, "-n", "index.ndx",
         "-o", "em.tpr", "-r", solv, "-maxwarn", "5"], cwd=out, log=log)
    md = [a.gmx, "mdrun", "-deffnm", "em", "-ntomp", str(a.ntomp), "-nb", "cpu", "-pin", "off"]
    if not Path(a.gmx).name.endswith("gmx_mpi"):
        md[2:2] = ["-ntmpi", "1"]
    run(md, cwd=out, log=log)

    w = [1.0 / m for m in MASSES[a.ff]]
    lo = min(w)
    (out / "pull_weights.txt").write_text(
        " ".join(f"{v/lo:.6f}" for v in w) + "\n"
        + " ".join(f"{v/lo:.6f}" for v in w * (n_mol - 1)) + "\n")
    (out / "meta.txt").write_text(
        f"n_mol {n_mol}\nr_start {r_start:.4f}\nbox {a.box_nm}\nn_total {n_total}\n"
        f"ff {a.ff}\npbcatom {pbcatom}\nposres_k {a.posres_k}\n")
    print(f"[detach-r] {a.ff}: {n_total} beads, r_start {r_start:.3f} nm, "
          f"aggregate pbcatom {pbcatom}, posres k={a.posres_k} on backbone beads", flush=True)


if __name__ == "__main__":
    main()
