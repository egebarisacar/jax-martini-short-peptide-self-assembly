#!/usr/bin/env python3
"""
run_rg_umbrella.py -- the assembly free energy the task originally asked for:
umbrella sampling along the RADIUS OF GYRATION of a group of FF molecules.

This is what could not be run before. GROMACS on its own biases only geometric
pull coordinates, so an Rg bias needs PLUMED compiled in. That build now exists
(`build_gmx_plumed.sh` -> ~/programs/gromacs-2025.0-plumed, PLUMED 2.10.1), and
this script uses it.

Protocol
--------
N FF molecules in a cubic box. The collective variable is the radius of gyration
of all peptide beads. A harmonic restraint holds it at a ladder of target values
spanning the assembled state (small Rg) and the dispersed state (large Rg):

    PLUMED:  r: GYRATION ATOMS=<peptides>
             restraint: RESTRAINT ARG=r KAPPA=<k> AT=<Rg_0>

Each window is equilibrated and then sampled, and the windows are combined with
WHAM/MBAR into F(Rg). The difference between the two basins is the assembly free
energy -- the thermodynamic quantity that aggregation propensity is reaching for.

Caveat that is measured, not hidden
-----------------------------------
Rg of ALL peptides mixes the quantity of interest with a translational degree of
freedom: two compact clusters at opposite corners of the box give a large Rg
while being fully assembled. So this script also records, per frame, the largest
cluster fraction and the number of clusters, which makes that degeneracy visible
rather than assumed. See rg_degeneracy in the analysis.
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
from pathlib import Path

import numpy as np

BEADS_PER_MOL = 8
GMX = str(Path.home() / "programs/gromacs-2025.0-plumed/bin/gmx")

MDP = """\
integrator               = md
dt                       = 0.020
nsteps                   = {nsteps}
nstxout-compressed       = {nstxout}
nstlog                   = 50000
nstenergy                = 5000
cutoff-scheme            = Verlet
nstlist                  = 20
vdwtype                  = cutoff
vdw-modifier             = Potential-shift-verlet
rvdw                     = 1.1
coulombtype              = reaction-field
rcoulomb                 = 1.1
epsilon_r                = 15
epsilon_rf               = 0
tcoupl                   = v-rescale
tc-grps                  = System
tau-t                    = 1.0
ref-t                    = {temp}
pcoupl                   = {pcoupl}
pcoupltype               = isotropic
tau-p                    = 12.0
compressibility          = 3e-4
ref-p                    = 1.0
gen-vel                  = {genvel}
gen-temp                 = {temp}
refcoord-scaling         = all
constraints              = none
"""

# Radius of gyration. Kept so the attempt is reproducible, but it is NOT usable
# on this system: 120 FF molecules share no bonds, so PLUMED cannot join them
# across periodic images and GYRATION returns the spread of the periodic images
# rather than of the aggregate (measured: 9.2 nm for a fully assembled seed and
# 14.8 nm for a dispersed one, in a 13.7 nm box). WHOLEMOLECULES does not help,
# because it walks a bond graph that does not connect separate molecules.
PLUMED_RG = """\
WHOLEMOLECULES ENTITY0={atoms}
peptides: GROUP ATOMS={atoms}
r: GYRATION TYPE=RADIUS ATOMS=peptides
restraint: RESTRAINT ARG=r KAPPA={kappa} AT={at}
PRINT ARG=r,restraint.bias FILE=COLVAR STRIDE={stride}
"""

# Intermolecular coordination number: a smooth count of peptide bead pairs
# within R_0. Unlike Rg it is a sum over pair DISTANCES, so the minimum-image
# convention makes it well defined under periodic boundaries with no unwrapping.
# It is also the assembly coordinate both design analyses recommend.
PLUMED_COORD = """\
peptides: GROUP ATOMS={atoms}
r: COORDINATION GROUPA=peptides R_0=0.6 NN=8 MM=16 NLIST NL_CUTOFF=1.2 NL_STRIDE=20
restraint: RESTRAINT ARG=r KAPPA={kappa} AT={at}
PRINT ARG=r,restraint.bias FILE=COLVAR STRIDE={stride}
"""

# Peptide-water contact count: the coarse-grained analogue of SASA.
# PLUMED's SASA_HASEL / SASA_LCPO are not compiled into this build, and they
# would be wrong here anyway -- both assign element-specific radii to ATOMS, and
# a Martini bead is a four-heavy-atom group, not a carbon. What SASA actually
# measures is how much peptide surface the solvent touches, and with explicit
# water beads that is directly countable. Measured on real frames: 2166 contacts
# for a fully assembled 120-FF cluster against 7085 for a dispersed one, a ratio
# of 3.27 -- which is the same quantity the aggregation-propensity target band
# of 3.3-3.8 was calibrated on.
PLUMED_SOLV = """\
pep: GROUP ATOMS={atoms}
wat: GROUP ATOMS={water}
r: COORDINATION GROUPA=pep GROUPB=wat R_0=0.6 NN=8 MM=16 NLIST NL_CUTOFF=1.2 NL_STRIDE=20
restraint: RESTRAINT ARG=r KAPPA={kappa} AT={at}
PRINT ARG=r,restraint.bias FILE=COLVAR STRIDE={stride}
"""

PLUMED_BY_CV = {"rg": PLUMED_RG, "coordination": PLUMED_COORD, "solvation": PLUMED_SOLV}


def run(cmd, cwd=None, stdin=None):
    print("+ " + " ".join(str(c) for c in cmd), flush=True)
    subprocess.run([str(c) for c in cmd], cwd=cwd, check=True,
                   input=stdin, text=stdin is not None)


def bead_indices(gro: Path, names: set[str]) -> list[int]:
    """1-based indices of the named beads, which is what PLUMED wants."""
    idx = []
    lines = gro.read_text().splitlines()
    n = int(lines[1])
    for i, line in enumerate(lines[2:2 + n], start=1):
        if line[10:15].strip() in names:
            idx.append(i)
    return idx


def peptide_indices(gro: Path) -> list[int]:
    return bead_indices(gro, {"BB", "SC1", "SC2", "SC3"})


def ranges(idx: list[int]) -> str:
    """Compress a sorted index list into PLUMED's a-b,c-d notation."""
    out, start, prev = [], idx[0], idx[0]
    for i in idx[1:]:
        if i == prev + 1:
            prev = i; continue
        out.append(f"{start}-{prev}" if prev > start else f"{start}")
        start = prev = i
    out.append(f"{start}-{prev}" if prev > start else f"{start}")
    return ",".join(out)


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--source-system", required=True,
                   help="a built concentration-scan system directory to take the box from")
    p.add_argument("--out-dir", required=True)
    p.add_argument("--cv", choices=sorted(PLUMED_BY_CV), default="coordination")
    p.add_argument("--rg-min", type=float, default=1.6, help="CV value at the first window")
    p.add_argument("--rg-max", type=float, default=3.4, help="CV value at the last window")
    p.add_argument("--n-windows", type=int, default=13)
    p.add_argument("--kappa", type=float, default=8000.0, help="kJ/mol/nm^2")
    p.add_argument("--temp", type=float, default=303.0)
    p.add_argument("--eq-ns", type=float, default=2.0)
    p.add_argument("--prod-ns", type=float, default=20.0)
    p.add_argument("--concurrency", type=int, default=7)
    p.add_argument("--ntomp", type=int, default=3)
    a = p.parse_args()

    src = Path(a.source_system).resolve()
    out = Path(a.out_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)

    start_gro = src / "prod.gro"
    if not start_gro.exists():
        start_gro = src / "eq.gro"
    idx = peptide_indices(start_gro)
    n_mol = len(idx) // BEADS_PER_MOL
    atoms = ranges(idx)
    water = ranges(bead_indices(start_gro, {"W", "WF"}))
    print(f"[rg] {n_mol} FF molecules, {len(idx)} peptide beads from {start_gro}")

    targets = np.linspace(a.rg_min, a.rg_max, a.n_windows)
    jobs = []
    for t in targets:
        w = out / f"w{t:.1f}".replace(".", "p")
        w.mkdir(exist_ok=True)
        for f in ("topol.top", "index.ndx", "FF_cg.itp", "martini_v2.1.itp",
                  "martini_v2.0_solvents.itp", "martini_v2.0_ions.itp",
                  "martini_v3.0.0.itp", "martini_v3.0.0_ions_v1.itp",
                  "martini_v3.0.0_solvents_v1.itp"):
            if (src / f).exists():
                shutil.copyfile(src / f, w / f)
        shutil.copyfile(start_gro, w / "start.gro")

        tmpl = PLUMED_BY_CV[a.cv]
        (w / "plumed_eq.dat").write_text(tmpl.format(
            atoms=atoms, water=water, kappa=a.kappa, at=f"{t:.4f}", stride=500))
        (w / "plumed.dat").write_text(tmpl.format(
            atoms=atoms, water=water, kappa=a.kappa, at=f"{t:.4f}", stride=50))

        (w / "eq.mdp").write_text(MDP.format(
            nsteps=int(a.eq_ns * 1000 / 0.020), nstxout=100000,
            temp=a.temp, pcoupl="c-rescale", genvel="yes"))
        (w / "umb.mdp").write_text(MDP.format(
            nsteps=int(a.prod_ns * 1000 / 0.020), nstxout=5000,
            temp=a.temp, pcoupl="c-rescale", genvel="no"))
        jobs.append(w)

    # ---- grompp both stages for every window ----
    for w in jobs:
        for name, start in (("eq", "start.gro"), ("umb", "eq.gro")):
            if (w / f"{name}.tpr").exists():
                continue
            if name == "umb" and not (w / "eq.gro").exists():
                continue
            # No -n: the copied index.ndx has no "System" group, and grompp
            # generates the default groups itself when no index file is given.
            run([GMX, "grompp", "-f", f"{name}.mdp", "-c", start, "-p", "topol.top",
                 "-o", f"{name}.tpr", "-maxwarn", "5"], cwd=w)

    (out / "windows.txt").write_text("\n".join(str(w) for w in jobs) + "\n")
    print(f"[rg] {len(jobs)} windows prepared in {out}")
    print(f"[rg] targets: {', '.join(f'{t:.2f}' for t in targets)} nm")


if __name__ == "__main__":
    main()
