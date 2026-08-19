#!/usr/bin/env python3
"""
build_dimer.py -- Task A: build a 2-FF-in-water box for the dimerization PMF.

Produces, for one force field (m3 | m21E):
    dimer_dry.gro     two FF molecules on the x axis at a chosen COM separation
    dimer_solv.gro    + Martini CG water
    topol.top
    index.ndx         [solute] [solvent] [molA] [molB]
    em.tpr / em.gro   steepest-descent minimised

Both force fields give FF eight beads with identical names (BB, SC1, SC2, SC3) and
identical connectivity, so the same monomer template is reused for both; only the
[moleculetype] name and the #include list differ.
"""

from __future__ import annotations

import argparse
import subprocess
from pathlib import Path

import numpy as np

FF_SPEC = {
    "m3": {
        "moltype": "molecule_0",
        "includes": ["martini_v3.0.0.itp", "martini_v3.0.0_ions_v1.itp",
                     "martini_v3.0.0_solvents_v1.itp", "FF_cg.itp"],
        "label": "Martini 3.0.0.1",
    },
    "m21E": {
        "moltype": "Protein_A",
        "includes": ["martini_v2.1.itp", "martini_v2.0_solvents.itp",
                     "martini_v2.0_ions.itp", "FF_cg.itp"],
        "label": "Martini 2.1 (E)",
    },
    "m21C": {
        "moltype": "Protein_A",
        "includes": ["martini_v2.1.itp", "martini_v2.0_solvents.itp",
                     "martini_v2.0_ions.itp", "FF_cg.itp"],
        "label": "Martini 2.1 (C)",
    },
}

BEAD_NAMES = ["BB", "SC1", "SC2", "SC3", "BB", "SC1", "SC2", "SC3"]
RESIDS = [1, 1, 1, 1, 2, 2, 2, 2]



# The per-force-field input directories were renamed (m21E -> martini21E etc.)
# after these scripts were written, so map the short key used on the command
# line onto the directory name, falling back to the key for older layouts.
FF_DIR = {"m21E": "martini21E", "m21C": "martini21C", "m3": "martini3"}


def ff_input_dir(common_dir, ff):
    base = Path(common_dir).resolve()
    for name in (FF_DIR.get(ff, ff), ff):
        if (base / name).is_dir():
            return base / name
    raise FileNotFoundError(f"no input directory for {ff!r} under {base}")

def run(cmd, cwd, stdin=None):
    print("+ " + " ".join(str(c) for c in cmd), flush=True)
    subprocess.run([str(c) for c in cmd], cwd=cwd, check=True,
                   input=stdin, text=True if stdin is not None else None)


def read_monomer_pdb(path: Path) -> np.ndarray:
    """Return (8, 3) coordinates in nm, in file order (BB SC1 SC2 SC3 x2)."""
    coords = []
    for line in Path(path).read_text().splitlines():
        if line.startswith(("ATOM", "HETATM")):
            coords.append([float(line[30:38]), float(line[38:46]), float(line[46:54])])
    arr = np.asarray(coords, dtype=float)
    if arr.shape != (8, 3):
        raise ValueError(f"expected 8 beads in {path}, got {arr.shape}")
    return arr / 10.0  # PDB is in Angstrom, GRO is in nm


def write_gro(path: Path, mols: list[np.ndarray], box: float, title: str):
    lines = [title, f"{sum(len(m) for m in mols):5d}"]
    atom_index = 0
    for mol_i, mol in enumerate(mols):
        for bead_i, xyz in enumerate(mol):
            atom_index += 1
            resid = mol_i * 2 + RESIDS[bead_i]
            lines.append(
                f"{resid:5d}{'PHE':<5s}{BEAD_NAMES[bead_i]:>5s}{atom_index:5d}"
                f"{xyz[0]:8.3f}{xyz[1]:8.3f}{xyz[2]:8.3f}"
            )
    lines.append(f"{box:10.5f}{box:10.5f}{box:10.5f}")
    path.write_text("\n".join(lines) + "\n")


def write_index(path: Path, n_solute: int, n_total: int, beads_per_mol: int = 8):
    def block(indices):
        out = []
        for i in range(0, len(indices), 15):
            out.append(" ".join(f"{v:5d}" for v in indices[i:i + 15]))
        return "\n".join(out)

    solute = list(range(1, n_solute + 1))
    solvent = list(range(n_solute + 1, n_total + 1))
    mol_a = list(range(1, beads_per_mol + 1))
    mol_b = list(range(beads_per_mol + 1, 2 * beads_per_mol + 1))
    path.write_text(
        "[ solute ]\n" + block(solute) + "\n\n"
        "[ solvent ]\n" + block(solvent) + "\n\n"
        "[ molA ]\n" + block(mol_a) + "\n\n"
        "[ molB ]\n" + block(mol_b) + "\n"
    )


def gro_atom_count(path: Path) -> int:
    return int(Path(path).read_text().splitlines()[1].strip())


def build(args):
    spec = FF_SPEC[args.ff]
    out = Path(args.out_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    common = ff_input_dir(args.common_dir, args.ff)

    for name in spec["includes"] + ["water.gro"]:
        src = common / name
        if not src.exists():
            raise FileNotFoundError(src)
        (out / name).write_bytes(src.read_bytes())
    # em.mdp: m3 dir has one; reuse it for both (identical Martini RF settings)
    (out / "em.mdp").write_bytes((ff_input_dir(args.common_dir, "m3") / "em.mdp").read_bytes())

    mono = read_monomer_pdb(common / "FF_cg.pdb")
    mono = mono - mono.mean(axis=0)  # centre on its own COM

    L = args.box_nm
    half = args.init_sep_nm / 2.0
    centre = np.array([L / 2.0, L / 2.0, L / 2.0])
    mol_a = mono + centre - np.array([half, 0.0, 0.0])
    mol_b = mono + centre + np.array([half, 0.0, 0.0])

    dry = out / "dimer_dry.gro"
    write_gro(dry, [mol_a, mol_b], L, f"FF dimer, {spec['label']}, COM sep {args.init_sep_nm:.2f} nm")

    topol = out / "topol.top"
    topol.write_text(
        "\n".join(
            [f'#include "{inc}"' for inc in spec["includes"]]
            + ["", "[ system ]", f"FF dimer PMF, {spec['label']}, {L:.2f} nm box",
               "", "[ molecules ]", f"{spec['moltype']} 2", ""]
        )
    )

    solv = out / "dimer_solv.gro"
    run([args.gmx, "solvate", "-cp", dry, "-cs", out / "water.gro",
         "-radius", "0.21", "-o", solv, "-p", topol], cwd=out)

    n_total = gro_atom_count(solv)
    write_index(out / "index.ndx", 16, n_total)
    print(f"[build] {args.ff}: {n_total} beads total ({n_total - 16} water)", flush=True)

    run([args.gmx, "grompp", "-f", out / "em.mdp", "-c", solv, "-p", topol,
         "-n", out / "index.ndx", "-o", out / "em.tpr", "-maxwarn", "5"], cwd=out)
    # NOTE: this GROMACS 2025.3 build is real-MPI (Open MPI), compiled WITHOUT
    # thread-MPI, so "-ntmpi" is a fatal error here. Invoked bare, gmx_mpi runs
    # as a single MPI rank, which is what we want for these small systems.
    mdrun = [args.gmx, "mdrun", "-deffnm", "em", "-ntomp", str(args.ntomp),
             "-nb", "cpu", "-pin", "off"]
    if not Path(args.gmx).name.endswith("gmx_mpi"):
        mdrun[2:2] = ["-ntmpi", "1"]
    run(mdrun, cwd=out)
    print(f"[build] done: {out}", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ff", choices=sorted(FF_SPEC), required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--common-dir",
                   default="/ds/students/go34rit_ege_baris_acar/Thesis/jax-martini/equilibrium_measurements_2026_08/common")
    p.add_argument("--box-nm", type=float, default=8.0)
    p.add_argument("--init-sep-nm", type=float, default=0.45)
    p.add_argument("--ntomp", type=int, default=4)
    p.add_argument("--gmx", default="/home/go34rit/programs/gromacs-2025.3/bin/gmx_mpi")
    build(p.parse_args())


if __name__ == "__main__":
    main()
