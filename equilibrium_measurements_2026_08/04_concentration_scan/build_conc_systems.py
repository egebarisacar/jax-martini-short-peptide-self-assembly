#!/usr/bin/env python3
"""
build_conc_systems.py -- Task B: build the concentration/hysteresis scan systems.

For every (N, start, force field) it produces a solvated, energy-minimised box:

  start = dispersed   N peptides placed at random by gmx insert-molecules
                      (the paper's own Screening Step 0 protocol)
  start = seeded      the same N peptides as one preformed condensed aggregate

The seeded start is what turns the scan from a nucleation-kinetics measurement
into a coexistence measurement (WEEKPLAN SS3.3).  Its molecules keep the
conformations and orientations they had in a real Martini 2.1-E production
trajectory; only their centres are relocated, onto an FCC lattice clipped to a
sphere, at the molecular number density measured from that same trajectory
(convex hull of the carved N>=300 fragments: 1.5-1.6 molecules/nm^3, i.e. about
12 beads/nm^3, a normal condensed Martini density).  Relocating the centres is
necessary because the source aggregate is a tube: carving 660 contiguous
molecules out of it yields an object ~19 nm long, which cannot coexist with
solution inside the fixed box the concentration axis requires.

Box volume is held FIXED across the scan so that concentration is the only axis
that moves; both force fields get byte-identical starting coordinates.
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
    # Identical to m21E except for the backbone bond force constant (400 vs
    # 1250 kJ/mol/nm^2), which lives in FF_cg.itp and is picked up from
    # shared_inputs/martini21C/. Bead types and masses are the same in both.
    "m21C": {
        "moltype": "Protein_A",
        "includes": ["martini_v2.1.itp", "martini_v2.0_solvents.itp",
                     "martini_v2.0_ions.itp", "FF_cg.itp"],
        "label": "Martini 2.1 (C)",
    },
}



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

def run(cmd, cwd, log, stdin=None):
    print("+ " + " ".join(str(c) for c in cmd), flush=True)
    with open(log, "ab") as fh:
        return subprocess.run([str(c) for c in cmd], cwd=cwd, check=True,
                              input=stdin.encode() if stdin else None,
                              stdout=fh, stderr=subprocess.STDOUT)


def read_gro_mols(path: Path) -> np.ndarray:
    lines = Path(path).read_text().splitlines()
    n = int(lines[1])
    xyz = np.array([[float(l[20:28]), float(l[28:36]), float(l[36:44])]
                    for l in lines[2:2 + n]])
    return xyz.reshape(-1, BEADS_PER_MOL, 3)


def write_gro(path: Path, coords: np.ndarray, box: float, title: str):
    n_mol = coords.shape[0]
    lines = [title, f"{n_mol * BEADS_PER_MOL:5d}"]
    idx = 0
    for m in range(n_mol):
        for b in range(BEADS_PER_MOL):
            idx += 1
            resid = (m * 2 + RESIDS[b]) % 100000
            x, y, z = coords[m, b]
            lines.append(f"{resid:5d}{'PHE':<5s}{BEAD_NAMES[b]:>5s}{idx % 100000:5d}"
                         f"{x:8.3f}{y:8.3f}{z:8.3f}")
    lines.append(f"{box:10.5f}{box:10.5f}{box:10.5f}")
    path.write_text("\n".join(lines) + "\n")


def write_index(path: Path, n_solute: int, n_total: int):
    def block(ix):
        return "\n".join(" ".join(f"{v:5d}" for v in ix[i:i + 15])
                         for i in range(0, len(ix), 15))
    path.write_text(
        "[ solute ]\n" + block(list(range(1, n_solute + 1))) + "\n\n"
        "[ solvent ]\n" + block(list(range(n_solute + 1, n_total + 1))) + "\n"
    )


def fcc_sphere_sites(n_sites: int, density: float) -> np.ndarray:
    """n_sites FCC lattice points, centred on the origin, clipped to a sphere,
    at the requested number density (sites per nm^3)."""
    a = (4.0 / density) ** (1.0 / 3.0)          # conventional cubic cell side
    basis = np.array([[0, 0, 0], [0, .5, .5], [.5, 0, .5], [.5, .5, 0]]) * a
    reps = int(np.ceil((n_sites / 4.0) ** (1.0 / 3.0))) + 3
    grid = np.array([[i, j, k] for i in range(-reps, reps + 1)
                     for j in range(-reps, reps + 1)
                     for k in range(-reps, reps + 1)], dtype=float) * a
    pts = (grid[:, None, :] + basis[None, :, :]).reshape(-1, 3)
    pts = pts[np.argsort(np.linalg.norm(pts, axis=1))][:n_sites]
    return pts - pts.mean(axis=0)


def build_dispersed(out: Path, n: int, box: float, gmx: str, topol: Path, log: Path):
    dry = out / "conf_dry.gro"
    run([gmx, "insert-molecules", "-ci", out / "FF_cg.pdb", "-nmol", n,
         "-box", f"{box:.4f}", f"{box:.4f}", f"{box:.4f}", "-radius", "0.21",
         "-o", dry], cwd=out, log=log)
    return dry


def _random_rotation(rng: np.random.Generator) -> np.ndarray:
    """Uniform random 3D rotation matrix (Shoemake's quaternion method)."""
    u1, u2, u3 = rng.random(3)
    q = np.array([np.sqrt(1 - u1) * np.sin(2 * np.pi * u2),
                  np.sqrt(1 - u1) * np.cos(2 * np.pi * u2),
                  np.sqrt(u1) * np.sin(2 * np.pi * u3),
                  np.sqrt(u1) * np.cos(2 * np.pi * u3)])
    w, x, y, z = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def build_seeded(out: Path, n: int, box: float, seed_pool: np.ndarray, density: float,
                 min_sep: float = 0.35, n_tries: int = 40, rng_seed: int = 0):
    """Place N real-MD molecules on an FCC sphere, choosing each molecule's
    orientation to avoid hard overlaps.

    Placing the molecules at their as-carved orientations is not enough: two
    neighbouring lattice sites can end up with their rigid phenyl rings pointing
    into one another, leaving a bead pair at ~0.2 nm.  That is deep inside the
    Martini repulsive core (sigma is 0.34-0.47 nm here), and no amount of
    steepest-descent minimisation pulls it apart, because the ring constraints
    stop the molecules rotating.  The result is a LINCS failure on the first
    dozen MD steps.  Choosing, per site, the best of n_tries random orientations
    removes the cause instead of patching the symptom, and keeps the molecules'
    internal conformations exactly as the real trajectory produced them.
    """
    from scipy.spatial import cKDTree

    if n > seed_pool.shape[0]:
        raise ValueError(f"seed pool has {seed_pool.shape[0]} molecules, need {n}")
    mols = seed_pool[:n].copy()
    internal = mols - mols.mean(axis=1, keepdims=True)
    sites = fcc_sphere_sites(n, density)
    rng = np.random.default_rng(rng_seed)

    placed = np.empty((n, BEADS_PER_MOL, 3))
    worst = np.inf
    for i in range(n):
        if i == 0:
            placed[0] = internal[0] + sites[0]
            continue
        tree = cKDTree(placed[:i].reshape(-1, 3))
        best, best_d = None, -1.0
        for _ in range(n_tries):
            cand = internal[i] @ _random_rotation(rng).T + sites[i]
            d = float(tree.query(cand)[0].min())
            if d > best_d:
                best, best_d = cand, d
            if best_d >= min_sep:
                break
        placed[i] = best
        worst = min(worst, best_d)

    coords = placed + box / 2.0
    dry = out / "conf_dry.gro"
    write_gro(dry, coords, box, f"FF seeded aggregate N={n}, rho={density} /nm^3")
    print(f"[build]   seeded N={n}: worst intermolecular bead separation "
          f"{worst:.3f} nm (target >= {min_sep})", flush=True)
    return dry


def build_one(args, ff: str, n: int, start: str, seed_pool: np.ndarray):
    spec = FF_SPEC[ff]
    # Must be absolute: it is also used as the subprocess cwd, so a relative path
    # would make every file argument resolve twice.
    out = (Path(args.out_dir).resolve()) / f"{ff}_{start}_N{n}"
    out.mkdir(parents=True, exist_ok=True)
    log = out / "build.log"
    if (out / "em.gro").exists() and not args.force:
        print(f"[build] skip existing {out}", flush=True)
        return out
    common = ff_input_dir(args.common_dir, ff)
    for name in spec["includes"] + ["water.gro", "FF_cg.pdb"]:
        shutil.copyfile(common / name, out / name)
    shutil.copyfile(ff_input_dir(args.common_dir, "m3") / "em.mdp", out / "em.mdp")

    box = args.box_nm
    topol = out / "topol.top"
    topol.write_text("\n".join(
        [f'#include "{i}"' for i in spec["includes"]]
        + ["", "[ system ]",
           f"FF concentration scan, {spec['label']}, N={n}, {start}, {box:.2f} nm box",
           "", "[ molecules ]", f"{spec['moltype']} {n}", ""]))

    if start == "dispersed":
        dry = build_dispersed(out, n, box, args.gmx, topol, log)
    else:
        dry = build_seeded(out, n, box, seed_pool, args.seed_density)

    solv = out / "conf_solv.gro"
    run([args.gmx, "solvate", "-cp", dry, "-cs", out / "water.gro", "-radius", "0.21",
         "-o", solv, "-p", topol], cwd=out, log=log)
    n_total = int(Path(solv).read_text().splitlines()[1])
    write_index(out / "index.ndx", n * BEADS_PER_MOL, n_total)

    run([args.gmx, "grompp", "-f", "em.mdp", "-c", solv, "-p", topol,
         "-n", "index.ndx", "-o", "em.tpr", "-maxwarn", "5"], cwd=out, log=log)
    mdrun = [args.gmx, "mdrun", "-deffnm", "em", "-ntomp", str(args.ntomp), "-nb", "cpu", "-pin", "off"]
    if not Path(args.gmx).name.endswith("gmx_mpi"):
        mdrun[2:2] = ["-ntmpi", "1"]
    run(mdrun, cwd=out, log=log)
    # c[mM] = N / (N_A * V_litres) * 1000, with V = box_nm^3 * 1e-24 L
    conc = n * 1.0e6 / (6.02214076e2 * box ** 3)
    print(f"[build] {out.name}: {n_total} beads, {n_total - n*BEADS_PER_MOL} water, "
          f"c = {conc:.1f} mM", flush=True)
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--sizes", default="15,30,60,120,200,320,480,660")
    p.add_argument("--box-nm", type=float, default=14.0)
    p.add_argument("--seed-density", type=float, default=1.6,
                   help="molecules per nm^3 for the compact seed")
    p.add_argument("--seed-source", required=True, help=".gro carved by extract_seeds.py")
    p.add_argument("--ffs", default="m3,m21E")
    p.add_argument("--starts", default="dispersed,seeded")
    p.add_argument("--out-dir", default="systems")
    p.add_argument("--common-dir",
                   default="/ds/students/go34rit_ege_baris_acar/Thesis/jax-martini/equilibrium_measurements_2026_08/common")
    p.add_argument("--ntomp", type=int, default=4)
    p.add_argument("--force", action="store_true")
    p.add_argument("--gmx", default="/home/go34rit/programs/gromacs-2025.3/bin/gmx_mpi")
    a = p.parse_args()

    seed_pool = read_gro_mols(Path(a.seed_source))
    print(f"[build] seed pool: {seed_pool.shape[0]} real-MD molecules from {a.seed_source}",
          flush=True)

    for ff in a.ffs.split(","):
        for start in a.starts.split(","):
            for n in [int(s) for s in a.sizes.split(",")]:
                build_one(a, ff, n, start, seed_pool)


if __name__ == "__main__":
    main()
