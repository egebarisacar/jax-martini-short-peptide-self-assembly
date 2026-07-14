#!/usr/bin/env python3
"""
build_synthtube.py

Deterministic placement of 50 FF CG monomers on a cylindrical lattice.

Layout:
  N_RINGS rings × N_PER_RING peptides/ring = 50 total.
  Orientation per monomer:
    - BB1–BB2 bond aligned TANGENTIALLY (around the ring circumference, ⊥ to tube axis)
    - SC beads oriented RADIALLY OUTWARD (away from tube axis)
    - COM placed at distance R_COM from tube axis
  Z stacking at Z_STEP nm between rings.

Output: FF_self_assembly_descriptors/targets/ff_synthtube_50/
  ff50_synthtube.gro   — 400 beads, dry, no water
  topol_50.top         — includes FF_cg.itp × 50, no water
  em.mdp               — steepest-descent EM, no constraints override
  FF_cg.itp + martini *.itp copies
"""

import argparse
import numpy as np
from pathlib import Path
import shutil

# Bead indices within one monomer (0-based, 8 beads total)
BB_IDX    = [0, 4]              # atom 1 (BB, res 1), atom 5 (BB, res 2)
SC_IDX    = [1, 2, 3, 5, 6, 7] # SC1/SC2/SC3 of both residues
RING1_IDX = [1, 2, 3]           # SC1/SC2/SC3 of residue 1 (used for aromatic normal)
RING2_IDX = [5, 6, 7]           # SC1/SC2/SC3 of residue 2

# ── Radial-mode parameters ────────────────────────────────────────────────────
N_RINGS     = 10    # rings along tube axis (z)
N_PER_RING  = 5     # peptides per ring; N_RINGS × N_PER_RING must be 50
Z_STEP      = 0.50  # nm, inter-ring spacing (π-stacking distance)
R_COM       = 0.90  # nm, monomer COM distance from tube axis

# ── Axial-mode parameters ─────────────────────────────────────────────────────
N_COL        = 5     # columns around the circumference
N_STACK      = 10    # molecules per column (stacked along z); N_COL × N_STACK must be 50
Z_STEP_AXIAL = 0.47  # nm, inter-molecule z-spacing (CG π-stacking ≈ 0.47 nm)

PADDING     = 1.5   # nm, minimum box padding from outermost bead

# ── Paths ────────────────────────────────────────────────────────────────────
REPO          = Path("/ds/students/go34rit_ege_baris_acar/Thesis/jax-martini")
SCAFFOLD      = REPO / "FF_self_assembly/targets/ff_step3_50_box5"
MONO_GRO      = SCAFFOLD / "ff_monomer.gro"
OUT_DIR       = REPO / "FF_self_assembly_descriptors/targets/ff_synthtube_50"
OUT_DIR_AXIAL = REPO / "FF_self_assembly_descriptors/targets/ff_synthtube_50_axial"

# ── Geometry helpers ─────────────────────────────────────────────────────────

def load_monomer_gro(path):
    """Parse 8-bead monomer .gro; return (res_names, atom_names, positions_nm)."""
    lines = Path(path).read_text().splitlines()
    n = int(lines[1].strip())
    res_names, atom_names, pos = [], [], []
    for line in lines[2:2+n]:
        res_names.append(line[5:10].strip())
        atom_names.append(line[10:15].strip())
        pos.append([float(line[20:28]), float(line[28:36]), float(line[36:44])])
    return res_names, atom_names, np.array(pos)


def _align(v_from, v_to):
    """Rodrigues rotation matrix mapping unit vector v_from → v_to."""
    v_from = v_from / np.linalg.norm(v_from)
    v_to   = v_to   / np.linalg.norm(v_to)
    cross  = np.cross(v_from, v_to)
    s      = np.linalg.norm(cross)
    c      = np.dot(v_from, v_to)
    if s < 1e-8:
        if c > 0:
            return np.eye(3)
        # 180° — rotate around any perpendicular axis
        perp = np.array([1., 0., 0.]) if abs(v_from[0]) < 0.9 else np.array([0., 1., 0.])
        perp -= np.dot(perp, v_from) * v_from
        perp /= np.linalg.norm(perp)
        K = np.array([[0, -perp[2], perp[1]],
                      [perp[2], 0, -perp[0]],
                      [-perp[1], perp[0], 0]])
        return np.eye(3) + 2 * K @ K
    K = np.array([[0, -cross[2], cross[1]],
                  [cross[2], 0, -cross[0]],
                  [-cross[1], cross[0], 0]]) / s
    return np.eye(3) + s * K + (1 - c) * K @ K


def _Rz(theta):
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[c, -s, 0.], [s, c, 0.], [0., 0., 1.]])


def _Ry(theta):
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[c, 0., s], [0., 1., 0.], [-s, 0., c]])


def normalize_monomer(pos, bb_idx, sc_idx):
    """
    Return a canonical monomer frame:
      BB1→BB2 axis  →  +y  (tangential direction at ring angle θ=0)
      BB_COM→SC_COM →  +x  (radially outward at θ=0)
    COM centred at origin.
    """
    pos = pos - pos.mean(axis=0)                        # 1. centre

    v_bb  = pos[bb_idx[1]] - pos[bb_idx[0]]            # BB1→BB2 vector
    R1    = _align(v_bb, np.array([0., 1., 0.]))        # 2. align BB1→BB2 to +y
    pos   = (R1 @ pos.T).T

    # 3. rotate around y so that the BB_COM→SC_COM vector projects onto +x
    bb_com = pos[bb_idx].mean(axis=0)
    sc_com = pos[sc_idx].mean(axis=0)
    radial = sc_com - bb_com
    # project onto xz plane (y is BB axis → irrelevant here)
    angle  = np.arctan2(radial[2], radial[0])           # angle in xz plane
    pos    = (_Ry(-angle) @ pos.T).T                    # rotate around y to bring +x

    # Verify
    bb_com = pos[bb_idx].mean(axis=0)
    sc_com = pos[sc_idx].mean(axis=0)
    assert (sc_com - bb_com)[0] > 0, "SC_COM should have positive x after normalisation"
    return pos


def place_tube(norm_pos, n_rings, n_per_ring, z_step, r_com):
    """
    Place n_rings × n_per_ring copies of norm_pos on a cylinder.
    Returns all_positions array of shape (n_rings*n_per_ring*8, 3).
    """
    all_pos = []
    z_vals  = np.arange(n_rings) * z_step
    z_vals -= z_vals.mean()                             # centre tube at z=0

    for ring_i, z in enumerate(z_vals):
        for j in range(n_per_ring):
            theta  = 2 * np.pi * j / n_per_ring
            rot    = _Rz(theta) @ norm_pos.T           # rotate monomer by θ around z
            transl = np.array([r_com * np.cos(theta),
                               r_com * np.sin(theta),
                               z])
            placed = rot.T + transl
            all_pos.append(placed)

    return np.vstack(all_pos)                           # (400, 3)


def print_geometry_check(all_pos, n_beads=400):
    """Quick TFI-geometry sanity numbers (tube must be centred at origin here)."""
    r = np.sqrt(all_pos[:, 0]**2 + all_pos[:, 1]**2)
    z = all_pos[:, 2]
    z_centred = z - z.mean()

    # eigenvalue ratio estimate (approximate, assumes principal axis = z)
    cov = np.cov(all_pos.T)
    evals = np.sort(np.linalg.eigvalsh(cov))
    ratio = evals[0] / evals[2]

    print(f"  Radial r  : mean={r.mean():.3f} nm  std={r.std():.3f} nm")
    print(f"  z         : range [{z.min():.3f}, {z.max():.3f}] nm")
    print(f"  Eigenvalue ratio λ_min/λ_max = {ratio:.3f}  (need < 0.30)")
    if ratio >= 0.30:
        print("  WARNING: eigenvalue ratio ≥ 0.30 — tube may fail TFI ratio check!")


# ── Axial-stacking helpers ────────────────────────────────────────────────────

def ring_normal(pos, idx):
    """Unit normal of the aromatic triangle defined by three bead positions."""
    a, b, c = pos[idx[0]], pos[idx[1]], pos[idx[2]]
    n = np.cross(b - a, c - a)
    return n / np.linalg.norm(n)


def normalize_monomer_axial(pos):
    """
    Canonical frame for axial π-stacking:
      mean aromatic normal  →  +z   (ring planes ≈ horizontal; successive molecules stack along z)
      SC_COM outward (+x), BB_COM inward (−x) at column θ=0
    SC outward is required: SC inward fills the hollow core (min r ≈ 0.43 nm) and TFI returns 0
    (classifies the structure as a vesicle); SC outward preserves the hollow core → TFI = 1.0.
    COM centred at origin.
    """
    pos = pos - pos.mean(axis=0)

    n1 = ring_normal(pos, RING1_IDX)
    n2 = ring_normal(pos, RING2_IDX)
    if np.dot(n1, n2) < 0:
        n2 = -n2
    n_mean = (n1 + n2) / np.linalg.norm(n1 + n2)

    R1  = _align(n_mean, np.array([0., 0., 1.]))
    pos = (R1 @ pos.T).T

    bb_com      = pos[BB_IDX].mean(axis=0)
    sc_com      = pos[SC_IDX].mean(axis=0)
    outward_xy  = (sc_com - bb_com)[:2]          # SC→BB direction flipped: SC outward
    angle       = np.arctan2(outward_xy[1], outward_xy[0])
    pos         = (_Rz(-angle) @ pos.T).T

    bb_com = pos[BB_IDX].mean(axis=0)
    sc_com = pos[SC_IDX].mean(axis=0)
    assert sc_com[0] > bb_com[0], "SC_COM should be at larger x (outward) after axial normalisation"
    return pos


def place_columns(norm_pos, n_col, n_stack, z_step, r_col):
    """
    Place n_col columns × n_stack molecules each on a cylinder.
    Molecules in the same column share angle θ and are z-stacked → π-stacking runs along the tube axis.
    """
    all_pos = []
    z_vals  = np.arange(n_stack) * z_step
    z_vals -= z_vals.mean()

    for col_k in range(n_col):
        theta  = 2 * np.pi * col_k / n_col
        for z in z_vals:
            rot    = _Rz(theta) @ norm_pos.T
            transl = np.array([r_col * np.cos(theta),
                               r_col * np.sin(theta),
                               z])
            all_pos.append(rot.T + transl)

    return np.vstack(all_pos)   # (n_col*n_stack*8, 3)


def print_axial_check(all_pos, n_col, n_stack):
    """Geometry sanity check for the axial π-stacking tube."""
    beads_per_mol = 8
    mol_pos = all_pos.reshape(n_col * n_stack, beads_per_mol, 3)

    r     = np.sqrt(all_pos[:, 0]**2 + all_pos[:, 1]**2)
    cov   = np.cov(all_pos.T)
    evals = np.sort(np.linalg.eigvalsh(cov))
    ratio = evals[0] / evals[2]

    print(f"  Radial r       : mean={r.mean():.3f}  std={r.std():.3f} nm")
    print(f"  z              : range [{all_pos[:, 2].min():.3f}, {all_pos[:, 2].max():.3f}] nm")
    print(f"  Eigenvalue ratio λ_min/λ_max = {ratio:.3f}  (need < 0.30)")
    if ratio >= 0.30:
        print("  WARNING: eigenvalue ratio ≥ 0.30 — tube may fail TFI ratio check!")

    z_gaps, normal_angles = [], []
    for col_k in range(n_col):
        col_mols = mol_pos[col_k * n_stack:(col_k + 1) * n_stack]
        ar_cen   = [(m[RING1_IDX].mean(0) + m[RING2_IDX].mean(0)) / 2 for m in col_mols]
        z_gaps.extend(abs(ar_cen[i + 1][2] - ar_cen[i][2]) for i in range(n_stack - 1))
        normals = []
        for m in col_mols:
            n1, n2 = ring_normal(m, RING1_IDX), ring_normal(m, RING2_IDX)
            if np.dot(n1, n2) < 0:
                n2 = -n2
            normals.append((n1 + n2) / np.linalg.norm(n1 + n2))
        normal_angles.extend(
            np.degrees(np.arccos(min(1.0, abs(np.dot(normals[i], normals[i + 1])))))
            for i in range(n_stack - 1)
        )

    ring_idx = RING1_IDX + RING2_IDX
    sc_contacts = 0
    for col_k in range(n_col):
        for i in range(n_stack - 1):
            m1    = mol_pos[col_k * n_stack + i][ring_idx]
            m2    = mol_pos[col_k * n_stack + i + 1][ring_idx]
            dists = np.linalg.norm(m1[:, None, :] - m2[None, :, :], axis=2)
            sc_contacts += int((dists < 0.60).sum())

    print(f"  Axial z-gap    : mean={np.mean(z_gaps):.3f}  std={np.std(z_gaps):.4f} nm  (target ≈ 0.47 nm)")
    print(f"  Normal angle   : mean={np.mean(normal_angles):.1f}°  std={np.std(normal_angles):.1f}°  (target < 25°)")
    print(f"  SC–SC contacts < 0.60 nm (axial, same column): {sc_contacts}  (higher = more π-stacked)")


# ── .gro writer ──────────────────────────────────────────────────────────────

def write_gro(path, title, all_pos, box):
    """
    Write GROMACS .gro for 50 FF molecules (100 PHE residues, 400 beads).
    Format: %5d%-5s%5s%5d%8.3f%8.3f%8.3f
    """
    beads_per_mol = 8
    n_mol = len(all_pos) // beads_per_mol
    bead_names = ['BB', 'SC1', 'SC2', 'SC3', 'BB', 'SC1', 'SC2', 'SC3']
    lines = [title, f"{len(all_pos):5d}"]
    atom_idx = 1
    for mol in range(n_mol):
        for b in range(beads_per_mol):
            res_within_mol = b // 4          # 0 or 1
            res_num        = mol * 2 + res_within_mol + 1   # 1-indexed, up to 100
            x, y, z       = all_pos[mol * beads_per_mol + b]
            lines.append(
                f"{res_num % 100000:5d}{'PHE':<5s}{bead_names[b]:>5s}"
                f"{atom_idx % 100000:5d}{x:8.3f}{y:8.3f}{z:8.3f}"
            )
            atom_idx += 1
    bx, by, bz = box
    lines.append(f"{bx:10.5f}{by:10.5f}{bz:10.5f}")
    Path(path).write_text("\n".join(lines) + "\n")
    print(f"  Written: {path}")


# ── topology ─────────────────────────────────────────────────────────────────

def write_topol(path, n_mol=50):
    content = f"""\
#include "martini_v3.0.0.itp"
#include "martini_v3.0.0_ions_v1.itp"
#include "martini_v3.0.0_solvents_v1.itp"
#include "FF_cg.itp"

[ system ]
FF synthetic nanotube, {n_mol} molecules, no water

[ molecules ]
molecule_0 {n_mol}
"""
    Path(path).write_text(content)
    print(f"  Written: {path}")


# ── em.mdp ───────────────────────────────────────────────────────────────────

EM_MDP = """\
; Steepest-descent EM for dry synthetic FF nanotube (no water, no MD)
integrator               = steep
nsteps                   = 10000
emtol                    = 100.0
emstep                   = 0.01

nstlist                  = 20
cutoff-scheme            = Verlet
verlet-buffer-tolerance  = 0.005
pbc                      = xyz
rlist                    = 1.0

coulombtype              = reaction-field
coulomb-modifier         = Potential-shift-Verlet
rcoulomb-switch          = 0
rcoulomb                 = 1.1
epsilon_r                = 15
epsilon-rf               = 0

vdw_type                 = cutoff
vdw-modifier             = Potential-shift-Verlet
rvdw-switch              = 0
rvdw                     = 1.1
DispCorr                 = No

constraints              = none
constraint_algorithm     = Lincs
"""


# ── main ─────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Build synthetic FF nanotube")
    parser.add_argument(
        "--mode", choices=["radial", "axial"], default="radial",
        help="radial: SC beads outward (existing); axial: aromatic normals along z, SC outward (π-stacking)",
    )
    parser.add_argument(
        "--n-mol", type=int, default=50,
        help="Total number of FF molecules. Must be divisible by N_PER_RING (radial) or N_COL (axial).",
    )
    # radial-mode overrides (ignored in axial mode)
    parser.add_argument("--n-per-ring", type=int, default=N_PER_RING,
                        help="Molecules per ring (radial mode). Default: %(default)s")
    parser.add_argument("--r-com", type=float, default=R_COM,
                        help="COM radius from tube axis in nm (radial mode). Default: %(default)s")
    parser.add_argument("--z-step", type=float, default=Z_STEP,
                        help="Inter-ring z-spacing in nm (radial mode). Default: %(default)s")
    parser.add_argument("--out-suffix", type=str, default="",
                        help="Suffix appended to the output directory and GRO filename.")
    args = parser.parse_args()
    n_mol = args.n_mol

    res_names, atom_names, mono_pos = load_monomer_gro(MONO_GRO)
    itp_files = ["FF_cg.itp", "martini_v3.0.0.itp",
                 "martini_v3.0.0_ions_v1.itp", "martini_v3.0.0_solvents_v1.itp"]

    if args.mode == "radial":
        n_per_ring = args.n_per_ring
        r_com      = args.r_com
        z_step     = args.z_step
        suffix     = args.out_suffix

        assert n_mol % n_per_ring == 0, f"n_mol={n_mol} must be divisible by n_per_ring={n_per_ring}"
        n_rings = n_mol // n_per_ring
        out_dir = REPO / f"FF_self_assembly_descriptors/targets/ff_synthtube_{n_mol}{suffix}"
        out_dir.mkdir(parents=True, exist_ok=True)

        print(f"\n=== Building radial FF nanotube ({n_rings}×{n_per_ring}={n_mol} peptides) ===")
        print(f"  R_COM={r_com} nm  Z_STEP={z_step} nm  PADDING={PADDING} nm  suffix={suffix!r}")

        norm_pos = normalize_monomer(mono_pos, BB_IDX, SC_IDX)
        bb_com   = norm_pos[BB_IDX].mean(axis=0)
        sc_com   = norm_pos[SC_IDX].mean(axis=0)
        print(f"\nNormalised monomer (origin centred):")
        print(f"  BB_COM = ({bb_com[0]:.3f}, {bb_com[1]:.3f}, {bb_com[2]:.3f}) nm")
        print(f"  SC_COM = ({sc_com[0]:.3f}, {sc_com[1]:.3f}, {sc_com[2]:.3f}) nm")
        print(f"  SC is {'outward (+x)' if sc_com[0] > bb_com[0] else 'WRONG DIRECTION'}")

        all_pos = place_tube(norm_pos, n_rings, n_per_ring, z_step, r_com)
        print(f"\nPlaced {len(all_pos)} beads ({len(all_pos)//8} peptides):")
        print_geometry_check(all_pos)

        label     = f"ff{n_mol}_synthtube{suffix}"
        gro_name  = f"{label}.gro"
        gro_title = f"FF synthetic nanotube radial ({n_mol} peptides, {n_per_ring}/ring, R={r_com}nm)"

    else:  # axial
        assert n_mol % N_COL == 0, f"n_mol={n_mol} must be divisible by N_COL={N_COL}"
        n_stack = n_mol // N_COL
        out_dir = REPO / f"FF_self_assembly_descriptors/targets/ff_synthtube_{n_mol}_axial"
        out_dir.mkdir(parents=True, exist_ok=True)

        print(f"\n=== Building axial π-stacking FF nanotube ({N_COL} cols × {n_stack} stack = {n_mol} peptides) ===")
        print(f"  R_COM={R_COM} nm  Z_STEP_AXIAL={Z_STEP_AXIAL} nm  PADDING={PADDING} nm")
        print(f"  Aromatic normal → +z (π-stacking along tube axis); SC beads outward (hollow core for TFI)")

        norm_pos = normalize_monomer_axial(mono_pos)
        bb_com   = norm_pos[BB_IDX].mean(axis=0)
        sc_com   = norm_pos[SC_IDX].mean(axis=0)
        print(f"\nNormalised monomer (axial frame):")
        print(f"  BB_COM = ({bb_com[0]:.3f}, {bb_com[1]:.3f}, {bb_com[2]:.3f}) nm  ← inward")
        print(f"  SC_COM = ({sc_com[0]:.3f}, {sc_com[1]:.3f}, {sc_com[2]:.3f}) nm  ← outward")

        all_pos = place_columns(norm_pos, N_COL, n_stack, Z_STEP_AXIAL, R_COM)
        print(f"\nPlaced {len(all_pos)} beads ({len(all_pos)//8} peptides):")
        print_axial_check(all_pos, N_COL, n_stack)

        gro_name  = f"ff{n_mol}_synthtube_axial.gro"
        gro_title = f"FF synthetic nanotube axial pi-stacking ({n_mol} peptides)"

    # ── shared: box, shift, write ─────────────────────────────────────────────
    top_name = f"topol_{n_mol}.top"
    r_max = np.sqrt(all_pos[:, 0]**2 + all_pos[:, 1]**2).max()
    z_abs = np.abs(all_pos[:, 2]).max()
    box_xy = 2 * (r_max + PADDING)
    box_z  = 2 * (z_abs  + PADDING)
    shift  = np.array([box_xy / 2, box_xy / 2, box_z / 2])
    all_pos_shifted = all_pos + shift

    print(f"\nBox: {box_xy:.3f} × {box_xy:.3f} × {box_z:.3f} nm")
    print("\nWriting output files:")

    write_gro(out_dir / gro_name, gro_title, all_pos_shifted, (box_xy, box_xy, box_z))
    write_topol(out_dir / top_name, n_mol=n_mol)
    (out_dir / "em.mdp").write_text(EM_MDP)
    print(f"  Written: {out_dir}/em.mdp")

    for fname in itp_files:
        src = SCAFFOLD / fname
        dst = out_dir / fname
        if src.exists():
            shutil.copyfile(src, dst)
            print(f"  Copied:  {fname}")
        else:
            print(f"  MISSING: {fname} (not in scaffold)")

    print(f"\nDone. Next: run EM from {out_dir}/")
    print(f"  GMX=/home/go34rit/miniconda3/envs/gmx/bin/gmx_mpi")
    print(f"  $GMX grompp -f em.mdp -c {gro_name} -p {top_name} -o em.tpr -maxwarn 5")
    print(f"  mpirun -n 1 $GMX mdrun -v -deffnm em")


if __name__ == "__main__":
    main()
