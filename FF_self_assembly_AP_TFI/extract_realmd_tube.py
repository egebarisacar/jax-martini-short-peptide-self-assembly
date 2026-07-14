#!/usr/bin/env python3
"""
extract_realmd_tube.py

Extract a slice of n_mol FF molecules from a real-MD tube GRO file.
The tube must already be centred on its principal (long) axis.

Usage:
    python extract_realmd_tube.py \
        --input  <tube.gro>       \
        --output <out_dir>/<name>.gro \
        --n-mol  50               \
        --beads-per-mol 8

The script:
  1. Loads all atoms.
  2. Finds the principal (long) axis via PCA of all bead positions.
  3. Projects each molecule's COM onto that axis.
  4. Sorts molecules by axial position and takes the n_mol central ones.
  5. Writes a .gro with Martini-3-compatible residue / atom naming.
"""
import argparse
import numpy as np
from pathlib import Path


def parse_gro(path):
    """Parse a .gro file; return (title, atom_names, res_names, res_nums, positions, box)."""
    lines = Path(path).read_text().splitlines()
    n_atoms = int(lines[1].strip())
    res_nums, res_names, atom_names, positions = [], [], [], []
    for line in lines[2:2 + n_atoms]:
        res_nums.append(int(line[:5]))
        res_names.append(line[5:10].strip())
        atom_names.append(line[10:15].strip())
        positions.append([float(line[20:28]), float(line[28:36]), float(line[36:44])])
    box = [float(x) for x in lines[2 + n_atoms].split()]
    return (lines[0], np.array(res_nums), res_names, atom_names,
            np.array(positions), box)


def write_gro(path, title, res_nums, res_names, atom_names, positions, box):
    lines = [title, f"{len(positions):5d}"]
    for i, (rn, rname, aname, pos) in enumerate(
            zip(res_nums, res_names, atom_names, positions)):
        lines.append(
            f"{(rn % 100000):5d}{rname:<5s}{aname:>5s}"
            f"{(i + 1) % 100000:5d}{pos[0]:8.3f}{pos[1]:8.3f}{pos[2]:8.3f}"
        )
    bx = f"{box[0]:10.5f}{box[1]:10.5f}{box[2]:10.5f}"
    lines.append(bx)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text("\n".join(lines) + "\n")
    print(f"  Written: {path}")


def main():
    parser = argparse.ArgumentParser(description="Slice n_mol molecules from a real-MD tube GRO")
    parser.add_argument("--input",        required=True,  help="Input GRO of the real tube")
    parser.add_argument("--output",       required=True,  help="Output GRO path")
    parser.add_argument("--n-mol",        type=int, default=50, help="Number of molecules to keep")
    parser.add_argument("--beads-per-mol", type=int, default=8, help="Beads per molecule")
    args = parser.parse_args()

    title, res_nums, res_names, atom_names, pos_nm, box = parse_gro(args.input)
    n_total = len(pos_nm)
    bpm = args.beads_per_mol
    n_mols_in = n_total // bpm
    assert n_mols_in >= args.n_mol, (
        f"Input has only {n_mols_in} molecules but n_mol={args.n_mol}")

    print(f"  Input: {n_mols_in} molecules ({n_total} beads)")

    # molecule COMs
    mol_pos = pos_nm.reshape(n_mols_in, bpm, 3)
    coms = mol_pos.mean(axis=1)           # (n_mols_in, 3)

    # PCA: principal axis of COMs = long axis of tube
    centred = coms - coms.mean(0)
    _, _, Vt = np.linalg.svd(centred, full_matrices=False)
    long_axis = Vt[0]                      # unit vector along tube axis

    # project each COM onto the long axis
    z_proj = centred @ long_axis

    # take n_mol central molecules (symmetric around z=0)
    order = np.argsort(z_proj)
    lo = (n_mols_in - args.n_mol) // 2
    hi = lo + args.n_mol
    keep_mol_idx = order[lo:hi]

    print(f"  Keeping {args.n_mol} central molecules (indices {lo}:{hi} along axis)")

    # gather bead arrays
    keep_beads = np.concatenate([np.arange(i * bpm, (i + 1) * bpm) for i in keep_mol_idx])
    k_pos  = pos_nm[keep_beads]
    k_atom = [atom_names[i] for i in keep_beads]
    k_rnam = [res_names[i]  for i in keep_beads]

    # re-number residues sequentially 1-based
    n_res = args.n_mol * (bpm // 4)       # 2 PHE residues per FF molecule
    beads_per_res = 4
    k_resnum = []
    for mol in range(args.n_mol):
        for b in range(bpm):
            res_within_mol = b // beads_per_res
            k_resnum.append(mol * (bpm // beads_per_res) + res_within_mol + 1)

    # centre the slice in a box with PADDING=1.5nm
    PADDING = 1.5
    k_pos_c = k_pos - k_pos.mean(0)
    r = np.sqrt(k_pos_c[:, 0]**2 + k_pos_c[:, 1]**2)
    r_max = r.max()
    z_abs = np.abs(k_pos_c[:, 2]).max()
    box_xy = 2 * (r_max + PADDING)
    box_z  = 2 * (z_abs  + PADDING)
    k_pos_out = k_pos_c + np.array([box_xy / 2, box_xy / 2, box_z / 2])

    new_title = (f"FF {args.n_mol}-mol real-MD slice from {Path(args.input).name} "
                 f"(central {args.n_mol} of {n_mols_in})")
    out_box = [box_xy, box_xy, box_z]
    write_gro(args.output, new_title,
              k_resnum, [r.replace("Z", "0").replace("X", "") for r in k_rnam],
              k_atom, k_pos_out, out_box)

    # geometry check
    p = k_pos_c
    cov = np.cov(p.T)
    evals = np.sort(np.linalg.eigvalsh(cov))
    ratio = evals[0] / evals[2]
    r_arr = np.sqrt(p[:, 0]**2 + p[:, 1]**2)
    print(f"  Geometry: n={len(p)} beads, r_mean={r_arr.mean():.2f} nm, "
          f"r_std={r_arr.std():.2f} nm, z_span={2*z_abs:.2f} nm")
    print(f"  Eigenvalue ratio: {ratio:.3f}  ({'< 0.30 OK' if ratio < 0.30 else '>= 0.30 WARNING'})")
    print(f"  Box: {box_xy:.3f} x {box_xy:.3f} x {box_z:.3f} nm")


if __name__ == "__main__":
    main()
