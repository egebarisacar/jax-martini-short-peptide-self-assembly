#!/usr/bin/env python3
"""
extract_seeds.py -- carve compact N-molecule aggregate seeds out of a real
Martini 2.1-E production trajectory.

Rationale (WEEKPLAN SS3.3, HANDOFF SS7.2): the concentration scan needs, at each
concentration, a preformed aggregate to start from as well as a dispersed start.
Building that aggregate geometrically would bake in an assumed morphology; taking
it from a trajectory that actually formed one does not.  Both force fields give FF
eight beads with identical names and connectivity, so the same carved coordinates
serve as the seed for Martini 2.1 and Martini 3 alike -- only the topology is
swapped.

PBC handling: the source tube can wrap the periodic box, so molecules are never
compared by raw coordinate.  A reference molecule near the centre of the largest
cluster is chosen, every other molecule's centre is brought into that molecule's
minimum image, and the N nearest are kept.  The result is contiguous by
construction, whatever the source frame's wrapping.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import MDAnalysis as mda
from scipy.sparse.csgraph import connected_components
from scipy.sparse import coo_matrix
from scipy.spatial import cKDTree

BEADS_PER_MOL = 8
BEAD_NAMES = ["BB", "SC1", "SC2", "SC3", "BB", "SC1", "SC2", "SC3"]
RESIDS = [1, 1, 1, 1, 2, 2, 2, 2]


def minimum_image(delta: np.ndarray, box: np.ndarray) -> np.ndarray:
    return delta - box * np.round(delta / box)


def largest_cluster(mol_centres: np.ndarray, box: np.ndarray, cutoff: float):
    """Single-linkage connected components on molecule centres under PBC."""
    # Replicate-free neighbour search: use a KD-tree on wrapped coords with
    # boxsize, which cKDTree supports for orthorhombic periodic boxes.
    wrapped = mol_centres - box * np.floor(mol_centres / box)
    tree = cKDTree(wrapped, boxsize=box)
    pairs = np.asarray(list(tree.query_pairs(cutoff)), dtype=int)
    n = len(mol_centres)
    if len(pairs) == 0:
        return np.arange(n), np.zeros(n, dtype=int)
    adj = coo_matrix(
        (np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(n, n)
    )
    n_comp, labels = connected_components(adj, directed=False)
    sizes = np.bincount(labels)
    return np.where(labels == np.argmax(sizes))[0], labels


def write_gro(path: Path, coords: np.ndarray, box: float, title: str):
    """coords: (n_mol, 8, 3) in nm."""
    n_mol = coords.shape[0]
    lines = [title, f"{n_mol * BEADS_PER_MOL:5d}"]
    idx = 0
    for m in range(n_mol):
        for b in range(BEADS_PER_MOL):
            idx += 1
            resid = (m * 2 + RESIDS[b]) % 100000
            x, y, z = coords[m, b]
            lines.append(
                f"{resid:5d}{'PHE':<5s}{BEAD_NAMES[b]:>5s}{idx % 100000:5d}"
                f"{x:8.3f}{y:8.3f}{z:8.3f}"
            )
    lines.append(f"{box:10.5f}{box:10.5f}{box:10.5f}")
    path.write_text("\n".join(lines) + "\n")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--structure", required=True)
    p.add_argument("--trajectory", default=None)
    p.add_argument("--frame", type=int, default=-1)
    p.add_argument("--peptide-sel", default="name BB or name SC1 or name SC2 or name SC3")
    p.add_argument("--cluster-cutoff", type=float, default=8.0,
                   help="Angstrom, on molecule centres (looser than the 6 A bead cutoff)")
    p.add_argument("--sizes", default="20,40,80,150,300,500,800,1200")
    p.add_argument("--box-nm", type=float, default=12.0)
    p.add_argument("--out-dir", required=True)
    a = p.parse_args()

    u = mda.Universe(a.structure, a.trajectory) if a.trajectory else mda.Universe(a.structure)
    u.trajectory[a.frame]
    pep = u.select_atoms(a.peptide_sel)
    n_atoms = pep.n_atoms
    if n_atoms % BEADS_PER_MOL:
        raise ValueError(f"{n_atoms} peptide beads is not a multiple of {BEADS_PER_MOL}")
    n_mol = n_atoms // BEADS_PER_MOL
    box = u.dimensions[:3].astype(float)                       # Angstrom
    pos = pep.positions.astype(float).reshape(n_mol, BEADS_PER_MOL, 3)
    print(f"[seeds] {n_mol} molecules, box {box/10.0} nm, frame {u.trajectory.frame}", flush=True)

    # Make each molecule whole about its own first bead, then take its centre.
    ref_bead = pos[:, 0:1, :]
    pos_whole = ref_bead + minimum_image(pos - ref_bead, box)
    centres = pos_whole.mean(axis=1)

    members, labels = largest_cluster(centres, box, a.cluster_cutoff)
    sizes = np.bincount(labels)
    print(f"[seeds] largest cluster: {len(members)}/{n_mol} molecules "
          f"(cluster size histogram top 5: {sorted(sizes, reverse=True)[:5]})", flush=True)

    # Reference = the cluster member closest to the cluster's own minimum-image centroid.
    anchor = centres[members[0]]
    rel = minimum_image(centres[members] - anchor, box)
    centroid = anchor + rel.mean(axis=0)
    d_to_centroid = np.linalg.norm(minimum_image(centres[members] - centroid, box), axis=1)
    ref_mol = members[int(np.argmin(d_to_centroid))]
    ref_c = centres[ref_mol]
    print(f"[seeds] reference molecule {ref_mol}", flush=True)

    # Unwrap EVERY molecule into the reference's minimum image, then rank by distance.
    shift = minimum_image(centres - ref_c, box)
    dist = np.linalg.norm(shift, axis=1)
    order = np.argsort(dist)

    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    box_nm = a.box_nm
    report = []
    for n in [int(s) for s in a.sizes.split(",")]:
        if n > n_mol:
            print(f"[seeds] skip N={n}: only {n_mol} molecules available", flush=True)
            continue
        keep = order[:n]
        # Rebuild each kept molecule around the reference image and centre the set.
        mol_shift = minimum_image(centres[keep] - ref_c, box)
        coords = pos_whole[keep] - centres[keep][:, None, :] + (ref_c + mol_shift)[:, None, :]
        coords = coords - coords.reshape(-1, 3).mean(axis=0)      # centre on origin
        extent = coords.reshape(-1, 3).max(axis=0) - coords.reshape(-1, 3).min(axis=0)
        coords = coords / 10.0 + box_nm / 2.0                     # -> nm, centre of box
        fits = bool((extent / 10.0 < box_nm - 2.0).all())
        write_gro(out / f"seed_{n}.gro", coords, box_nm,
                  f"FF seed N={n} carved from real MD, {box_nm:.1f} nm box")
        report.append((n, extent / 10.0, fits))
        print(f"[seeds] N={n:5d}  extent {extent[0]/10:5.2f} x {extent[1]/10:5.2f} x "
              f"{extent[2]/10:5.2f} nm   fits {box_nm} nm box with >=1 nm margin: {fits}",
              flush=True)

    bad = [r for r in report if not r[2]]
    if bad:
        print(f"[seeds] WARNING: {len(bad)} seed(s) do not fit the requested box: "
              f"{[r[0] for r in bad]}", flush=True)


if __name__ == "__main__":
    main()
