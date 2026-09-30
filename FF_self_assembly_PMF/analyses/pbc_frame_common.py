#!/usr/bin/env python3
"""pbc_frame_common.py -- periodic-image-aware geometry of one frame, read from a .gro file.

Shared by two tools written 2026-09-23 for the M2.1-E pre-formed-shape campaign
(plan_FF_PMF.md section 35, important.md Q149):

  pbc_fix_frame.py           makes a frame's molecules and aggregates contiguous, for
                             viewing and for a clean simulation start, and proves the
                             result is the same configuration
  compare_start_structure.py checks that a simulation's starting structure is still the
                             aggregate it was built from

It reads .gro and .ndx files directly -- no GROMACS and no MDAnalysis Universe -- so it
opens no trajectory and writes no `.xtc_offsets` lock, and cannot collide with a
trajectory analysis running on the same host.

The shape of an aggregate uses pbc_aware_shape.py's own two functions, imported and not
re-typed: `shape_anisotropy` (this project's asphericity: -1 sphere, 0 disc, +1 rod) and
`unwrap_and_rank` (breadth-first unwrapping over the contact graph, and the percolation
rank: 0 finite, 1 a fibre spanning the box, 2 a sheet, 3 bulk). Importing that module also
imports MDAnalysis, which is harmless here: no Universe is ever built.

Units are nm throughout. Only rectangular boxes are supported, which is every box in this
project; a triclinic .gro box line raises.
"""
from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pbc_aware_shape import shape_anisotropy, unwrap_and_rank  # noqa: E402

CONTACT_NM = 0.60          # pbc_aware_shape.py's CONTACT_CUTOFF_A = 6.0, in nm
MIN_AGGREGATE_MOLECULES = 5


@dataclass
class Frame:
    resnames: list
    names: list
    xyz: np.ndarray        # (n_atoms, 3), nm, exactly as stored in the file
    box: np.ndarray        # (3,), nm
    title: str


def read_gro(path) -> Frame:
    with open(path) as handle:
        lines = handle.readlines()
    n = int(lines[1])
    atoms = lines[2:2 + n]
    resnames = [line[5:10].strip() for line in atoms]
    names = [line[10:15].strip() for line in atoms]
    xyz = np.array([[float(line[20:28]), float(line[28:36]), float(line[36:44])] for line in atoms])
    box_fields = [float(v) for v in lines[2 + n].split()]
    if len(box_fields) == 9 and any(abs(v) > 0 for v in box_fields[3:]):
        raise ValueError(f"{path}: triclinic box, not supported")
    return Frame(resnames, names, xyz, np.array(box_fields[:3]), lines[0].rstrip("\n"))


def read_ndx(path) -> dict:
    """{group name: 0-based atom indices}, in file order (dict order = GROMACS group number)."""
    groups, current = {}, None
    for line in Path(path).read_text().splitlines():
        line = line.strip()
        if line.startswith("["):
            current = line.strip("[] ").strip()
            groups[current] = []
        elif line and current is not None:
            groups[current].extend(int(v) - 1 for v in line.split())
    return {k: np.array(v, dtype=int) for k, v in groups.items()}


def molecule_atoms(group_atoms, beads_per_molecule):
    """Consecutive blocks of `beads_per_molecule` atoms, as (n_molecules, beads) indices."""
    if len(group_atoms) % beads_per_molecule:
        raise ValueError(f"{len(group_atoms)} atoms is not a whole number of "
                         f"{beads_per_molecule}-bead molecules")
    blocks = group_atoms.reshape(-1, beads_per_molecule)
    if not np.all(np.diff(blocks, axis=1) == 1):
        raise ValueError("molecules are not consecutive atoms")
    return blocks


def min_image(d, box):
    return d - box * np.round(d / box)


def wrap(x, box):
    w = np.mod(x, box)
    return np.where(w >= box, w - box, w)       # np.mod can return exactly `box`


def molecule_spans(beads):
    """Largest bead-bead distance inside each molecule, in the coordinates as stored.

    A molecule split across a box face shows a span of about one box length."""
    diff = beads[:, :, None, :] - beads[:, None, :, :]
    return np.sqrt((diff ** 2).sum(-1)).reshape(len(beads), -1).max(axis=1)


def components(n, edges):
    parent = np.arange(n)

    def find(a):
        root = a
        while parent[root] != root:
            root = parent[root]
        while parent[a] != root:
            parent[a], a = root, parent[a]
        return root

    for a, b in edges:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb
    groups = {}
    for i in range(n):
        groups.setdefault(find(i), []).append(i)
    return sorted(groups.values(), key=len, reverse=True)


def bead_pairs(beads_flat, box=None, cut=CONTACT_NM):
    """Bead index pairs within `cut`: with periodic images if `box` is given, else as stored."""
    if box is None:
        return cKDTree(beads_flat).query_pairs(cut, output_type="ndarray")
    return cKDTree(wrap(beads_flat, box), boxsize=box).query_pairs(cut, output_type="ndarray")


def molecule_edges(pairs, beads_per_molecule):
    mi, mj = pairs[:, 0] // beads_per_molecule, pairs[:, 1] // beads_per_molecule
    keep = mi != mj
    lo, hi = np.minimum(mi[keep], mj[keep]), np.maximum(mi[keep], mj[keep])
    return set(zip(lo.tolist(), hi.tolist()))


def aggregates(beads, box, cut=CONTACT_NM, min_molecules=MIN_AGGREGATE_MOLECULES):
    """Aggregates with periodic images handled.

    beads: (n_molecules, beads_per_molecule, 3). Two molecules are in contact when any two
    of their beads are within `cut`. Returns (aggregates, molecule contact set, bead pairs),
    aggregates as lists of molecule indices, largest first, only those >= min_molecules.
    """
    n_mol, bpm, _ = beads.shape
    pairs = bead_pairs(beads.reshape(-1, 3), box, cut)
    edges = molecule_edges(pairs, bpm)
    comps = components(n_mol, edges)
    return [c for c in comps if len(c) >= min_molecules], edges, pairs


def pieces_as_drawn(flat, bead_members, raw_pairs):
    """How many separate pieces these beads form in the coordinates as stored.

    Counted over BEADS, not molecules: two beads join when they are within the contact
    distance as stored, with no periodic image. A whole molecule's bonded beads are always
    joined (every bond is shorter than 0.6 nm), while a molecule split by a box face falls
    into two pieces -- which is what a viewer shows. A molecule-level count would let a
    split molecule bridge the two halves and report one piece."""
    where = np.full(len(flat), -1)
    where[bead_members] = np.arange(len(bead_members))
    a, b = where[raw_pairs[:, 0]], where[raw_pairs[:, 1]]
    keep = (a >= 0) & (b >= 0)
    return len(components(len(bead_members), zip(a[keep].tolist(), b[keep].tolist())))


def aggregate_report(beads, box, cut=CONTACT_NM, min_molecules=MIN_AGGREGATE_MOLECULES):
    """Per aggregate: size, pieces as drawn without images, percolation rank and shape."""
    n_mol, bpm, _ = beads.shape
    flat = beads.reshape(-1, 3)
    aggs, edges, pairs = aggregates(beads, box, cut, min_molecules)
    raw_pairs = bead_pairs(flat, None, cut)
    out = []
    for mols in aggs:
        bead_members = np.concatenate([np.arange(m * bpm, (m + 1) * bpm) for m in sorted(mols)])
        pieces = pieces_as_drawn(flat, bead_members, raw_pairs)
        unwrapped, rank = unwrap_and_rank(flat, bead_members, pairs, box)
        asph, ratio, rg = shape_anisotropy(unwrapped)
        eig = np.sort(np.linalg.eigvalsh(np.cov((unwrapped - unwrapped.mean(0)).T, bias=True)))[::-1]
        out.append({
            "molecules": sorted(int(m) for m in mols),
            "n_molecules": len(mols),
            "pieces_as_drawn": int(pieces),
            "percolation_rank": int(rank),
            "asphericity": float(asph),
            "eigenvalue_ratio": float(ratio),
            "radius_of_gyration_nm": float(rg),
            "gyration_eigenvalues_nm2": [float(e) for e in eig],
            "extent_nm": [float(v) for v in (unwrapped.max(0) - unwrapped.min(0))],
        })
    loose = n_mol - sum(a["n_molecules"] for a in out)
    return out, loose, edges


def same_configuration(raw_xyz, fixed_xyz, box):
    """Is `fixed` equal to `raw` up to one translation plus whole box vectors per atom?

    Returns (translation, worst residual nm, atoms moved by >= 1 box). The translation is
    the circular mean of the displacement per axis, so it is found even when most atoms
    were also shifted by a box vector."""
    d = fixed_xyz - raw_xyz
    angle = 2 * np.pi * d / box
    translation = np.angle(np.exp(1j * angle).mean(axis=0)) * box / (2 * np.pi)
    n = (d - translation) / box
    residual = np.abs(n - np.round(n)) * box
    moved = int((np.abs(np.round(n)) > 0).any(axis=1).sum())
    return translation, float(residual.max()), moved
