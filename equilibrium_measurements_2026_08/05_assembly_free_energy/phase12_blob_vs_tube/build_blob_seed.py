#!/usr/bin/env python3
"""
build_blob_seed.py -- geometrically-built spherical N-molecule seed, the
"Blob" competitor referenced in WEEKPLAN-2026-08-03.md SS3 but never built:
"A force field that makes tubes should bind a monomer to the tube at least as
strongly as to the blob. A force field that makes spheres should not."

Unlike carved_aggregate/seed_80.gro (extract_seeds.py -- a real, contiguous
patch cut out of an actual Martini 2.1-E tube trajectory), this seed is built
from nothing but geometry: a single molecule's own internal shape (taken from
seed_80.gro's own molecule 0, so bond lengths/angles are identical to the
tube seed -- only the ARRANGEMENT of molecules differs) is copied, randomly
rotated, and placed at each of the 80 lattice points closest to the centre of
a simple-cubic lattice. Keeping the N points nearest a centre from a regular
lattice is what makes the selection round; it is the same "nearest neighbours
to a centre" logic extract_seeds.py uses on a real trajectory, just applied to
a lattice instead.

Density matched to the tube seed by construction: seed_80.gro's 80 molecules
occupy ~1.4 nm^3/molecule (measured bounding-box volume); the lattice spacing
below (1.12 nm) reproduces that same per-molecule volume, so the two seeds are
matched aggregates by density, not just by molecule count.

Output format is byte-compatible with build_detach.py's --carve argument (same
.gro convention as extract_seeds.py/seed_80.gro) -- everything downstream
(build_detach.py, build_detach_restrained.py, run_detach_pmf.py, chain_C.sh)
runs completely unchanged, just pointed at this file instead.

Usage: python build_blob_seed.py --n-mol 80 --seed 0 --out carved_aggregate/seed_80_blob.gro
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

BEADS_PER_MOL = 8
BEAD_NAMES = ["BB", "SC1", "SC2", "SC3", "BB", "SC1", "SC2", "SC3"]
RESIDS = [1, 1, 1, 1, 2, 2, 2, 2]
LATTICE_SPACING_NM = 1.12  # matched to seed_80.gro's own ~1.4 nm^3/molecule density


def read_gro_mols(path):
    lines = Path(path).read_text().splitlines()
    n = int(lines[1])
    xyz = np.array([[float(l[20:28]), float(l[28:36]), float(l[36:44])] for l in lines[2:2 + n]])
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


def random_rotation(rng):
    """Uniformly random rotation matrix (Shoemake's method via QR of a Gaussian)."""
    a = rng.normal(size=(3, 3))
    q, r = np.linalg.qr(a)
    q = q @ np.diag(np.sign(np.diag(r)))
    if np.linalg.det(q) < 0:
        q[:, 0] *= -1
    return q


def nearest_lattice_points(n_needed, spacing):
    """Simple-cubic lattice, points sorted by distance from the origin, first
    n_needed kept -- the same 'nearest-N-to-a-centre' idea extract_seeds.py
    uses on real trajectory data, applied to a regular lattice instead."""
    # A generous half-extent that comfortably contains n_needed points for any
    # reasonable n (checked below; grows if not).
    half_extent = 2
    while True:
        r = np.arange(-half_extent, half_extent + 1)
        gx, gy, gz = np.meshgrid(r, r, r, indexing="ij")
        pts = np.stack([gx.ravel(), gy.ravel(), gz.ravel()], axis=1).astype(float) * spacing
        d = np.linalg.norm(pts, axis=1)
        if (d.size) >= n_needed * 3:  # generous margin
            break
        half_extent += 1
    order = np.argsort(d)
    return pts[order[:n_needed]]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--template", default="carved_aggregate/seed_80.gro",
                    help="source .gro to take ONE molecule's internal geometry from")
    p.add_argument("--n-mol", type=int, default=80)
    p.add_argument("--spacing", type=float, default=LATTICE_SPACING_NM)
    p.add_argument("--box-nm", type=float, default=14.0)
    p.add_argument("--seed", type=int, default=0, help="RNG seed for molecule orientations, reproducible")
    p.add_argument("--out", required=True)
    a = p.parse_args()

    rng = np.random.default_rng(a.seed)

    mols = read_gro_mols(a.template)
    template = mols[0]
    template = template - template.mean(axis=0)  # centre the single-molecule template at its own COM

    centres = nearest_lattice_points(a.n_mol, a.spacing)
    assert centres.shape[0] == a.n_mol

    placed = np.empty((a.n_mol, BEADS_PER_MOL, 3))
    for i, c in enumerate(centres):
        rot = random_rotation(rng)
        placed[i] = (template @ rot.T) + c

    # Recentre the whole blob in the box, matching build_detach.py's own convention.
    placed = placed - placed.reshape(-1, 3).mean(axis=0) + a.box_nm / 2.0

    extent = placed.reshape(-1, 3).max(axis=0) - placed.reshape(-1, 3).min(axis=0)
    com = placed.mean(axis=1)
    rg = np.sqrt(np.mean(np.sum((com - com.mean(axis=0)) ** 2, axis=1)))
    cov = np.cov((com - com.mean(axis=0)).T)
    evals = np.sort(np.linalg.eigvalsh(cov))
    print(f"[blob] N={a.n_mol}, spacing={a.spacing} nm, bounding-box extent {np.round(extent, 2)} nm, "
          f"Rg={rg:.3f} nm, variance-ratio(longest/shortest)={evals[-1]/evals[0]:.2f}")
    print("[blob] for comparison, the tube-slice seed measured: extent [5.64,5.10,3.88] nm, "
          "Rg=1.91 nm, variance ratio 5.16 (report.pdf Part XVII)")

    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    write_gro(a.out, placed, a.box_nm,
              f"FF blob seed N={a.n_mol}, geometric (simple-cubic core, random orientations, seed={a.seed})")
    print(f"[blob] wrote {a.out}")


if __name__ == "__main__":
    main()
