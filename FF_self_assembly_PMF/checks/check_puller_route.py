#!/usr/bin/env python3
"""check_puller_route.py -- where did the pulled molecule actually go?

WHY THIS EXISTS
---------------
September Campaign 1's two-disc target measures a plain centre-to-centre distance
to the aggregate, and that aggregate's centre sits in the WATER CHANNEL between
the two discs. So one value of r has two geometric solutions: the puller can be
in the channel at that lateral radius, or inside a disc at that height. The
channel route should win by a wide margin, because the other one means displacing
backbone-restrained peptide. "Should" is not "does".

⚑ THIS PROJECT HAS ALREADY LOST A WHOLE MEASUREMENT TO EXACTLY THIS. Phase 11
biased only the z component of a separation and nothing held the molecule
laterally; `check_puller_stays_on_site.py`, run for the first time on finished
windows, showed the puller had slid around the OUTSIDE of the tube and re-docked
onto a different partner in every window. The curve described sliding along a
tube, not leaving a lattice site (important.md Q45).

That check is specific to Phase 11's named-neighbour lattice geometry. This one
asks the question the shape targets need: at each sampled separation, is the
puller in the internal water, in the wall, or in the bulk?

WHAT IT REPORTS, per frame or per window
----------------------------------------
    r            distance from the puller's centre to the centre of the other N-1
    z            its component along the aggregate's own principal axis
    lateral      the component perpendicular to that axis
    peptide      how many peptide beads are within 0.6 nm of any puller bead
    water        how many water beads are within 0.6 nm of any puller bead

The verdict follows from the last two. A puller in an internal water compartment
has water neighbours and few peptide ones; a puller buried in a wall has peptide
neighbours and almost no water.

RUN IT ON THE STEER, BEFORE THE WINDOWS
---------------------------------------
The steered pull is what seeds every window, so its route is the route. Checking
it costs minutes and it happens before the 45 production windows, not after.

Usage:
    python checks/check_puller_route.py --ffdir <shape>_m21E_r --steer steer
    python checks/check_puller_route.py --ffdir <shape>_m21E_r --steer steer_inward
    python checks/check_puller_route.py --ffdir <shape>_m21E_r --windows
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

BEADS_PER_MOL = 8
CONTACT_NM = 0.6


def peptide_bead_count(meta):
    return int(meta["n_mol"]) * BEADS_PER_MOL


def read_meta(ffdir):
    return dict(l.split() for l in (Path(ffdir) / "meta.txt").read_text().splitlines())


def classify(n_pep, n_wat):
    if n_wat == 0 and n_pep > 0:
        return "buried in peptide"
    if n_pep == 0:
        return "free in water"
    if n_wat >= n_pep:
        return "in water, touching peptide"
    return "in peptide, some water"


def frame_report(pos, n_pep_beads, axis):
    """pos: (n_beads, 3) for ONE frame, peptides first, puller = beads 0..7."""
    puller = pos[:BEADS_PER_MOL]
    aggregate = pos[BEADS_PER_MOL:n_pep_beads]
    water = pos[n_pep_beads:]
    c_p = puller.mean(axis=0)
    c_a = aggregate.mean(axis=0)
    d = c_p - c_a
    r = float(np.linalg.norm(d))
    z = float(abs(np.dot(d, axis)))
    lateral = float(np.sqrt(max(r * r - z * z, 0.0)))
    n_pep = int((np.linalg.norm(aggregate[None, :, :] - puller[:, None, :], axis=2)
                 < CONTACT_NM).any(axis=0).sum())
    n_wat = 0
    if len(water):
        n_wat = int((np.linalg.norm(water[None, :, :] - puller[:, None, :], axis=2)
                     < CONTACT_NM).any(axis=0).sum())
    return r, z, lateral, n_pep, n_wat


def principal_axis(aggregate):
    rel = aggregate - aggregate.mean(axis=0)
    evals, evecs = np.linalg.eigh(rel.T @ rel / len(rel))
    # the SMALLEST eigenvalue's direction is the normal of a flat object, which is
    # the axis a two-disc stack is symmetric about
    return evecs[:, 0] / np.linalg.norm(evecs[:, 0])


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ffdir", required=True)
    p.add_argument("--steer", default=None,
                   help="'steer' or 'steer_inward'; reads that stage's trajectory")
    p.add_argument("--windows", action="store_true",
                   help="read each finished window's own umb.gro instead")
    p.add_argument("--stride", type=int, default=20)
    p.add_argument("--json", default=None)
    a = p.parse_args()

    try:
        import MDAnalysis as mda
    except ImportError:
        raise SystemExit("MDAnalysis is required; run this with the project's own python")

    ff = Path(a.ffdir).resolve()
    meta = read_meta(ff)
    n_pep_beads = peptide_bead_count(meta)

    rows = []
    if a.windows:
        wins = sorted(w for w in (ff / "windows").glob("w*p*") if w.is_dir())
        for w in wins:
            gro = w / "umb.gro"
            if not gro.exists():
                continue
            u = mda.Universe(str(gro))
            pos = u.atoms.positions / 10.0        # Angstrom -> nm
            axis = principal_axis(pos[BEADS_PER_MOL:n_pep_beads])
            rows.append((w.name, *frame_report(pos, n_pep_beads, axis)))
    else:
        name = a.steer or "steer"
        st = ff / name
        u = mda.Universe(str(ff / "em.gro"), str(st / f"{name}.xtc"))
        axis = None
        for i, ts in enumerate(u.trajectory):
            if i % a.stride:
                continue
            pos = ts.positions / 10.0
            if axis is None:
                axis = principal_axis(pos[BEADS_PER_MOL:n_pep_beads])
            rows.append((f"t{ts.time:.0f}", *frame_report(pos, n_pep_beads, axis)))

    print(f"  aggregate: {meta['n_mol']} molecules, puller starts at r = {meta['r_start']} nm")
    print(f"  contact radius {CONTACT_NM} nm; z is along the aggregate's own thin axis")
    print(f"  {'frame':>10} {'r':>6} {'z':>6} {'lateral':>8} {'peptide':>8} {'water':>6}  verdict")
    for label, r, z, lat, n_pep, n_wat in rows:
        print(f"  {label:>10} {r:6.2f} {z:6.2f} {lat:8.2f} {n_pep:8d} {n_wat:6d}  "
              f"{classify(n_pep, n_wat)}")

    inner = [row for row in rows if row[1] < 1.2]
    if inner:
        wet = sum(1 for row in inner if row[5] > row[4])
        print(f"\n  of the {len(inner)} sampled points inside r = 1.2 nm, {wet} have more water "
              f"neighbours than peptide ones.")
        print("  ⭐ For the two-disc target that is the whole question: the innermost windows are "
              "meant\n     to sit in the water channel. If they are buried in peptide instead, the "
              "puller went\n     THROUGH a disc rather than in from the rim, and the profile is a "
              "permeation curve\n     through a restrained wall, not an entry curve. Do not train on it.")
    else:
        print("\n  no sampled point reached r = 1.2 nm, so this run says nothing about the "
              "internal\n  compartment. That is expected for the sphere and the vesicle.")

    if a.json:
        Path(a.json).write_text(json.dumps(
            [dict(zip(("frame", "r_nm", "z_nm", "lateral_nm", "peptide_neighbours",
                       "water_neighbours"), row)) for row in rows], indent=1))
        print(f"  wrote {a.json}")


if __name__ == "__main__":
    main()
