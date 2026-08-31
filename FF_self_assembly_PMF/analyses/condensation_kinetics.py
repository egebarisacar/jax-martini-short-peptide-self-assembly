#!/usr/bin/env python3
"""condensation_kinetics.py -- how fast a dispersed box condenses, periodic images handled.

WHY THIS EXISTS (important.md Q66.7/Q66.12, report.pdf Part XXXI, and Q79.1).
Part XXXI of `reports/session_2026_08_13/report.pdf` compares how quickly each force
field pulls 800 dispersed diphenylalanine molecules into one cluster. Two things about
that table needed fixing:

  1. Its Martini 2.1-E and Martini 2.1-C rows were unusable, because those two panel
     runs started 99.5-99.6 % pre-clustered (Q68.4). Both were rebuilt from a genuinely
     dispersed structure on 2026-08-21 (Q78), so a matched-condition comparison exists
     for the first time.
  2. The original numbers were computed on the stored coordinates, with no minimum-image
     treatment -- the same fault Q79.1 found across the whole shape pipeline. An
     aggregate crossing a periodic boundary is counted as several, so the largest-cluster
     fraction is under-reported and every threshold time is reached too late.

WHAT THIS SCRIPT DOES. For each frame it builds the intermolecular contact graph at a
0.65 nm bead cutoff -- the same cutoff `analyses/contact_share_analysis.py` already uses
-- with minimum-image distances, then reports:

  largest cluster fraction   the biggest connected component, as a fraction of molecules
  t25 / t50 / t90            the first time that fraction reaches 0.25, 0.50, 0.90
  contacts per molecule      intermolecular bead-pair contacts divided by molecule count

The contacts-per-molecule figure reproduces `contact_share_analysis.py`'s own last-frame
total divided by the molecule count exactly, which is the cross-check that the contact
definition here matches the one used everywhere else in this project.

USAGE
    python analyses/condensation_kinetics.py --topology md.tpr --trajectory md.xtc \\
        --label phase13f [--stride 1] [--json out.json] [--with-series]

`--with-series` keeps the per-frame time series in the written JSON, which is what the
report's own figure script reads. It is never printed to the terminal either way.

NOTE ON TOPOLOGY. A `.tpr` carries bond information, so molecules are found as bonded
fragments. MDAnalysis cannot parse the TPR version some of this project's older GROMACS
builds wrote (important.md Q21); pass the `.gro` in that case and the script falls back to
grouping eight consecutive beads per molecule, which is how every diphenylalanine topology
in this project is ordered.
"""
from __future__ import annotations

import argparse
import json
import sys
import warnings

import numpy as np

warnings.filterwarnings("ignore")

import MDAnalysis as mda  # noqa: E402
from MDAnalysis.lib.distances import self_capped_distance  # noqa: E402
from scipy.sparse import coo_matrix  # noqa: E402
from scipy.sparse.csgraph import connected_components  # noqa: E402

# Matches contact_share_analysis.py's own cutoff, so the two are directly comparable.
CONTACT_CUTOFF_A = 6.5
DEFAULT_SELECTION = "name BB or name SC1 or name SC2 or name SC3"
BEADS_PER_MOLECULE = 8


def molecule_index(atomgroup, label):
    """Map each selected bead to its molecule, from bonds where they exist."""
    try:
        fragments = atomgroup.fragments
        position_of = {a: i for i, a in enumerate(atomgroup.indices)}
        molidx = np.empty(atomgroup.n_atoms, dtype=np.int64)
        for m, fragment in enumerate(fragments):
            for a in fragment.indices:
                molidx[position_of[a]] = m
        return molidx, len(fragments)
    except Exception:
        n = atomgroup.n_atoms
        if n % BEADS_PER_MOLECULE:
            raise SystemExit(
                f"{label}: {n} selected beads is not a multiple of "
                f"{BEADS_PER_MOLECULE}, so the fallback grouping cannot be trusted"
            )
        print(
            f"# {label}: topology carries no bonds, grouping "
            f"{BEADS_PER_MOLECULE} consecutive beads per molecule",
            file=sys.stderr,
        )
        return np.arange(n) // BEADS_PER_MOLECULE, n // BEADS_PER_MOLECULE


def run(topology, trajectory, label, selection=DEFAULT_SELECTION, stride=1):
    universe = mda.Universe(topology, trajectory)
    beads = universe.select_atoms(selection)
    molidx, n_mol = molecule_index(beads, label)

    times, fractions, contacts = [], [], []
    for ts in universe.trajectory[::stride]:
        pairs = self_capped_distance(
            beads.positions, CONTACT_CUTOFF_A, box=ts.dimensions,
            return_distances=False,
        )
        a, b = molidx[pairs[:, 0]], molidx[pairs[:, 1]]
        intermolecular = a != b
        a, b = a[intermolecular], b[intermolecular]
        contacts.append(len(a))
        times.append(ts.time / 1000.0)
        if len(a) == 0:
            fractions.append(1.0 / n_mol)
            continue
        graph = coo_matrix((np.ones(len(a)), (a, b)), shape=(n_mol, n_mol))
        _, labels = connected_components(graph, directed=False)
        fractions.append(np.bincount(labels).max() / n_mol)

    times = np.asarray(times)
    fractions = np.asarray(fractions)
    contacts = np.asarray(contacts, dtype=float)

    def first_time_at(threshold):
        i = int(np.argmax(fractions >= threshold))
        return float(times[i]) if fractions[i] >= threshold else None

    series = {"time_ns": times.tolist(),
              "largest_cluster_fraction": fractions.tolist(),
              "contacts_per_molecule": (contacts / n_mol).tolist()}

    return {
        "label": label,
        "topology": str(topology),
        "trajectory": str(trajectory),
        "selection": selection,
        "contact_cutoff_nm": CONTACT_CUTOFF_A / 10.0,
        "minimum_image": True,
        "n_molecules": n_mol,
        "n_beads": int(beads.n_atoms),
        "n_frames": len(times),
        "stride": stride,
        "span_ns": float(times[-1]),
        "largest_cluster_fraction_frame0": float(fractions[0]),
        "largest_cluster_fraction_final": float(fractions[-1]),
        "largest_cluster_fraction_peak": float(fractions.max()),
        "t25_ns": first_time_at(0.25),
        "t50_ns": first_time_at(0.50),
        "t90_ns": first_time_at(0.90),
        "contacts_per_molecule_last_frame": float(contacts[-1] / n_mol),
        "contacts_per_molecule_last5_mean": float(contacts[-5:].mean() / n_mol),
        "series": series,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("-t", "--topology", required=True)
    ap.add_argument("-x", "--trajectory", required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--selection", default=DEFAULT_SELECTION)
    ap.add_argument("--stride", type=int, default=1)
    ap.add_argument("--json", default=None, help="also write the result here")
    ap.add_argument("--with-series", action="store_true",
                    help="keep the per-frame time series in the JSON output")
    args = ap.parse_args()

    result = run(args.topology, args.trajectory, args.label,
                 args.selection, args.stride)
    if not args.with_series:
        result.pop("series", None)
    if args.json:
        with open(args.json, "w") as fh:
            fh.write(json.dumps(result, indent=2) + "\n")
    # The per-frame series is for plotting, not for reading, so it never goes
    # to the terminal even when it is written to the file.
    summary = {k: v for k, v in result.items() if k != "series"}
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
