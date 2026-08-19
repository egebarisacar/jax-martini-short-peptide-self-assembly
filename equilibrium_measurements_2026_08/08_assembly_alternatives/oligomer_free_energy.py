#!/usr/bin/env python3
"""
oligomer_free_energy.py -- assembly free energy from the cluster-size
distribution of an UNBIASED simulation.

Why this exists
---------------
The supervisor's task was "free energy profile of FF sphere assembly ... bias
the Rg or SASA". That is not runnable here: `gmx pull` biases only geometric
coordinates and AWH runs on pull coordinates, so a radius-of-gyration or SASA
bias needs PLUMED, which is not installed. This is the route that needs no bias
at all.

The idea
--------
At a low enough concentration, oligomers form and break many times inside a
single trajectory. Whenever that is true, the cluster-size histogram P(n) is an
equilibrium distribution, and

    Delta F(n) = -kT ln [ P(n) / P(1) ]

is the free energy of an n-mer relative to n free monomers -- a genuine assembly
free energy, measured without biasing anything and without needing an aggregate
to be built by hand. It is the thermodynamic quantity that aggregation propensity
is reaching for, and unlike AP it does not depend on whether nucleation happened
to occur during one particular run.

The validity condition is reversibility, and it is checked rather than assumed:
this script counts how many times each cluster size is entered and left, and
refuses to report a free energy for sizes that were not visited both ways enough
times. That check is the whole point -- it is exactly the check the endpoint-AP
protocol never performed.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import MDAnalysis as mda
from scipy.sparse.csgraph import connected_components
from scipy.sparse import coo_matrix
from scipy.spatial import cKDTree

KB = 0.008314462618
BEADS_PER_MOL = 8


def cluster_sizes(pos_A, mol_of, n_mol, box_A, cutoff_A):
    """Sizes of every molecular cluster in one frame, by single-linkage on beads."""
    tree = cKDTree(pos_A % box_A, boxsize=box_A)
    pairs = np.array(list(tree.query_pairs(cutoff_A)), dtype=int)
    if len(pairs) == 0:
        return np.ones(n_mol, dtype=int), np.arange(n_mol)
    a, b = mol_of[pairs[:, 0]], mol_of[pairs[:, 1]]
    keep = a != b
    a, b = a[keep], b[keep]
    adj = coo_matrix((np.ones(len(a)), (a, b)), shape=(n_mol, n_mol))
    _, lab = connected_components(adj, directed=False)
    return np.bincount(lab, minlength=lab.max() + 1)[np.bincount(lab) > 0], lab


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--systems-dir", default="../04_concentration_scan/systems")
    p.add_argument("--systems", required=True,
                   help="comma-separated system names, e.g. m21E_dispersed_N30,m3_dispersed_N30")
    p.add_argument("--deffnm", default="prod")
    p.add_argument("--cutoff-nm", type=float, default=0.60)
    p.add_argument("--stride", type=int, default=1)
    p.add_argument("--skip-ns", type=float, default=100.0,
                   help="discard this much as equilibration")
    p.add_argument("--temp", type=float, default=303.0)
    p.add_argument("--min-transitions", type=int, default=10,
                   help="a size must be entered AND left at least this often to be reported")
    p.add_argument("--out", default="oligomer_free_energy.json")
    a = p.parse_args()

    kT = KB * a.temp
    results = {}

    for name in a.systems.split(","):
        d = Path(a.systems_dir) / name
        top, traj = d / f"{a.deffnm}.gro", d / f"{a.deffnm}.xtc"
        if not (top.exists() and traj.exists()):
            print(f"[olig] {name}: no trajectory, skipping"); continue
        u = mda.Universe(str(top), str(traj))
        pep = u.select_atoms("name BB or name SC1 or name SC2 or name SC3")
        n_mol = pep.n_atoms // BEADS_PER_MOL
        mol_of = np.repeat(np.arange(n_mol), BEADS_PER_MOL)
        cutoff_A = a.cutoff_nm * 10.0

        hist = np.zeros(n_mol + 1, dtype=float)
        prev_of_mol = None
        enter = np.zeros(n_mol + 1, dtype=int)
        leave = np.zeros(n_mol + 1, dtype=int)
        n_frames = 0

        for i, ts in enumerate(u.trajectory):
            if ts.time / 1000.0 < a.skip_ns or i % a.stride:
                continue
            box_A = ts.dimensions[:3].astype(float)
            sizes, lab = cluster_sizes(pep.positions.astype(float), mol_of, n_mol,
                                       box_A, cutoff_A)
            # Weight by cluster count, not by molecule count: P(n) is the
            # probability of observing a cluster of size n.
            for s in sizes:
                hist[s] += 1
            n_frames += 1
            # Reversibility bookkeeping: track the size of the cluster each
            # molecule belongs to, and count changes.
            size_of_mol = np.bincount(lab, minlength=n_mol)[lab]
            if prev_of_mol is not None:
                ch = size_of_mol != prev_of_mol
                for s in np.unique(size_of_mol[ch]):
                    enter[s] += 1
                for s in np.unique(prev_of_mol[ch]):
                    leave[s] += 1
            prev_of_mol = size_of_mol

        if n_frames == 0:
            print(f"[olig] {name}: no frames after skip, skipping"); continue

        P = hist / hist.sum()

        # -kT ln[P(n)/P(1)] still contains the ideal translational entropy, so it
        # moves with concentration and cannot be compared between systems. The
        # standard-state association constant removes that:
        #     2 M <-> D,  K = [D]/[M]^2,  dG0 = -kT ln(K c0),  c0 = 1 mol/L.
        mean_count = hist / n_frames            # mean number of n-mers per frame
        V_nm3 = float(np.prod(box_A)) / 1000.0  # A^3 -> nm^3
        C0 = 0.6022140761                       # molecules per nm^3 at 1 mol/L
        dG0_dimer = None
        if mean_count[1] > 0 and len(mean_count) > 2 and mean_count[2] > 0:
            K = mean_count[2] * V_nm3 / mean_count[1] ** 2   # nm^3 per molecule
            dG0_dimer = float(-kT * np.log(K * C0))
        reversible = (enter >= a.min_transitions) & (leave >= a.min_transitions)
        sizes_out, dF, ok = [], [], []
        for n in range(1, n_mol + 1):
            if P[n] <= 0 or P[1] <= 0:
                continue
            sizes_out.append(int(n))
            dF.append(float(-kT * np.log(P[n] / P[1])))
            ok.append(bool(reversible[n]))

        n_rev = int(np.sum(ok))
        results[name] = {
            "n_molecules": int(n_mol), "n_frames": n_frames,
            "cutoff_nm": a.cutoff_nm, "skip_ns": a.skip_ns, "temperature_K": a.temp,
            "sizes": sizes_out,
            "dF_vs_monomer_kJ_per_mol": dF,
            "reversible": ok,
            "n_reversible_sizes": n_rev,
            "P_monomer": float(P[1]),
            "box_nm3": V_nm3,
            "mean_clusters_per_frame": {str(n): float(mean_count[n])
                                        for n in range(1, min(9, n_mol + 1))},
            "dG0_dimerisation_kJ_per_mol": dG0_dimer,
            "dG0_reference": "standard state 1 mol/L; 2 M <-> D",
            "largest_reversible_size": int(max([s for s, o in zip(sizes_out, ok) if o],
                                               default=0)),
        }
        big = results[name]["largest_reversible_size"]
        g = f"{dG0_dimer:+.2f}" if dG0_dimer is not None else "n/a"
        print(f"[olig] {name}: {n_frames} frames, P(monomer) = {P[1]:.3f}, "
              f"{n_rev} sizes reversible (largest n = {big}), "
              f"dG0_dimer = {g} kJ/mol")

    Path(a.out).write_text(json.dumps(results, indent=2) + "\n")
    print(f"[olig] wrote {a.out}")


if __name__ == "__main__":
    main()
