#!/usr/bin/env python3
"""
analyse_conc.py -- Task B: cluster analysis of the concentration/hysteresis scan.

Per system, per frame:
  largest_cluster_fraction   molecules in the biggest cluster / N   (what was asked for)
  free_monomer_count         molecules in clusters of size 1
  c_free                     free monomers converted to mM         (the thermodynamic one)
  n_clusters                 number of clusters of size >= 2

Clustering is single-linkage at the BEAD level under PBC: two molecules are in
the same cluster if any bead of one is within the cutoff of any bead of the
other.  The cutoff is 6.0 A, which is the value `observables/shape.py` and the
external ADI descriptor already use in this project, so the numbers here are
directly comparable with the optimizer's own extent axis.  A molecule-centre
criterion was tried first and rejected: two FF molecules touching side-chain to
side-chain are in contact while their centres are still ~1.2 nm apart, so a
centre-based cutoff systematically under-counts exactly the contacts that hold
an aggregate together.

Two things are reported that a single tail-average would hide:
  * the full time series, so it is visible whether a run plateaued at all;
  * a plateau test on the second half (least-squares slope and its size relative
    to the mean), because "the seeded and dispersed runs agree" only means
    anything if both have stopped moving.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import MDAnalysis as mda
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

BEADS_PER_MOL = 8


def clusters(bead_pos_A, mol_of_bead, n_mol, box_A, cutoff_A):
    """Single-linkage molecule clustering from BEAD-level contacts under PBC."""
    w = bead_pos_A % box_A
    tree = cKDTree(w, boxsize=box_A)
    pairs = np.asarray(list(tree.query_pairs(cutoff_A)), dtype=int)
    if len(pairs) == 0:
        return np.arange(n_mol), np.ones(n_mol, dtype=int)
    a, b = mol_of_bead[pairs[:, 0]], mol_of_bead[pairs[:, 1]]
    keep = a != b
    a, b = a[keep], b[keep]
    if len(a) == 0:
        return np.arange(n_mol), np.ones(n_mol, dtype=int)
    adj = coo_matrix((np.ones(len(a)), (a, b)), shape=(n_mol, n_mol))
    _, labels = connected_components(adj, directed=False)
    # connected_components labels every node, so bincount already has one entry
    # per cluster and sums to n_mol.
    return labels, np.bincount(labels)


def analyse(system_dir: Path, cutoff_nm: float, deffnm: str, stride: int):
    m = re.match(r"(m3|m21E|m21C)_(dispersed|seeded)_N(\d+)$", system_dir.name)
    if not m:
        raise ValueError(f"cannot parse system name {system_dir.name}")
    ff, start, n_mol = m.group(1), m.group(2), int(m.group(3))

    top = system_dir / f"{deffnm}.gro"
    traj = system_dir / f"{deffnm}.xtc"
    if not (top.exists() and traj.exists()):
        return None
    u = mda.Universe(str(top), str(traj))
    pep = u.select_atoms("name BB or name SC1 or name SC2 or name SC3")
    if pep.n_atoms // BEADS_PER_MOL != n_mol:
        raise ValueError(f"{system_dir.name}: expected {n_mol} molecules, "
                         f"found {pep.n_atoms // BEADS_PER_MOL}")

    cutoff_A = cutoff_nm * 10.0
    mol_of_bead = np.repeat(np.arange(n_mol), BEADS_PER_MOL)
    times, frac, mono, nclu = [], [], [], []
    for ts in u.trajectory[::stride]:
        box = ts.dimensions[:3].astype(float)
        pos = pep.positions.astype(float)
        _, sizes = clusters(pos, mol_of_bead, n_mol, box, cutoff_A)
        times.append(float(ts.time))
        frac.append(float(sizes.max()) / n_mol)
        mono.append(int(np.sum(sizes == 1)))
        nclu.append(int(np.sum(sizes >= 2)))

    times = np.array(times); frac = np.array(frac); mono = np.array(mono)
    vol_L = (u.dimensions[0] / 10.0) ** 3 * 1e-24
    c_free_mM = mono / (6.02214076e23 * vol_L) * 1e3
    box_nm = float(u.dimensions[0]) / 10.0
    conc_mM = n_mol * 1.0e6 / (6.02214076e2 * box_nm ** 3)

    half = len(times) // 2
    def plateau(y):
        if len(y[half:]) < 4:
            return {"slope_per_ns": float("nan"), "rel_drift": float("nan")}
        t = times[half:] / 1000.0
        s = float(np.polyfit(t, y[half:], 1)[0])
        span = t[-1] - t[0]
        mean = float(np.mean(y[half:]))
        return {"slope_per_ns": s,
                "rel_drift": float(abs(s * span) / mean) if mean else float("nan")}

    return {
        "system": system_dir.name, "ff": ff, "start": start,
        "n_molecules": n_mol, "box_nm": box_nm, "concentration_mM": conc_mM,
        "cutoff_nm": cutoff_nm, "n_frames": len(times),
        "t_ns": (times / 1000.0).tolist(),
        "largest_cluster_fraction": frac.tolist(),
        "free_monomers": mono.tolist(),
        "c_free_mM": c_free_mM.tolist(),
        "n_clusters": nclu,
        "tail_mean": {
            "largest_cluster_fraction": float(np.mean(frac[half:])),
            "largest_cluster_fraction_sd": float(np.std(frac[half:])),
            "c_free_mM": float(np.mean(c_free_mM[half:])),
            "c_free_mM_sd": float(np.std(c_free_mM[half:])),
        },
        "plateau": {"largest_cluster_fraction": plateau(frac), "c_free_mM": plateau(c_free_mM)},
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--systems-dir", default="systems")
    p.add_argument("--deffnm", default="prod")
    p.add_argument("--cutoff-nm", type=float, default=0.60,
                   help="bead-level contact cutoff (nm); 0.60 matches observables/shape.py "
                        "and the ADI descriptor, so results are comparable with the optimizer")
    p.add_argument("--stride", type=int, default=2)
    p.add_argument("--out", default="conc_results.json")
    a = p.parse_args()

    results = []
    for d in sorted(Path(a.systems_dir).resolve().iterdir()):
        if not d.is_dir():
            continue
        try:
            r = analyse(d, a.cutoff_nm, a.deffnm, a.stride)
        except Exception as exc:                       # noqa: BLE001
            print(f"[conc] !! {d.name}: {exc}", flush=True)
            continue
        if r is None:
            print(f"[conc] .. {d.name}: no {a.deffnm} trajectory yet", flush=True)
            continue
        results.append(r)
        print(f"[conc] {r['system']:<26} c={r['concentration_mM']:6.1f} mM  "
              f"f_max={r['tail_mean']['largest_cluster_fraction']:.3f}  "
              f"c_free={r['tail_mean']['c_free_mM']:6.2f} mM  "
              f"drift={r['plateau']['largest_cluster_fraction']['rel_drift']:.3f}", flush=True)

    Path(a.out).write_text(json.dumps(results, indent=2) + "\n")
    print(f"[conc] wrote {a.out} ({len(results)} systems)")


if __name__ == "__main__":
    main()
