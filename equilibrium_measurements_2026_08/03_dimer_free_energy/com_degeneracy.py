#!/usr/bin/env python3
"""
com_degeneracy.py -- is the COM distance a degenerate reaction coordinate?

FF is anisotropic: it is roughly 1 nm long, so two molecules whose centres are a
fixed distance apart can be side-on, end-on, or anything between, with very
different closest approaches. A 1D potential of mean force along the centre
distance averages over all of that, and any barrier BETWEEN binding modes is
orthogonal to the coordinate and therefore invisible.

The diagnostic is the one used in the atomistic reference calculation: plot the
MINIMUM intermolecular atom (here bead) distance against the centre distance. If
the minimum distance is a tight function of the centre distance, the coordinate
is faithful; if it has a wide spread at fixed centre distance, the coordinate is
degenerate and the PMF should be read with that in mind.

Run over every umbrella window of one force field, which together tile the whole
coordinate range.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import MDAnalysis as mda

BEADS_PER_MOL = 8
# 1/m weights reproduce the geometric centre the pull code biased (see
# run_dimer_pmf.py): Martini 3 is 72/54/36/36 per residue, Martini 2.1 is
# 72/45/45/45, so a mass-weighted centre would not be the biased coordinate.
MASSES = {"m3": [72., 54., 36., 36., 72., 54., 36., 36.],
          "m21E": [72., 45., 45., 45., 72., 45., 45., 45.]}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--windows", required=True, help="file with one window dir per line")
    p.add_argument("--ff", choices=sorted(MASSES), required=True)
    p.add_argument("--deffnm", default="umb")
    p.add_argument("--skip-ns", type=float, default=20.0, help="discard this much of each window")
    p.add_argument("--out", required=True)
    a = p.parse_args()

    dirs = [Path(l.strip()) for l in Path(a.windows).read_text().splitlines() if l.strip()]
    com_all, mind_all = [], []

    for d in dirs:
        top, traj = d / f"{a.deffnm}.gro", d / f"{a.deffnm}.xtc"
        if not (top.exists() and traj.exists()):
            print(f"[deg] skip {d.name}: no trajectory", flush=True)
            continue
        u = mda.Universe(str(top), str(traj))
        pep = u.select_atoms("name BB or name SC1 or name SC2 or name SC3")
        if pep.n_atoms != 2 * BEADS_PER_MOL:
            raise ValueError(f"{d}: expected 16 peptide beads, found {pep.n_atoms}")
        for ts in u.trajectory:
            if ts.time / 1000.0 < a.skip_ns:
                continue
            box = ts.dimensions[:3].astype(float)
            pos = pep.positions.astype(float)
            A, B = pos[:BEADS_PER_MOL], pos[BEADS_PER_MOL:]
            # Bring B into A's minimum image before any geometry is computed.
            shift = np.round((B.mean(axis=0) - A.mean(axis=0)) / box) * box
            B = B - shift
            com = np.linalg.norm(B.mean(axis=0) - A.mean(axis=0)) / 10.0
            mind = np.min(np.linalg.norm(A[:, None, :] - B[None, :, :], axis=2)) / 10.0
            com_all.append(com)
            mind_all.append(mind)
        print(f"[deg] {d.name}: {len(com_all)} frames cumulative", flush=True)

    com = np.array(com_all)
    mind = np.array(mind_all)

    # Spread of the minimum distance at fixed centre distance = the degeneracy.
    edges = np.arange(0.30, 2.25, 0.05)
    idx = np.digitize(com, edges) - 1
    rows = []
    for b in range(len(edges) - 1):
        m = idx == b
        if m.sum() < 20:
            continue
        rows.append({"com_lo_nm": float(edges[b]), "com_hi_nm": float(edges[b + 1]),
                     "com_mid_nm": float(0.5 * (edges[b] + edges[b + 1])),
                     "n": int(m.sum()),
                     "min_dist_mean_nm": float(mind[m].mean()),
                     "min_dist_sd_nm": float(mind[m].std()),
                     "min_dist_p5_nm": float(np.percentile(mind[m], 5)),
                     "min_dist_p95_nm": float(np.percentile(mind[m], 95))})

    out = {"force_field": a.ff, "n_frames": int(len(com)), "skip_ns": a.skip_ns,
           "bins": rows,
           "median_spread_nm": float(np.median([r["min_dist_p95_nm"] - r["min_dist_p5_nm"]
                                                for r in rows]))}
    Path(a.out).write_text(json.dumps(out, indent=2) + "\n")
    np.savez_compressed(Path(a.out).with_suffix(".npz"), com=com, min_dist=mind)
    print(f"[deg] {a.ff}: {len(com)} frames, median 5-95 % spread of the minimum "
          f"bead distance at fixed centre distance = {out['median_spread_nm']*1000:.0f} pm")
    print(f"[deg] wrote {a.out}")


if __name__ == "__main__":
    main()
