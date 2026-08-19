#!/usr/bin/env python3
"""
rep_degeneracy.py -- COM-degeneracy diagnostic for the replicated protocol.

Two differences from 03_dimer_free_energy/com_degeneracy.py, both forced by the decision
to match the reference protocol rather than the earlier in-house one:

  1. The biased coordinate here is the MASS-WEIGHTED centroid distance (the
     reference used OpenMM's CustomCentroidBondForce with default weights), not
     the geometric centre. This script therefore reports both, and the offset
     between them is measured rather than assumed.
  2. The reference's observable is the minimum heavy-atom distance. Every
     Martini bead is a heavy-atom group, so the CG counterpart is the minimum
     intermolecular bead distance -- but a bead is ~0.47 nm across, so the two
     are not on the same scale and must not be compared numerically. What IS
     comparable is the SPREAD at fixed centre distance, which is what decides
     whether the coordinate is degenerate.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import MDAnalysis as mda

BEADS_PER_MOL = 8
MASSES = {"m3":   [72., 54., 36., 36., 72., 54., 36., 36.],
          "m21E": [72., 45., 45., 45., 72., 45., 45., 45.],
          "m21C": [72., 45., 45., 45., 72., 45., 45., 45.]}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--windows", required=True)
    p.add_argument("--ff", choices=sorted(MASSES), required=True)
    p.add_argument("--deffnm", default="umb")
    p.add_argument("--skip-ns", type=float, default=2.0)
    p.add_argument("--out", required=True)
    a = p.parse_args()

    m = np.array(MASSES[a.ff][:BEADS_PER_MOL])
    w = m / m.sum()

    dirs = [Path(l.strip()) for l in Path(a.windows).read_text().splitlines() if l.strip()]
    com_m, com_g, mind = [], [], []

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
            shift = np.round((B.mean(axis=0) - A.mean(axis=0)) / box) * box
            B = B - shift
            com_m.append(np.linalg.norm(w @ B - w @ A) / 10.0)
            com_g.append(np.linalg.norm(B.mean(axis=0) - A.mean(axis=0)) / 10.0)
            mind.append(np.min(np.linalg.norm(A[:, None, :] - B[None, :, :], axis=2)) / 10.0)
        print(f"[deg] {d.name}: {len(com_m)} frames cumulative", flush=True)

    com_m = np.array(com_m); com_g = np.array(com_g); mind = np.array(mind)

    edges = np.arange(0.30, 1.80, 0.05)
    idx = np.digitize(com_m, edges) - 1
    rows = []
    for b in range(len(edges) - 1):
        s = idx == b
        if s.sum() < 20:
            continue
        rows.append({"com_mid_nm": float(0.5 * (edges[b] + edges[b + 1])), "n": int(s.sum()),
                     "min_dist_mean_nm": float(mind[s].mean()),
                     "min_dist_sd_nm": float(mind[s].std()),
                     "min_dist_p5_nm": float(np.percentile(mind[s], 5)),
                     "min_dist_p95_nm": float(np.percentile(mind[s], 95))})

    bound = com_m <= 0.90
    out = {
        "force_field": a.ff, "n_frames": int(len(com_m)), "skip_ns": a.skip_ns,
        "centroid_definition": "mass-weighted (matches the reference protocol)",
        "mass_vs_geometric_centre_offset_nm": {
            "mean": float(np.mean(com_m - com_g)),
            "sd": float(np.std(com_m - com_g)),
            "p95_abs": float(np.percentile(np.abs(com_m - com_g), 95)),
        },
        "bins": rows,
        "median_spread_nm": float(np.median([r["min_dist_p95_nm"] - r["min_dist_p5_nm"]
                                             for r in rows])),
        "bound_region_spread_nm": (
            float(np.median([r["min_dist_p95_nm"] - r["min_dist_p5_nm"]
                             for r in rows if r["com_mid_nm"] <= 0.90]))
            if any(r["com_mid_nm"] <= 0.90 for r in rows) else None),
        "bound_region_frames": int(bound.sum()),
    }
    Path(a.out).write_text(json.dumps(out, indent=2) + "\n")
    np.savez_compressed(Path(a.out).with_suffix(".npz"),
                        com_mass=com_m, com_geom=com_g, min_dist=mind)
    off = out["mass_vs_geometric_centre_offset_nm"]
    print(f"[deg] {a.ff}: {len(com_m)} frames; median 5-95 % spread "
          f"{out['median_spread_nm']*1000:.0f} pm "
          f"(bound region {(out['bound_region_spread_nm'] or 0)*1000:.0f} pm)")
    print(f"[deg] mass- vs geometric-centre distance offset: "
          f"{off['mean']*1000:+.1f} +/- {off['sd']*1000:.1f} pm, |p95| {off['p95_abs']*1000:.1f} pm")


if __name__ == "__main__":
    main()
