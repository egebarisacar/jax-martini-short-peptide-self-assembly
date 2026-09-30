#!/usr/bin/env python3
"""k_scan_measure.py -- criterion 3 of September Campaign 1's restraint screen,
plus the umbrella quality-control check that belongs with it.

WHAT THIS MEASURES, AND WHAT IT DELIBERATELY DOES NOT
------------------------------------------------------
The screen has three pre-registered criteria, in this order:

  1. the internal water compartment still holds water at or above half bulk density
  2. the leaflet structure survives: two backbone maxima flanking a ring maximum
  3. backbone root-mean-square deviation under about 2 A

⚑ THIS FILE DOES CRITERION 3 ONLY. Criteria 1 and 2 are radial-profile questions and
`analyses/aggregate_architecture.py` already answers them, with the periodic-image
verification this project requires before any hollowness number is quoted. Duplicating
that here would be a second implementation of a measurement that has already been
validated, which is exactly the pattern CLAUDE.md warns about.

⚑ AND CRITERION 3 IS THE WEAKEST OF THE THREE. A k that fails 1 or 2 is rejected however
good its deviation is. For the solid sphere, criterion 3 is the ONLY one that applies --
a solid ball has no internal water compartment and is not a bilayer -- so the sphere arm
is the protocol control, not the experiment.

WHAT IS COMPARED AGAINST WHAT
------------------------------
The position restraint pulls each backbone bead toward its coordinate in the structure
passed to `grompp -r`, which for the production run is `eq.gro`. So the deviation is
measured against `eq.gro` and not against the first production frame: eq.gro is what the
restraint actually holds the aggregate to.

⚑ THE PULLED MOLECULE IS EXCLUDED. It is molecule 1, the first 8 beads, and it is the
bias mechanism rather than part of the restrained structure being measured. The
predecessor scan made the same exclusion for the same reason.

⚑ NO ROTATIONAL SUPERPOSITION. A position restraint pins orientation as well as shape, so
fitting rotation out would hide real drift. Only the centre-of-mass difference is removed,
because `refcoord-scaling = com` lets the whole reference translate with the box.

Periodic images are handled by minimum-image displacement from the reference, taken per
frame against that frame's own box, since the box fluctuates under pressure coupling.

Usage:
    k_scan_measure.py --window-dir <dir> [--json out.json]
    k_scan_measure.py --scan-root PMF_prework/window_restrain_4_shapes/<shape> [--json out.json]
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np

BEADS_PER_MOL = 8
BACKBONE_IN_MOL = (0, 4)      # FF_split.itp restrains atoms 1 and 5 of each molecule
N_PULLER_MOL = 1


def backbone_indices(n_mol):
    """Backbone beads of the RESTRAINED molecules only, puller excluded."""
    return np.array([m * BEADS_PER_MOL + b
                     for m in range(N_PULLER_MOL, n_mol)
                     for b in BACKBONE_IN_MOL], dtype=int)


def min_image(delta, box):
    """Shortest displacement under periodic boundaries, per frame's own box."""
    return delta - box * np.round(delta / box)


def measure_window(wdir):
    import MDAnalysis as mda

    wdir = Path(wdir)
    ref_gro, traj = wdir / "eq.gro", wdir / "md.xtc"
    for f in (ref_gro, traj):
        if not f.is_file():
            return {"window": wdir.name, "error": f"missing {f.name}"}

    ref_u = mda.Universe(str(ref_gro))
    peptide = ref_u.select_atoms("resname PHE")
    n_mol = len(peptide) // BEADS_PER_MOL
    if len(peptide) % BEADS_PER_MOL:
        return {"window": wdir.name,
                "error": f"{len(peptide)} peptide beads is not a multiple of {BEADS_PER_MOL}"}
    idx = backbone_indices(n_mol)
    ref = peptide.positions[idx].copy()

    u = mda.Universe(str(ref_gro), str(traj))
    pep = u.select_atoms("resname PHE")
    rmsd, times = [], []
    for ts in u.trajectory:
        box = ts.dimensions[:3]
        cur = pep.positions[idx]
        d = min_image(cur - ref, box)
        d -= d.mean(axis=0)                      # refcoord-scaling = com
        rmsd.append(float(np.sqrt((d ** 2).sum(axis=1).mean())))
        times.append(float(ts.time))
    rmsd = np.array(rmsd)

    out = {
        "window": wdir.name,
        "n_mol": int(n_mol),
        "n_backbone_beads_measured": int(len(idx)),
        "n_frames": int(len(rmsd)),
        "ns": float(times[-1] / 1000.0) if times else 0.0,
        "rmsd_A_mean_last_half": float(rmsd[len(rmsd) // 2:].mean()),
        "rmsd_A_final": float(rmsd[-1]),
        "rmsd_A_max": float(rmsd.max()),
    }

    # Umbrella quality control: did the bias actually hold the puller at r0?
    pullx = wdir / "md_pullx.xvg"
    if pullx.is_file():
        rows = [l.split() for l in pullx.read_text().splitlines()
                if not l.startswith(("#", "@"))]
        if rows:
            r = np.array([float(x[1]) for x in rows])
            half = r[len(r) // 2:]
            out["pull_r_nm_mean_last_half"] = float(half.mean())
            out["pull_r_nm_sd_last_half"] = float(half.std())
    return out


def main():
    p = argparse.ArgumentParser()
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--window-dir")
    g.add_argument("--scan-root",
                   help="a shape's directory under "
                        "PMF_prework/window_restrain_4_shapes/; measures every k*/<window>/")
    p.add_argument("--json", default="")
    a = p.parse_args()

    if a.window_dir:
        results = [measure_window(a.window_dir)]
    else:
        root = Path(a.scan_root)
        results = []
        # ⚑ STRICT PATTERNS, not a bare "k*" glob. Each shape's folder now also holds a
        # k125/ whose own subtree carries a `src/` ffdir beside the window, and a loose
        # glob would take that for a window and then crash reading a missing md.xtc.
        for kdir in sorted((d for d in root.iterdir()
                            if d.is_dir() and re.fullmatch(r"k\d+", d.name)),
                           key=lambda d: int(d.name[1:])):
            for wdir in sorted(d for d in kdir.iterdir()
                               if d.is_dir() and re.fullmatch(r"r\d+p\d+", d.name)):
                if True:
                    r = measure_window(wdir)
                    r["k_kJ_per_mol_nm2"] = int(kdir.name[1:])
                    results.append(r)

    hdr = f"{'k':>5} {'window':>7} {'ns':>6} {'RMSD_A_2nd_half':>16} {'RMSD_A_final':>13} {'pull_r_nm':>10}"
    print(hdr)
    print("-" * len(hdr))
    for r in results:
        if "error" in r:
            print(f"{r.get('k_kJ_per_mol_nm2', '?'):>5} {r['window']:>7}  ERROR: {r['error']}")
            continue
        pull = r.get("pull_r_nm_mean_last_half")
        pulls = f"{pull:.3f}" if pull is not None else "-"
        print(f"{r.get('k_kJ_per_mol_nm2', '?'):>5} {r['window']:>7} {r['ns']:>6.0f} "
              f"{r['rmsd_A_mean_last_half']:>16.2f} {r['rmsd_A_final']:>13.2f} {pulls:>10}")

    if a.json:
        Path(a.json).write_text(json.dumps(results, indent=1))
        print(f"\nwrote {a.json}")


if __name__ == "__main__":
    main()
