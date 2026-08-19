#!/usr/bin/env python3
"""Did the pulled molecule stay at the lattice site it was supposed to be at?

Written 2026-08-17, after this check — run for the first time on Phase 11's own
finished windows — showed that it had not, in any window, for any force field.

Phase 11 biases only the z-component of the separation between the pulled
molecule and one named neighbour (`pull-coord1-dim = N N Y`). Nothing holds the
molecule laterally. Measured on the stock-Martini-3 windows: lateral drift
1.8-2.6 nm at every window (the tube's own backbone radius is ~0.94 nm), the
distance to the named neighbour never below 1.44 nm even in the innermost
window, and the distance to *some* tube molecule pinned at 0.50-0.99 nm
throughout. The molecule slid around the outside of the tube and re-docked onto
a different partner at every height, so the free-energy curve describes sliding
along a tube, not leaving a lattice site.

⚑ REVISED 2026-08-19, after Phase 14's pull-direction fix (important.md Q47.5)
made the ORIGINAL pass criterion here too strict to be meaningful. That fix
produced a run where the puller genuinely stays at its own lattice site near
r=0 and genuinely detaches into open water by r=4.2 nm (distance to any tube
molecule grows smoothly from ~0.35 to ~3.2 nm — the correct signature) but
still failed the original "one exact named molecule is nearest >=90% of
frames" test, at every window. Diagnosed directly: the two molecules that most
often out-compete the named reference for "nearest" sit at the SAME height as
the puller itself (verified: |z difference| = 0.03-0.04 nm, against a real
ring-to-ring spacing over ten times that) — they are the puller's own two
immediate neighbours in its own hexagonal ring, not a different site further
along the tube. A ring lattice inherently has several near-equidistant
neighbours at any one site; requiring ONE of them to dominate 90% of frames is
not something even a perfectly valid measurement can be expected to satisfy.
**The physically meaningful test is RING-level, not molecule-level: does the
nearest tube molecule stay in the puller's own home ring or the reference's
own ring (the site itself), rather than migrating to a different ring (a
different height along the tube, which is what Phase 11's real failure was)?**
Verified this distinction is not a loosened check that would hide real
problems: re-run against Phase 11's own known-bad windows, own-ring fidelity
collapses to 0% within the first few windows and distance-to-any-tube-molecule
stays flat around 0.33 nm throughout (never grows) — the ring-level test
rejects that data just as clearly as the original molecule-level test did.
Ring membership is now derived from geometry (z-clustering) at runtime, not
assumed from any particular atom-reordering convention, so this stays correct
for any future tube build. The original single-molecule "named is nearest"
figure is still printed for continuity, but no longer decides pass/fail.

Run this on every tube-geometry umbrella campaign, before trusting any number
from it.

    python3 checks/check_puller_stays_on_site.py targets/ff_tube_303K/phase14_v3_valid/windows/stockm3

Requires the jax-martini-gpu environment (MDAnalysis):
    /home/go34rit/miniconda3/envs/jax-martini-gpu/bin/python3
"""

from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path

import numpy as np

warnings.filterwarnings("ignore")

# Atom ranges come from the target's own puller_and_reference_indices.json,
# which records them 1-indexed. Defaults match Phase 11's 72-molecule tube.
DEFAULT_PULLER = (0, 8)
DEFAULT_REFERENCE = (8, 16)
DEFAULT_TUBE = (8, 576)
BEADS_PER_MOLECULE = 8
DEFAULT_N_PER_RING = 6

# A window is only measuring what it claims to measure if the nearest tube
# molecule still belongs to the puller's own home site (its own ring or the
# reference's own ring) for most of the trajectory -- see the 2026-08-19
# revision note above for why this replaced a stricter, single-molecule test.
OWN_RING_FLOOR = 0.90
# Lateral drift beyond this means the molecule has left the site's own column.
LATERAL_DRIFT_CEILING_NM = 0.50


def ring_labels_from_geometry(tube_positions_z_nm, n_per_ring):
    """Cluster tube molecules into rings from their own z-coordinates, not
    from any assumed atom-reordering convention. Sort by z and cut into
    contiguous chunks of n_per_ring -- valid as long as intra-ring z-spread is
    small compared to ring-to-ring spacing, which holds for a synthetic
    lattice (verified 2026-08-19: intra-ring gaps 0.01-0.09 nm, ring-to-ring
    gaps >0.3 nm on the actual build this was written against)."""
    order = np.argsort(tube_positions_z_nm)
    n_mol = len(tube_positions_z_nm)
    labels = np.empty(n_mol, dtype=int)
    for i, mol_idx in enumerate(order):
        labels[mol_idx] = i // n_per_ring
    return labels


def load_ranges(windows_dir: Path):
    """Read the atom ranges (and n_per_ring, if present) from the target's own
    JSON if it is there."""
    for candidate in (
        windows_dir.parent.parent / "build" / "puller_and_reference_indices.json",
        windows_dir.parent / "build" / "puller_and_reference_indices.json",
    ):
        if candidate.exists():
            data = json.loads(candidate.read_text())
            ranges = data.get("post_reorder_atom_ranges_1indexed", {})
            if ranges:
                p = ranges["puller"]
                r = ranges["reference"]
                t = ranges["tube_group_(reference+rest)"]
                n_per_ring = data.get("n_per_ring", DEFAULT_N_PER_RING)
                print(f"  atom ranges read from {candidate}")
                return (p[0] - 1, p[1]), (r[0] - 1, r[1]), (t[0] - 1, t[1]), n_per_ring
    print("  puller_and_reference_indices.json not found -- using defaults")
    return DEFAULT_PULLER, DEFAULT_REFERENCE, DEFAULT_TUBE, DEFAULT_N_PER_RING


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("windows_dir", type=Path,
                    help="directory holding the wXpYY window subdirectories")
    ap.add_argument("--discard-fraction", type=float, default=0.20,
                    help="leading fraction of each trajectory to drop (default 0.20)")
    ap.add_argument("--stride", type=int, default=1)
    args = ap.parse_args()

    import MDAnalysis as mda
    from MDAnalysis.lib.distances import distance_array, minimize_vectors

    (p0, p1), (r0, r1), (t0, t1), n_per_ring = load_ranges(args.windows_dir)
    windows = sorted(w for w in args.windows_dir.iterdir()
                     if w.is_dir() and w.name.startswith("w") and (w / "umb.xtc").exists())
    if not windows:
        print(f"no finished windows with umb.xtc under {args.windows_dir}", file=sys.stderr)
        return 2

    # Ring labels are derived once, from geometry, using the innermost (smallest
    # separation) window's own first analyzed frame -- the puller is still close
    # to the lattice there, so its own ring is unambiguous, and ring geometry
    # itself is a restrained-lattice property that does not depend on the window.
    u0 = mda.Universe(str(windows[0] / "umb.gro"), str(windows[0] / "umb.xtc"))
    n_frames0 = len(u0.trajectory)
    u0.trajectory[int(n_frames0 * args.discard_fraction)]
    tube0 = u0.atoms[t0:t1]
    pull0 = u0.atoms[p0:p1]
    n_tube_mol = (t1 - t0) // BEADS_PER_MOLECULE
    tube0_z = np.array([tube0[i * BEADS_PER_MOLECULE:(i + 1) * BEADS_PER_MOLECULE]
                         .positions.mean(axis=0)[2] / 10.0 for i in range(n_tube_mol)])
    ring_labels = ring_labels_from_geometry(tube0_z, n_per_ring)
    reference_ring = ring_labels[0]  # tube array always starts with the reference molecule
    puller_z0 = pull0.positions.mean(axis=0)[2] / 10.0
    ring_mean_z = {lab: tube0_z[ring_labels == lab].mean() for lab in np.unique(ring_labels)}
    puller_ring = min(ring_mean_z, key=lambda lab: abs(ring_mean_z[lab] - puller_z0))
    home_rings = {reference_ring, puller_ring}
    print(f"  ring labels derived from geometry: reference's own ring = {reference_ring}, "
          f"puller's own ring = {puller_ring}")

    print(f"\n{len(windows)} windows in {args.windows_dir}\n")
    header = (f"{'window':>8}{'<|z sep|> nm':>14}{'lateral nm':>12}"
              f"{'d to named nm':>15}{'d to any nm':>13}{'named nearest':>15}{'own-ring nearest':>18}{'':>4}")
    print(header)
    print("-" * len(header))

    failures = []
    for wdir in windows:
        u = mda.Universe(str(wdir / "umb.gro"), str(wdir / "umb.xtc"))
        pull = u.atoms[p0:p1]
        ref = u.atoms[r0:r1]
        tube = u.atoms[t0:t1]
        n_frames = len(u.trajectory)
        skip = int(n_frames * args.discard_fraction)

        zsep, lateral, d_named, d_any, named_nearest, own_ring_nearest = [], [], [], [], [], []
        for i, ts in enumerate(u.trajectory):
            if i < skip or (i - skip) % args.stride:
                continue
            box = ts.dimensions
            sep = minimize_vectors(
                np.array([pull.positions.mean(axis=0) - ref.positions.mean(axis=0)],
                         dtype=np.float32), box=box)[0]
            zsep.append(abs(sep[2]) / 10.0)
            lateral.append(float(np.hypot(sep[0], sep[1])) / 10.0)
            dm = distance_array(pull.positions, tube.positions, box=box)
            n_ref_beads = r1 - r0
            d_named.append(dm[:, :n_ref_beads].min() / 10.0)
            d_any.append(dm.min() / 10.0)
            nearest_mol = int(np.argmin(dm.min(axis=0)) // BEADS_PER_MOLECULE)
            named_nearest.append(nearest_mol == 0)
            own_ring_nearest.append(ring_labels[nearest_mol] in home_rings)

        frac_named = float(np.mean(named_nearest))
        frac_own_ring = float(np.mean(own_ring_nearest))
        lat = float(np.mean(lateral))
        ok = frac_own_ring >= OWN_RING_FLOOR and lat <= LATERAL_DRIFT_CEILING_NM
        print(f"{wdir.name:>8}{np.mean(zsep):>14.2f}{lat:>12.2f}"
              f"{np.mean(d_named):>15.2f}{np.mean(d_any):>13.2f}"
              f"{100*frac_named:>14.0f}%{100*frac_own_ring:>17.0f}%{'' if ok else '  FAIL':>4}")
        if not ok:
            failures.append((wdir.name, lat, frac_own_ring))

    print(f"\n  pass needs lateral drift <= {LATERAL_DRIFT_CEILING_NM} nm and the nearest tube "
          f"molecule to stay in the puller's own home ring or the\n  reference's own ring "
          f"(ring {puller_ring} or {reference_ring}) in >= {100*OWN_RING_FLOOR:.0f}% of frames. "
          f"'named nearest' (one exact molecule) is printed for\n  continuity but no longer decides "
          f"pass/fail -- see the 2026-08-19 revision note in this file's own docstring for why.")
    if failures:
        print(f"\n  {len(failures)} of {len(windows)} windows FAILED. The molecule left its home site "
              f"(a different ring became nearest), so\n  the free-energy curve does not describe what "
              f"the coordinate was meant to describe. Do not report a depth from these windows.")
        return 1
    print("\n  All windows kept the molecule at its own home site.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
