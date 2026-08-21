#!/usr/bin/env python3
"""pbc_aware_shape.py -- aggregate shape measured with the periodic images handled.

WHY THIS EXISTS (important.md Q79.1, reports/project_evaluation.pdf Part 2).
The vendored descriptor suite computes every distance on the coordinates exactly as
stored in the trajectory: `tfi_analysis.py` clusters with
`linkage(positions, 'single', 'euclidean')` + `fcluster(t=6.0)` (lines 72-73) and takes
the gyration tensor on those same coordinates (`compute_shape_anisotropy`, lines
172-179). Nothing in `analyze_800ff_test.sh` or `run_descriptor_subparams.sh` applies a
`gmx trjconv -pbc` step first. So an aggregate that crosses a periodic boundary is
recorded as several aggregates and the shape reported is the shape of the largest piece.
Measured consequence: the verdict on the >0.5 asphericity criterion changes for
`phase13a` (0.823 -> 0.482), `phase13d` (0.532 -> 0.062) and the rebuilt Martini 2.1-E
panel run (0.462 -> 0.603), and `phase6`/`phase13a` turn out to wrap the box entirely,
where a gyration tensor is not defined at all.

WHAT THIS SCRIPT DOES. It reports both numbers side by side, on identical frames:

  "uncorrected"  -- a transcription of tfi_analysis.py's own calculation, kept so the
                    output can be checked against the stored last_frame_summary.csv.
                    It reproduces that file's TFI,asphericity to three decimals on 16 of
                    the 19 systems checked (the exceptions are phase6/phase6b/phase6c,
                    analysed 2026-08-13 -- see Q79.0).
  "pbc"          -- the same algorithm with minimum-image distances, then the largest
                    connected cluster unwrapped by breadth-first search over its own
                    contact graph before the gyration tensor is taken.

It also reports the PERCOLATION RANK (Q79.7): breadth-first search assigns every bead an
image offset, every edge that closes a loop with a non-zero net offset contributes a
periodicity vector, and the rank of the lattice those vectors span classifies the object
without a gyration tensor at all -- 0 finite, 1 spans one direction (fibre/tube), 2 a
sheet, 3 bulk. A rank above 0 means the "pbc" asphericity on that frame is reported for
completeness but is NOT a defined shape: use the rank instead.

USAGE
    python analyses/pbc_aware_shape.py --topology md.gro --trajectory md.xtc \\
        --label run6_martini21C [--last-frames 10] [--json out.json]

    # every frame instead of the last N, to check ordering stability over time (Q80.6)
    python analyses/pbc_aware_shape.py -t md.gro -x md.xtc --label X --stride 40

NOTE ON TOPOLOGY. Pass the `.gro`, not the `.tpr`. MDAnalysis cannot parse the TPR
version this GROMACS build writes (important.md Q21).
"""
from __future__ import annotations

import argparse
import json
import sys
import warnings
from collections import deque

import numpy as np

warnings.filterwarnings("ignore")

import MDAnalysis as mda  # noqa: E402
from MDAnalysis.lib.distances import self_capped_distance  # noqa: E402
from scipy.cluster.hierarchy import fcluster, linkage  # noqa: E402
from scipy.sparse import coo_matrix  # noqa: E402
from scipy.sparse.csgraph import connected_components  # noqa: E402

# Both taken from descriptors_vendor/tfi_analysis.py so the two stay in step.
CONTACT_CUTOFF_A = 6.0          # identify_aggregates: fcluster(..., t=6.0)
DEFAULT_SELECTION = "name BB or name SC1 or name SC2 or name SC3"


def shape_anisotropy(positions):
    """tfi_analysis.py::compute_shape_anisotropy, transcribed verbatim.

    asphericity = 1 - (lambda_1 + lambda_2) / lambda_3 over the sorted gyration-tensor
    eigenvalues: -1 for a sphere, 0 for a disc, +1 for a rod. The tube criterion is
    > 0.5. Note this is NOT the standard asphericity, under which a sphere scores 0
    (Q79.8) -- it is kept identical to the shipped code on purpose.
    """
    rel = positions - positions.mean(axis=0)
    eig = np.sort(np.linalg.eigvalsh(rel.T @ rel / len(rel)))
    return 1.0 - (eig[0] + eig[1]) / eig[2], eig[0] / eig[2], float(np.sqrt(eig.sum()))


def clusters_no_pbc(positions, cutoff=CONTACT_CUTOFF_A):
    """What the descriptor suite does: single linkage on the stored coordinates."""
    labels = fcluster(linkage(positions, method="single", metric="euclidean"),
                      t=cutoff, criterion="distance") - 1
    sizes = np.bincount(labels)
    return np.where(labels == sizes.argmax())[0], len(sizes)


def clusters_pbc(positions, box, cutoff=CONTACT_CUTOFF_A):
    """Same algorithm under the minimum-image convention.

    Connected components of the <cutoff> contact graph are single-linkage clustering at
    that threshold, so the only difference from clusters_no_pbc is the distance metric.
    """
    n = len(positions)
    pairs = self_capped_distance(positions.astype(np.float32), max_cutoff=cutoff,
                                 box=box, return_distances=False)
    if len(pairs) == 0:
        return np.arange(n), n, pairs
    graph = coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(n, n))
    n_components, labels = connected_components(graph, directed=False)
    sizes = np.bincount(labels)
    return np.where(labels == sizes.argmax())[0], int(n_components), pairs


def unwrap_and_rank(positions, members, pairs, box_lengths):
    """Unwrap the largest cluster, and report the rank of its periodicity lattice.

    Breadth-first search over the cluster's own contact graph gives every bead an image
    offset. An edge that closes a loop with a non-zero net offset means the cluster is
    connected to its own periodic image: that offset is a periodicity vector, and the
    rank of the lattice they span is 0 (finite), 1 (fibre/tube), 2 (sheet) or 3 (bulk).
    """
    member_set = set(int(i) for i in members)
    adjacency = {int(i): [] for i in members}
    for i, j in pairs:
        i, j = int(i), int(j)
        if i in member_set and j in member_set:
            adjacency[i].append(j)
            adjacency[j].append(i)

    start = int(members[0])
    offsets = {start: np.zeros(3)}
    queue = deque([start])
    periodicity_vectors = []
    while queue:
        i = queue.popleft()
        for j in adjacency[i]:
            delta = positions[j] - positions[i]
            image = np.round(delta / box_lengths) * box_lengths
            candidate = offsets[i] - image
            if j not in offsets:
                offsets[j] = candidate
                queue.append(j)
            else:
                mismatch = offsets[j] - candidate
                if np.any(np.abs(mismatch) > 1e-6):
                    periodicity_vectors.append(np.round(mismatch / box_lengths))

    unwrapped = positions[members] + np.array([offsets[int(k)] for k in members])
    if periodicity_vectors:
        lattice = np.unique(np.array(periodicity_vectors, dtype=int), axis=0)
        rank = int(np.linalg.matrix_rank(lattice.astype(float), tol=1e-6))
    else:
        rank = 0
    return unwrapped, rank


def analyse_frame(positions, box):
    box_lengths = np.asarray(box[:3], dtype=np.float64)
    members0, n_clusters0 = clusters_no_pbc(positions)
    asph0, ratio0, rg0 = shape_anisotropy(positions[members0])
    members1, n_clusters1, pairs = clusters_pbc(positions, box)
    unwrapped, rank = unwrap_and_rank(positions, members1, pairs, box_lengths)
    asph1, ratio1, rg1 = shape_anisotropy(unwrapped)
    return {
        "n_beads": int(len(positions)),
        "uncorrected": {"largest_cluster": int(len(members0)), "n_clusters": int(n_clusters0),
                        "asphericity": float(asph0), "eigenvalue_ratio": float(ratio0),
                        "radius_of_gyration_A": rg0},
        "pbc": {"largest_cluster": int(len(members1)), "n_clusters": int(n_clusters1),
                "asphericity": float(asph1), "eigenvalue_ratio": float(ratio1),
                "radius_of_gyration_A": rg1},
        "percolation_rank": rank,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("-t", "--topology", required=True, help="pass the .gro, not the .tpr (Q21)")
    parser.add_argument("-x", "--trajectory", required=True)
    parser.add_argument("-s", "--selection", default=DEFAULT_SELECTION)
    parser.add_argument("--label", default="")
    parser.add_argument("--last-frames", type=int, default=10,
                        help="how many trailing frames to average, matching "
                             "make_last_frame_tables.py's own default (10)")
    parser.add_argument("--stride", type=int, default=0,
                        help="if set, walk the whole trajectory at this stride instead "
                             "of averaging the tail -- use for an ordering-stability "
                             "check over time (important.md Q80.6)")
    parser.add_argument("--skip-last", type=int, default=0,
                        help="ignore this many trailing frames; use a small value when "
                             "reading a trajectory that is still being written")
    parser.add_argument("--json", default="", help="also write the full per-frame record here")
    args = parser.parse_args(argv)

    universe = mda.Universe(args.topology, args.trajectory)
    selection = universe.select_atoms(args.selection)
    if len(selection) == 0:
        parser.error(f"selection matched no atoms: {args.selection!r}")
    n_frames = len(universe.trajectory) - args.skip_last

    if args.stride > 0:
        frame_indices = range(0, n_frames, args.stride)
    else:
        frame_indices = range(max(0, n_frames - args.last_frames), n_frames)

    records = []
    for index in frame_indices:
        timestep = universe.trajectory[index]
        record = analyse_frame(selection.positions.astype(np.float64), universe.dimensions.copy())
        record["frame"] = int(index)
        record["time_ps"] = float(timestep.time)
        records.append(record)

    def column(section, key):
        return np.array([r[section][key] for r in records], dtype=float)

    label = args.label or args.trajectory
    ranks = np.array([r["percolation_rank"] for r in records], dtype=int)
    n_beads = records[0]["n_beads"]

    if args.stride > 0:
        print(f"# {label}: {len(records)} frames, stride {args.stride}, {n_beads} beads")
        print(f"# {'t_ns':>9s} {'uncorr_asph':>12s} {'uncorr_size':>12s} "
              f"{'pbc_asph':>10s} {'pbc_size':>9s} {'rank':>5s}")
        for r in records:
            print(f"  {r['time_ps']/1000:9.1f} {r['uncorrected']['asphericity']:+12.3f} "
                  f"{r['uncorrected']['largest_cluster']:12d} {r['pbc']['asphericity']:+10.3f} "
                  f"{r['pbc']['largest_cluster']:9d} {r['percolation_rank']:5d}")
    else:
        print(f"{label}  ({len(records)} frames, {n_beads} peptide beads)")
        for section, name in (("uncorrected", "as the descriptor suite computes it"),
                              ("pbc", "periodic images handled          ")):
            asph = column(section, "asphericity")
            size = column(section, "largest_cluster")
            print(f"  {name} : asphericity {asph.mean():+.3f} +- {asph.std(ddof=1):.3f}"
                  f"   eig.ratio {column(section,'eigenvalue_ratio').mean():.3f}"
                  f"   largest cluster {size.mean():.0f}/{n_beads}"
                  f" ({size.mean()/n_beads*100:.1f} %)"
                  f"   clusters {column(section,'n_clusters').mean():.1f}")
        wrapping = int((ranks > 0).sum())
        names = {0: "finite aggregate", 1: "spans one direction (fibre/tube)",
                 2: "spans two (sheet/slab)", 3: "spans three (bulk)"}
        mode = int(np.bincount(ranks, minlength=4).argmax())
        print(f"  percolation rank      : {names[mode]}   "
              f"({wrapping}/{len(records)} frames connect to their own periodic image)")
        if wrapping:
            print("  ** the aggregate wraps the box, so its gyration-tensor shape is NOT defined **")
            print("  ** quote the percolation rank for these frames, not the asphericity      **")

    if args.json:
        with open(args.json, "w") as handle:
            json.dump({"label": label, "topology": args.topology,
                       "trajectory": args.trajectory, "selection": args.selection,
                       "contact_cutoff_A": CONTACT_CUTOFF_A, "frames": records},
                      handle, indent=2)
        print(f"  wrote {args.json}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
