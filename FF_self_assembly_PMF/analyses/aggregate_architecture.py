#!/usr/bin/env python3
"""aggregate_architecture.py -- is the aggregate hollow, and which way round is its wall?

WHY THIS EXISTS (reports/architecture_review/, important.md Q104).
Every shape number this project scores measures how ELONGATED an aggregate is: TFI
asphericity, TFI eigenvalue_ratio and TFI angular_uniformity are the only three of the
seven shipped subparameters that discriminate at all (Q94.1), and all three are
elongation. The one criterion meant to measure hollowness, `TFI hollow`, does not work:
`tfi_analysis.py::compute_radial_density` histograms the cylindrical radius with
`density=True` and never divides by the shell area 2*pi*r*dr, so a filled cylinder and a
hollow one give the same rising profile and the interior minimum the classifier looks for
usually does not exist. It returns False for all twenty systems including the Martini
2.1-E reference (Q94.1), so it carries no information about any of them.

Measured consequence of that gap: `dimer_80mer-4p-200iter-adagrad` builds a hollow,
water-filled aggregate with the same bilayer wall as the Martini 2.1-E reference, and it
was recorded as a failure because its asphericity is +0.454, below the 0.5 rod criterion.
Two of the three published tube-forming bead swaps were recorded as failures the same way.

WHAT THIS SCRIPT MEASURES, on the largest PBC-aware cluster, over the last N frames:

  radial density   volume-normalised, i.e. counts / (2*pi*r*dr) about the aggregate's own
                   principal axis -- the division `tfi_analysis.py` omits. Reported for all
                   peptide beads and split by BB / SC1 / SC2+SC3, so the layer order of the
                   wall is visible. Only the central half of the axial extent contributes,
                   so the end caps do not.
  core water       water number density inside the peptide-density peak, divided by the
                   number density of water in the whole box. THRESHOLD-FREE: a hollow tube
                   holds water near bulk in its lumen, a solid rod holds none. This is the
                   quantity that separates the reference (0.906) from every nine-parameter
                   trained set (0.000).
  <r> by bead      mean cylindrical radius of BB against SC2/SC3. The crystal puts the
                   charged termini on the pore surface and the rings outward; a Martini
                   surfactant-like bilayer puts backbones on BOTH surfaces with the rings
                   in the middle of the wall.

VERIFICATION (--verify). A cylinder axis threaded between the lobes of a dumbbell would
also report an empty core, so three checks are available and all three should pass before
an aggregate is called hollow:
  axial slices  the lumen must be empty in every INTERIOR slice, not only on average
                (end slices are expected to be filled -- that is a cap);
  azimuth       wall beads must be spread over every angular sector about the axis,
                otherwise the object is a crescent and the "lumen" is the outside;
  time          the lumen must be empty frame by frame, not only in the average.

USAGE
    python analyses/aggregate_architecture.py -t md.gro -x md.xtc --label run5_martini21E
    python analyses/aggregate_architecture.py -t md.gro -x md.xtc --label X --verify
    python analyses/aggregate_architecture.py -t md.gro -x md.xtc --label X --json out.json

NOTE ON TOPOLOGY. Pass the `.gro`, not the `.tpr` (important.md Q21).
NOTE ON CONCURRENCY. Run these one at a time. Several concurrent MDAnalysis jobs of this
kind have been observed to die silently on this machine (important.md Q101.2).
"""
from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path

import numpy as np

warnings.filterwarnings("ignore")

import MDAnalysis as mda  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pbc_aware_shape import clusters_pbc, shape_anisotropy, unwrap_and_rank  # noqa: E402

PEPTIDE_SELECTION = "name BB or name SC1 or name SC2 or name SC3"
WATER_SELECTION = "name W"
R_MAX_A = 45.0
N_BINS = 30


def axis_frame(unwrapped):
    """Centroid and principal axis (largest gyration eigenvalue) of an unwrapped cluster."""
    centre = unwrapped.mean(axis=0)
    rel = unwrapped - centre
    eigenvalues, eigenvectors = np.linalg.eigh(rel.T @ rel / len(rel))
    return centre, eigenvectors[:, int(np.argmax(eigenvalues))]


def cylindrical(points, centre, axis, box_lengths, minimum_image):
    """Cylindrical radius and axial coordinate about (centre, axis)."""
    delta = points - centre
    if minimum_image:
        delta = delta - np.round(delta / box_lengths) * box_lengths
    z = delta @ axis
    r = np.linalg.norm(delta - np.outer(z, axis), axis=1)
    return r, z


def volume_normalised(radii, edges):
    """counts / (2*pi*r*dr) -- the shell-area division tfi_analysis.py omits."""
    counts, _ = np.histogram(radii, bins=edges)
    mid = 0.5 * (edges[1:] + edges[:-1])
    return mid, counts / (2.0 * np.pi * mid * np.diff(edges))


def analyse_frame(universe, frame_index, edges, groups):
    universe.trajectory[frame_index]
    box = universe.dimensions
    box_lengths = np.asarray(box[:3], dtype=np.float64)

    positions = groups["peptide"].positions.copy()
    members, _, pairs = clusters_pbc(positions, box)
    unwrapped, rank = unwrap_and_rank(positions, members, pairs, box_lengths)
    asphericity, ratio, _ = shape_anisotropy(unwrapped)
    centre, axis = axis_frame(unwrapped)

    r, z = cylindrical(unwrapped, centre, axis, box_lengths, minimum_image=False)
    half_extent = 0.5 * (z.max() - z.min())
    middle = np.abs(z) < 0.5 * half_extent

    masks = {name: np.isin(groups["peptide"].indices, groups[name].indices)[members]
             for name in ("bb", "sc1", "sc23")}
    mid, density = volume_normalised(r[middle], edges)
    profiles = {"peptide": density}
    for name, mask in masks.items():
        _, profiles[name] = volume_normalised(r[middle & mask], edges)

    water_r, water_z = cylindrical(groups["water"].positions.copy(), centre, axis,
                                   box_lengths, minimum_image=True)
    water_middle = np.abs(water_z) < 0.5 * half_extent
    counts, _ = np.histogram(water_r[water_middle], bins=edges)
    shell_volume = np.pi * (edges[1:] ** 2 - edges[:-1] ** 2) * half_extent
    bulk = len(groups["water"]) / float(np.prod(box_lengths))
    profiles["water"] = (counts / shell_volume) / bulk

    scalars = {
        "percolation_rank": int(rank),
        "largest_cluster": int(len(members)),
        "asphericity": float(asphericity),
        "eigenvalue_ratio": float(ratio),
        "length_A": float(z.max() - z.min()),
        "r90_A": float(np.percentile(r[middle], 90)),
        "mean_r_bb_A": float(r[middle & masks["bb"]].mean()),
        "mean_r_sc1_A": float(r[middle & masks["sc1"]].mean()),
        "mean_r_sc23_A": float(r[middle & masks["sc23"]].mean()),
        "time_ps": float(universe.trajectory.time),
    }
    return mid, profiles, scalars, (r, z, unwrapped, centre, axis, half_extent,
                                    water_r, water_z, bulk, box_lengths)


def verify(frame_data, r_lumen, r_wall, n_slices=6, n_sectors=8):
    """The three artifact checks. Returns one dict per frame."""
    r, z, unwrapped, centre, axis, half_extent, water_r, water_z, bulk, box_lengths = frame_data
    edges_z = np.linspace(z.min(), z.max(), n_slices + 1)
    slice_ratio = []
    for k in range(n_slices):
        in_slice = (z >= edges_z[k]) & (z < edges_z[k + 1])
        lumen = in_slice & (r < r_lumen)
        wall = in_slice & (r >= r_wall[0]) & (r < r_wall[1])
        slice_ratio.append(float(lumen.sum() / max(1, wall.sum())))

    middle = np.abs(z) < 0.5 * half_extent
    perpendicular = (unwrapped - centre) - np.outer((unwrapped - centre) @ axis, axis)
    helper = np.array([1.0, 0.0, 0.0]) if abs(axis[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    e1 = np.cross(axis, helper); e1 /= np.linalg.norm(e1)
    e2 = np.cross(axis, e1)
    theta = np.arctan2(perpendicular @ e2, perpendicular @ e1)
    wall = middle & (r >= r_wall[0]) & (r < r_wall[1])
    sectors, _ = np.histogram(theta[wall], bins=n_sectors, range=(-np.pi, np.pi))
    sectors = sectors / max(1, sectors.sum())

    water_middle = np.abs(water_z) < 0.5 * half_extent
    volume = np.pi * r_lumen ** 2 * half_extent
    lumen_water = float(((water_r < r_lumen) & water_middle).sum() / (volume * bulk))
    return {"axial_slice_lumen_over_wall": slice_ratio,
            "azimuthal_sector_fraction": [float(v) for v in sectors],
            "lumen_water_over_bulk": lumen_water}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("-t", "--topology", required=True, help="pass the .gro, not the .tpr (Q21)")
    parser.add_argument("-x", "--trajectory", required=True)
    parser.add_argument("--label", default="")
    parser.add_argument("--last-frames", type=int, default=10)
    parser.add_argument("--stride", type=int, default=0,
                        help="if set, use every Nth frame of the whole trajectory instead")
    parser.add_argument("--verify", action="store_true", help="run the three artifact checks")
    parser.add_argument("--r-lumen", type=float, default=10.0, help="lumen probe radius, A")
    parser.add_argument("--r-wall", type=float, nargs=2, default=[20.0, 32.0], help="wall probe, A")
    parser.add_argument("--json", default="")
    cli = parser.parse_args(argv)

    universe = mda.Universe(cli.topology, cli.trajectory)
    groups = {"peptide": universe.select_atoms(PEPTIDE_SELECTION),
              "bb": universe.select_atoms("name BB"),
              "sc1": universe.select_atoms("name SC1"),
              "sc23": universe.select_atoms("name SC2 or name SC3"),
              "water": universe.select_atoms(WATER_SELECTION)}
    if len(groups["water"]) == 0:
        print("  NOTE: no water beads in this trajectory; the core-water column will be empty.")

    edges = np.linspace(0.0, R_MAX_A, N_BINS + 1)
    indices = (list(range(0, len(universe.trajectory), cli.stride)) if cli.stride
               else list(range(len(universe.trajectory)))[-cli.last_frames:])

    stacked, scalars, checks, mid = {}, [], [], None
    for frame_index in indices:
        mid, profiles, frame_scalars, raw = analyse_frame(universe, frame_index, edges, groups)
        for key, value in profiles.items():
            stacked.setdefault(key, []).append(value)
        scalars.append(frame_scalars)
        if cli.verify:
            checks.append(verify(raw, cli.r_lumen, tuple(cli.r_wall)))

    mean_profile = {k: np.nanmean(np.array(v), axis=0) for k, v in stacked.items()}
    mean_scalar = {k: float(np.mean([s[k] for s in scalars])) for k in scalars[0]}
    peak = int(np.argmax(mean_profile["peptide"]))
    core = slice(0, max(1, peak // 2))
    core_over_peak = float(mean_profile["peptide"][core].mean() / mean_profile["peptide"][peak])
    core_water = float(np.nanmean(mean_profile["water"][core])) if len(groups["water"]) else float("nan")

    print(f"{cli.label or Path(cli.trajectory).parent.name}"
          f"  ({len(indices)} frames, {len(groups['peptide'])} peptide beads)")
    print(f"  percolation rank {mean_scalar['percolation_rank']:.1f}"
          f"   largest cluster {mean_scalar['largest_cluster']:.0f}/{len(groups['peptide'])}"
          f"   asphericity {mean_scalar['asphericity']:+.3f}"
          f"   length {mean_scalar['length_A']:.1f} A   r90 {mean_scalar['r90_A']:.1f} A")
    print(f"  <r> backbone {mean_scalar['mean_r_bb_A']:.2f} A | inner ring "
          f"{mean_scalar['mean_r_sc1_A']:.2f} A | outer ring {mean_scalar['mean_r_sc23_A']:.2f} A"
          f"   -> backbone minus outer ring = "
          f"{mean_scalar['mean_r_bb_A'] - mean_scalar['mean_r_sc23_A']:+.2f} A")
    print(f"  peptide density peaks at r = {mid[peak]:.1f} A;"
          f" core/peak = {core_over_peak:.3f}   (1 = solid, 0 = hollow)")
    print(f"  water in the core = {core_water:.3f} x bulk"
          f"   ({'HOLLOW' if core_water > 0.6 and core_over_peak < 0.3 else 'not hollow'})")
    if cli.verify:
        slices = np.array([c["axial_slice_lumen_over_wall"] for c in checks]).mean(axis=0)
        sectors = np.array([c["azimuthal_sector_fraction"] for c in checks]).mean(axis=0)
        waters = [c["lumen_water_over_bulk"] for c in checks]
        print("  VERIFY axial slices (lumen/wall, ends first and last): "
              + " ".join(f"{v:.3f}" for v in slices))
        print(f"  VERIFY azimuth min sector {sectors.min():.3f} of a uniform "
              f"{1/len(sectors):.3f} -> "
              + ("wall surrounds the axis" if sectors.min() > 0.5 / len(sectors)
                 else "CRESCENT, the empty region is outside the object"))
        print("  VERIFY lumen water per frame: " + " ".join(f"{v:.2f}" for v in waters))

    if cli.json:
        Path(cli.json).write_text(json.dumps({
            "label": cli.label, "topology": cli.topology, "trajectory": cli.trajectory,
            "n_frames": len(indices), "radius_A": [float(v) for v in mid],
            "profiles": {k: [float(x) for x in v] for k, v in mean_profile.items()},
            "scalars": mean_scalar, "core_over_peak": core_over_peak,
            "core_water_over_bulk": core_water, "per_frame": scalars,
            "verification": checks}, indent=1))
        print(f"  wrote {cli.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
