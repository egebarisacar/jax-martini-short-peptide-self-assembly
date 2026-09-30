#!/usr/bin/env python3
"""Six diagnostics that need no new simulation (plan_FF_PMF.md S22, Phase 14a).

One script producing one text report and one figure set per force field,
re-runnable unchanged on any tube-geometry umbrella campaign's windows/<ff>/
directory -- Phase 11's original (broken) windows today, Phase 14's fixed
windows later.

    python3 diagnose_tube_windows.py targets/ff_tube_303K/phase14_v3_valid/windows/stockm3

⚑ The second example used to be phase11_v1_invalid/windows/stockm3. That build's
  simulation data was DELETED on 2026-09-12 (2.6 GB; the pulled molecule slid around the
  outside of the tube, so the windows were never usable). Only its
  phase11_v1_invalid/analysis/ and logs/ survive, as the record of why. phase14_v3_valid
  is the one valid build.

D1  2-D free energy surface, (height z, lateral distance). The umbrella
    bias acts on height only (pull-coord1-dim = N N Y), so the conditional
    distribution of the LATERAL coordinate at any height that window
    actually visited is already the correct, unbiased Boltzmann
    distribution -- no reweighting needed for A(lateral | z). Only the
    height marginal would need the usual weighted-histogram treatment
    across windows; this script does not attempt that reconstruction (it
    would need gmx wham/MBAR and is not needed to answer the one question
    this diagnostic exists for: whether a basin near lateral = 0 exists at
    the heights that were actually sampled). Every reported cell is
    conditioned only on frames that were actually observed at that height;
    cells with zero observations anywhere are left blank and are NEVER
    assigned a "high free energy" value, because a cell with no data has
    no free energy, not a known high one (plan S22.1).

D2  Occupancy map: puller position in cylindrical coordinates about the
    fitted tube axis (height, azimuth, radius), per window and pooled.

D3  Contact-partner residence time: how long the nearest tube molecule's
    identity stays fixed, per window.

D4  Pore check + hollowness: (a) fraction of frames the puller's radius is
    below the tube's own inner-wall radius: (b) the tube's OWN radial
    density profile, built from the restrained lattice's BACKBONE beads
    only (local atom offsets 0 and 4 within each 8-bead FF molecule --
    confirmed from FF_split_tube.itp's own [ atoms ] block, BB/SC1/SC2/SC3
    per residue, two residues per molecule) fit to their own axis, not a
    crude all-beads fit. An earlier all-beads fit put peptide beads as
    close as 0.15 nm to the axis; that number is not trustworthy and is
    superseded by this script's own measurement, not repeated here.

D5  Vacancy check: closest approach of any RESTRAINED molecule (not the
    puller) to the designated site's own reference coordinates, per frame.

D6  Contact-geometry spread: for frames where the puller is in contact
    with the tube, the 5th-95th percentile of its minimum bead-to-bead
    distance to its nearest partner (same measure as gate G7 on the
    dimer).

Requires the jax-martini-gpu environment (MDAnalysis, numpy, matplotlib):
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

DEFAULT_PULLER = (0, 8)
DEFAULT_REFERENCE = (8, 16)
DEFAULT_TUBE = (8, 576)
BEADS_PER_MOLECULE = 8
# Local, 0-indexed offsets of the two backbone beads within one 8-bead FF
# molecule (BB, SC1, SC2, SC3, BB, SC1, SC2, SC3 -- verified directly
# against FF_split_tube.itp's own [ atoms ] block, not assumed).
BACKBONE_LOCAL_OFFSETS = (0, 4)

# Contact / vacancy / D4 thresholds, matching check_puller_stays_on_site.py's
# own convention where applicable.
CONTACT_DISTANCE_NM = 0.65  # "in contact" for D3/D6, same order as the
                             # 0.49-0.98 nm range check_puller_stays_on_site.py
                             # measured for "distance to any tube molecule"
MIN_FRAMES_FOR_A_CELL = 5   # D1: a (z, lateral) cell needs at least this many
                             # pooled frames before A(lateral|z) is reported
                             # for it, else it is left blank as unsampled.


def load_ranges(windows_dir: Path):
    """Read the atom ranges from the target's own JSON. Tries the original
    Phase 11 'build/' name and every 'build*' sibling (covers Phase 14's
    'phase14_build', and any future --build-dir-name / --tag choice) so this
    script needs no changes when pointed at a later campaign."""
    root_candidates = [windows_dir.parent.parent, windows_dir.parent]
    for root in root_candidates:
        if not root.is_dir():
            continue
        build_dirs = sorted(d for d in root.iterdir() if d.is_dir() and d.name.startswith("build"))
        for b in build_dirs:
            candidate = b / "puller_and_reference_indices.json"
            if candidate.exists():
                data = json.loads(candidate.read_text())
                ranges = data.get("post_reorder_atom_ranges_1indexed", {})
                if ranges:
                    p = ranges["puller"]
                    r = ranges["reference"]
                    t = ranges["tube_group_(reference+rest)"]
                    print(f"  atom ranges read from {candidate}")
                    return (p[0] - 1, p[1]), (r[0] - 1, r[1]), (t[0] - 1, t[1])
    print("  puller_and_reference_indices.json not found -- using defaults")
    return DEFAULT_PULLER, DEFAULT_REFERENCE, DEFAULT_TUBE


def fit_tube_axis(restrained_positions_xy):
    """The tube's own (x, y) axis position, fit as the centroid of the
    restrained lattice's BACKBONE beads only (plan S22.5's required fix --
    an all-beads fit is not trustworthy, since side-chain beads are not
    symmetric about the true lattice axis at every ring). Returns (x0, y0)
    in the same units as the input (nm)."""
    return restrained_positions_xy.mean(axis=0)


def backbone_indices(t0, t1):
    """Global 0-indexed atom indices of the restrained lattice's backbone
    beads only, given the tube group's atom range [t0, t1)."""
    n_atoms = t1 - t0
    assert n_atoms % BEADS_PER_MOLECULE == 0, (
        f"tube group range [{t0},{t1}) is not a whole number of "
        f"{BEADS_PER_MOLECULE}-bead molecules")
    n_mol = n_atoms // BEADS_PER_MOLECULE
    idx = []
    for m in range(n_mol):
        base = t0 + m * BEADS_PER_MOLECULE
        for off in BACKBONE_LOCAL_OFFSETS:
            idx.append(base + off)
    return np.array(idx, dtype=int)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("windows_dir", type=Path,
                    help="directory holding the wXpYY window subdirectories")
    ap.add_argument("--discard-fraction", type=float, default=0.20,
                    help="leading fraction of each trajectory to drop (default 0.20)")
    ap.add_argument("--stride", type=int, default=4)
    ap.add_argument("--lateral-bin-nm", type=float, default=0.10)
    ap.add_argument("--z-bin-nm", type=float, default=0.10)
    ap.add_argument("--out-dir", type=Path, default=None,
                    help="default: <windows_dir>/../diagnostics_<ff-name>/")
    ap.add_argument("--kt-kjmol", type=float, default=2.518,
                    help="k_B T at 303 K, kJ/mol (default matches this project's protocol)")
    args = ap.parse_args()

    import MDAnalysis as mda
    from MDAnalysis.lib.distances import distance_array, minimize_vectors
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ff_name = args.windows_dir.name
    out_dir = args.out_dir or (args.windows_dir.parent / f"diagnostics_{ff_name}")
    out_dir.mkdir(parents=True, exist_ok=True)

    (p0, p1), (r0, r1), (t0, t1) = load_ranges(args.windows_dir)
    bb_idx = backbone_indices(t0, t1)
    windows = sorted(w for w in args.windows_dir.iterdir()
                     if w.is_dir() and w.name.startswith("w") and (w / "umb.xtc").exists())
    if not windows:
        print(f"no finished windows with umb.xtc under {args.windows_dir}", file=sys.stderr)
        return 2
    print(f"\n{len(windows)} windows in {args.windows_dir}, force field {ff_name}\n")

    report_lines = [
        f"diagnose_tube_windows.py report -- force field {ff_name}",
        f"windows_dir = {args.windows_dir}",
        f"{len(windows)} windows, discard_fraction={args.discard_fraction}, stride={args.stride}",
        "",
        "Read this before the numbers below: these diagnostics run on windows where the "
        "puller did not stay at its intended lattice site (see check_puller_stays_on_site.py). "
        "They describe what the molecule actually did, not what it would have done at the site "
        "it never reached. An unsampled region has NO free energy -- 'not sampled' and 'high "
        "free energy' are different things and are labelled differently below.",
        "",
    ]

    # ---- pass 1: per-frame quantities, pooled across all windows ----------
    all_z, all_lateral, all_window_idx = [], [], []
    all_azimuth, all_radius = [], []
    all_nearest_mol, all_frame_time_ps, all_window_name_for_frame = [], [], []
    all_min_dist_to_any = []
    d5_min_restrained_to_site = []  # per frame: closest restrained-molecule COM to the site
    axis_xy_per_window = {}

    for wdir in windows:
        u = mda.Universe(str(wdir / "umb.gro"), str(wdir / "umb.xtc"))
        pull = u.atoms[p0:p1]
        ref = u.atoms[r0:r1]
        tube = u.atoms[t0:t1]
        bb = u.atoms[bb_idx]
        n_frames = len(u.trajectory)
        skip = int(n_frames * args.discard_fraction)

        # Tube axis for THIS window: centroid of backbone beads' (x, y),
        # averaged over the kept frames (the restrained lattice barely
        # moves frame to frame, but average anyway rather than using one
        # frame).
        xy_accum = []
        for i, ts in enumerate(u.trajectory):
            if i < skip or (i - skip) % args.stride:
                continue
            xy_accum.append(bb.positions[:, :2].mean(axis=0) / 10.0)
        axis_xy = np.mean(xy_accum, axis=0)
        axis_xy_per_window[wdir.name] = axis_xy

        site_xyz = None  # reference group's own centroid, computed per frame below

        for i, ts in enumerate(u.trajectory):
            if i < skip or (i - skip) % args.stride:
                continue
            box = ts.dimensions
            pull_com = pull.positions.mean(axis=0)
            ref_com = ref.positions.mean(axis=0)
            # GROMACS's own pull code defines the coordinate as (position of
            # pull-group2) - (position of pull-group1); here group1=puller,
            # group2=reference, so the sign convention matching the window
            # labels (r0 = 0.35 .. 4.20, all positive, "puller above
            # reference") is reference-minus-puller, not puller-minus-
            # reference. Confirmed against steer_pullx.xvg directly: the
            # reported coordinate tracks positive r0 targets as steering
            # proceeds under this sign, not the opposite one.
            sep = minimize_vectors(np.array([ref_com - pull_com], dtype=np.float32), box=box)[0] / 10.0
            z = sep[2]
            lateral = float(np.hypot(sep[0], sep[1]))
            all_z.append(z)
            all_lateral.append(lateral)
            all_window_idx.append(wdir.name)

            pull_xy = pull_com[:2] / 10.0
            dx, dy = pull_xy[0] - axis_xy[0], pull_xy[1] - axis_xy[1]
            all_azimuth.append(float(np.degrees(np.arctan2(dy, dx))))
            all_radius.append(float(np.hypot(dx, dy)))

            dm = distance_array(pull.positions, tube.positions, box=box) / 10.0
            n_ref_beads = r1 - r0
            per_molecule_min = dm.reshape(dm.shape[0], -1, BEADS_PER_MOLECULE).min(axis=(0, 2))
            nearest_mol = int(np.argmin(per_molecule_min))
            all_nearest_mol.append(nearest_mol)
            all_min_dist_to_any.append(float(dm.min()))
            all_frame_time_ps.append(float(ts.time))
            all_window_name_for_frame.append(wdir.name)

            # D5: closest approach of any RESTRAINED (non-puller) molecule
            # to the reference group's own site coordinates this frame.
            restrained_com_per_mol = tube.positions.reshape(-1, BEADS_PER_MOLECULE, 3).mean(axis=1) / 10.0
            dists_to_site = np.linalg.norm(restrained_com_per_mol - ref_com / 10.0, axis=1)
            # exclude the reference molecule itself (index 0 within `tube`, since
            # tube = reference + rest, in that order)
            dists_to_site_excl_ref = dists_to_site[1:]
            d5_min_restrained_to_site.append(float(dists_to_site_excl_ref.min()) if len(dists_to_site_excl_ref) else np.nan)

    all_z = np.array(all_z)
    all_lateral = np.array(all_lateral)
    all_azimuth = np.array(all_azimuth)
    all_radius = np.array(all_radius)
    all_min_dist_to_any = np.array(all_min_dist_to_any)
    d5_min_restrained_to_site = np.array(d5_min_restrained_to_site)
    n_frames_total = len(all_z)
    report_lines.append(f"Total pooled frames (after discard/stride): {n_frames_total}\n")

    # ---- D1: 2-D surface A(lateral | z), per plan S22.2 -------------------
    z_bins = np.arange(all_z.min() - args.z_bin_nm, all_z.max() + 2 * args.z_bin_nm, args.z_bin_nm)
    lat_bins = np.arange(0, all_lateral.max() + 2 * args.lateral_bin_nm, args.lateral_bin_nm)
    counts2d, _, _ = np.histogram2d(all_z, all_lateral, bins=[z_bins, lat_bins])
    A = np.full_like(counts2d, np.nan)
    unsampled_z_cols = []
    for iz in range(counts2d.shape[0]):
        col_total = counts2d[iz].sum()
        if col_total < MIN_FRAMES_FOR_A_CELL:
            unsampled_z_cols.append(iz)
            continue  # entire z-slab left blank: not enough data to condition on
        p = counts2d[iz] / col_total
        with np.errstate(divide="ignore"):
            a = -args.kt_kjmol * np.log(p)
        a[p == 0] = np.nan  # a lateral bin with zero counts at this z: unsampled, not "high"
        a -= np.nanmin(a)   # reference each z-slab's own conditional minimum to 0
        A[iz] = a

    fig, ax = plt.subplots(figsize=(7, 5))
    zc = 0.5 * (z_bins[:-1] + z_bins[1:])
    lc = 0.5 * (lat_bins[:-1] + lat_bins[1:])
    pcm = ax.pcolormesh(zc, lc, A.T, shading="nearest", cmap="viridis")
    fig.colorbar(pcm, ax=ax, label="A(lateral | z), kJ/mol (per-z-slab reference, NOT a global PMF)")
    ax.set_xlabel("puller-reference height separation z (nm)")
    ax.set_ylabel("lateral distance from reference (nm)")
    ax.set_title(f"D1: {ff_name}, conditional free energy A(lateral|z)\n"
                 f"grey/blank = unsampled at this z (no data, not high free energy)")
    ax.set_facecolor("lightgrey")
    fig.tight_layout()
    fig.savefig(out_dir / "D1_lateral_given_z.png", dpi=150)
    plt.close(fig)

    n_z_sampled = counts2d.shape[0] - len(unsampled_z_cols)
    basin_zmask = (zc > 0.3) & (zc < 0.7)  # near the intended 0.5 nm lattice site
    basin_sampled = counts2d[basin_zmask].sum() >= MIN_FRAMES_FOR_A_CELL
    if basin_sampled:
        near_site_lateral = all_lateral[(all_z > 0.3) & (all_z < 0.7)]
        has_basin_at_zero = np.median(near_site_lateral) < 0.3 if len(near_site_lateral) else False
        d1_verdict = (
            f"D1: near the intended site (z in [0.3, 0.7] nm) WAS sampled "
            f"({int(counts2d[basin_zmask].sum())} frames). Median lateral distance there: "
            f"{np.median(near_site_lateral):.3f} nm. "
            + ("A basin near lateral~0 IS present in the sampled data: the designated site "
               "looks like a real minimum and Phase 14's lateral cage should work."
               if has_basin_at_zero else
               "NO basin near lateral~0 in the sampled data: even where the molecule visited "
               "this height, it did not sit near the reference laterally. This does not by "
               "itself prove the site is not a minimum -- see the per-window residence-time "
               "(D3) and contact-geometry (D6) results below before concluding the tube needs "
               "rebuilding.")
        )
    else:
        d1_verdict = (
            "D1: the region near the intended site (z in [0.3, 0.7] nm) was NEVER SAMPLED with "
            "enough frames to condition on. The surface CANNOT DECIDE whether a basin exists "
            "there. This is the expected outcome given check_puller_stays_on_site.py's own "
            "finding that the puller left this region immediately in most windows, and it is a "
            "fine, honest result -- it is not evidence against a basin, only an absence of data."
        )
    report_lines.append(d1_verdict + "\n")
    report_lines.append(f"D1: {n_z_sampled}/{counts2d.shape[0]} height bins had >= "
                         f"{MIN_FRAMES_FOR_A_CELL} pooled frames and got a conditional profile; "
                         f"the rest are blank in the figure (unsampled, not high free energy).\n")

    # ---- D2: occupancy map --------------------------------------------
    fig, ax = plt.subplots(figsize=(7, 5))
    h = ax.hist2d(all_z, all_azimuth, bins=[60, 60], cmap="magma")
    fig.colorbar(h[3], ax=ax, label="frame count (pooled, all windows)")
    ax.set_xlabel("puller height along tube axis, z (nm, relative to reference)")
    ax.set_ylabel("puller azimuth about fitted tube axis (deg)")
    ax.set_title(f"D2: {ff_name}, occupancy of the puller on the tube surface (pooled)")
    fig.tight_layout()
    fig.savefig(out_dir / "D2_occupancy_map.png", dpi=150)
    plt.close(fig)
    azimuth_spread = float(np.std(all_azimuth))
    report_lines.append(
        f"D2: pooled azimuth std = {azimuth_spread:.1f} deg (full circle would approach "
        f"~104 deg std for a uniform distribution on [-180,180]). "
        + ("Occupancy is concentrated in azimuth: consistent with sliding along one groove/seam "
           "rather than wandering the whole circumference."
           if azimuth_spread < 70 else
           "Occupancy spans a wide azimuth range: consistent with the puller sampling multiple "
           "positions around the tube's circumference, not one fixed groove.") + "\n")

    # ---- D3: contact-partner residence time -----------------------------
    residence_report = []
    for wdir in windows:
        mask = np.array([w == wdir.name for w in all_window_name_for_frame])
        mols = np.array(all_nearest_mol)[mask]
        times = np.array(all_frame_time_ps)[mask]
        if len(mols) < 2:
            continue
        runs_ps = []
        run_start = 0
        for i in range(1, len(mols)):
            if mols[i] != mols[i - 1]:
                runs_ps.append(times[i - 1] - times[run_start])
                run_start = i
        runs_ps.append(times[-1] - times[run_start])
        residence_report.append((wdir.name, float(np.median(runs_ps)), float(np.mean(runs_ps)), len(runs_ps)))

    report_lines.append("D3: contact-partner residence time per window (median, mean, n_segments):")
    for name, med, mean, n in residence_report:
        report_lines.append(f"  {name:>8}: median {med:8.1f} ps, mean {mean:8.1f} ps, {n} segments")
    all_medians = [r[1] for r in residence_report]
    report_lines.append(
        f"\nD3 summary: median residence time across windows: {np.median(all_medians):.1f} ps. "
        + ("Short relative to the 25 ns production length: each window is averaging over MANY "
           "distinct contact states, so no amount of extra simulation length would make a "
           "single-window profile mean one well-defined thing -- that is a statement about the "
           "coordinate, not about sampling."
           if np.median(all_medians) < 2000 else
           "Long relative to a 25 ns production window: each window mostly holds one partner, "
           "so its profile is a genuine free energy of something -- just not of the thing it "
           "was labelled as.") + "\n")

    # ---- D4: pore check + hollowness --------------------------------------
    inner_wall_radius_nm = None
    for wdir in windows[:1]:
        pass  # radial density profile computed from ALL windows' restrained lattice below
    all_bb_radius = []
    for wdir in windows:
        u = mda.Universe(str(wdir / "umb.gro"), str(wdir / "umb.xtc"))
        bb = u.atoms[bb_idx]
        n_frames = len(u.trajectory)
        skip = int(n_frames * args.discard_fraction)
        axis_xy = axis_xy_per_window[wdir.name]
        for i, ts in enumerate(u.trajectory):
            if i < skip or (i - skip) % args.stride:
                continue
            xy = bb.positions[:, :2] / 10.0
            r = np.hypot(xy[:, 0] - axis_xy[0], xy[:, 1] - axis_xy[1])
            all_bb_radius.extend(r.tolist())
    all_bb_radius = np.array(all_bb_radius)
    inner_wall_radius_nm = float(np.percentile(all_bb_radius, 1))  # robust "innermost wall" estimate
    fraction_puller_inside = float(np.mean(all_radius < inner_wall_radius_nm))

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.hist(all_bb_radius, bins=60, color="steelblue")
    ax.axvline(inner_wall_radius_nm, color="red", linestyle="--",
               label=f"1st pctile = {inner_wall_radius_nm:.3f} nm")
    ax.set_xlabel("radial distance from backbone-fit axis (nm)")
    ax.set_ylabel("backbone bead count (pooled, all windows/frames)")
    ax.set_title(f"D4: {ff_name}, radial density of the tube's OWN backbone beads\n"
                 f"(axis fit to backbone rings only, not all beads)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / "D4_radial_density.png", dpi=150)
    plt.close(fig)

    has_pore = inner_wall_radius_nm > 0.30  # a real gap near the axis, not beads packed to r~0
    report_lines.append(
        f"D4: backbone-fit radial density -- 1st percentile radius {inner_wall_radius_nm:.3f} nm "
        f"(this is the honest replacement for the earlier, untrustworthy all-beads 0.15 nm number; "
        f"do not quote that number). "
        + (f"There IS a real gap near the axis: the tube has a genuine pore of radius roughly "
           f"{inner_wall_radius_nm:.2f} nm."
           if has_pore else
           "There is NO real gap near the axis: backbone beads sit close to the axis itself. "
           "This synthetic lattice is a solid fiber, not a hollow tube. Any write-up calling "
           "this object a 'tube' or comparing it to Anderson's water-pore crystal needs "
           "rewording -- see plan_FF_PMF.md S22.5.") + "\n")
    report_lines.append(
        f"D4: puller radius < inner-wall-radius in {100*fraction_puller_inside:.1f}% of frames "
        f"(fraction of frames the puller was inside the tube's own radial envelope).\n")

    # ---- D5: vacancy check --------------------------------------------
    frac_vacant = float(np.mean(d5_min_restrained_to_site > 0.5))
    report_lines.append(
        f"D5: closest restrained (non-puller) molecule to the reference site's own COM -- "
        f"median {np.nanmedian(d5_min_restrained_to_site):.3f} nm, "
        f"minimum observed {np.nanmin(d5_min_restrained_to_site):.3f} nm. "
        f"Site stayed empty (>0.5 nm clear) in {100*frac_vacant:.1f}% of frames. "
        + ("Position restraints held the site open as intended." if frac_vacant > 0.95 else
           "A restrained neighbour approached the site closer than 0.5 nm in a non-trivial "
           "fraction of frames -- check whether the restraints are doing their job before "
           "trusting that the site the coordinate points at still exists.") + "\n")

    # ---- D6: contact-geometry spread --------------------------------------
    in_contact = all_min_dist_to_any < CONTACT_DISTANCE_NM
    if in_contact.sum() >= 20:
        d_contact = all_min_dist_to_any[in_contact] * 1000  # nm -> pm, matching G7's own units
        p5, p95 = np.percentile(d_contact, [5, 95])
        report_lines.append(
            f"D6: minimum bead-bead contact distance, frames with any tube molecule < "
            f"{CONTACT_DISTANCE_NM} nm away ({int(in_contact.sum())}/{n_frames_total} frames): "
            f"5-95th percentile spread {p5:.0f}-{p95:.0f} pm (gate G7's own dimer numbers: "
            f"Martini 2.1-E 59-62 pm, stock Martini 3 139-252 pm). "
            + ("Narrow spread: one well-defined contact geometry." if (p95 - p5) < 100 else
               "Wide spread: many contact geometries averaged together -- a second, independent "
               "reason a one-dimensional profile built from these windows is uninterpretable.") + "\n")
    else:
        report_lines.append("D6: too few contact frames to report a spread.\n")

    report_path = out_dir / "report.txt"
    report_path.write_text("\n".join(report_lines))
    print(f"\nWrote {report_path}")
    print(f"Wrote figures to {out_dir}/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
