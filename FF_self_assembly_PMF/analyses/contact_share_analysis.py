#!/usr/bin/env python3
"""contact_share_analysis.py -- the single engine for every contact-share
figure and CSV in this fork (2026-08-20 extension, see code_changes.md and
update.md same date). Everything else that produces a contact-share number
calls into this file; there is exactly one definition of the classification,
the contact-counting rule and the plot builders.

THE CLASSIFICATION (fixed once, used everywhere -- never redefine this
elsewhere). Every FF molecule is a dipeptide: 2 PHE residues, 8 peptide
beads, in the fixed order BB, SC1, SC2, SC3, BB, SC1, SC2, SC3. SC1 is the
Small ring bead bonded to the backbone ("inner ring"); SC2 and SC3 are the
two Tiny ring beads ("outer ring"). This gives six peptide-peptide SITE
pairs, which map one-to-one onto the six peptide-peptide terms the optimizer
trains under --group-scheme split:

  token        site pair              optimizer term        words
  SC1_SC1      SC1 <-> SC1            S_ring_S_ring          inner ring / inner ring
  SC1_SC23     SC1 <-> SC2,SC3        S_ring_T_ring          inner ring / outer ring
  SC23_SC23    SC2,SC3 <-> SC2,SC3    T_ring_T_ring          outer ring / outer ring
  SC1_BB       SC1 <-> BB             S_ring_backbone        inner ring / backbone
  SC23_BB      SC2,SC3 <-> BB         T_ring_backbone        outer ring / backbone
  BB_BB        BB <-> BB              backbone_backbone      backbone / backbone

Two coarse rollups, for continuity with every number already recorded in
this project (sidechain_backbone is the legacy pooled "SC<->BB share" that
opt_wet_m3.py::compute_contact_share_series has always logged; backbone_backbone
is already both fine and coarse and is never duplicated):

  sidechain_sidechain = SC1_SC1 + SC1_SC23 + SC23_SC23
  sidechain_backbone  = SC1_BB + SC23_BB

Counting rule, matching compute_contact_share_series exactly: a contact is a
bead pair within 0.65 nm, INTERMOLECULAR only (water is never selected at
all, so a peptide-water contact cannot appear here -- out of scope this
round, see plan section 9). For a same-pool pair (SC1_SC1, SC23_SC23,
BB_BB) only left_idx < right_idx is kept; for a cross-pool pair the two
index arrays are disjoint, so capped_distance already returns each physical
pair once and must NOT be halved.

Two estimators (not the same thing -- see report/context for why):
  ratio_of_means  = sum_frames(count_pair) / sum_frames(count_total)   (default, plotted)
  mean_of_ratios  = mean over frames of (count_pair / count_total), with
                    0 substituted for a frame with zero total contacts --
                    this is what opt_wet_m3.py's own sc_bb_share computes,
                    used only for the A2 cross-check against its logged
                    values, never plotted.

Molecule identity: molecule_id = peptide_atom.resindices // 2, after
selecting "name BB or name SC1 or name SC2 or name SC3". Verified against
every family this script touches; ASSERTED at runtime (classify_peptide_atoms)
rather than trusted, because a silent violation would misclassify every
contact in the run. NEVER classify by atoms.types -- a bare .gro topology
(MDAnalysis cannot read GROMACS-2026 tpx v138) invents types from the first
letters of atom names, so "type S"/"type T" would silently merge SC1 with
BB-less nonsense. Classify by name only, always.

Three modes:
  --mode trajectory --topology T --trajectory X --out-dir D [--label L] [--stride N]
      One simulation. Writes the section-4.2 file set into --out-dir:
      contact_share_last_frame_by_pair_percentage.png,
      contact_share_vs_frame_<pair>_percentage.png (x6),
      contact_share_vs_frame_all_pairs_{percentage,count}.png,
      contact_share_by_frame.csv,
      contact_share_last_frame.csv, contact_share_provenance.json.
      ⚑ Since 2026-09-13 (user) the all-pairs figure is the only COUNT figure, and no figure
      carries a title. Every count is still in the two CSVs.

  --mode replot --out-dir D [--label L]
      Redraws the trajectory-mode figures from the CSVs and provenance already in D, with no
      trajectory and no MDAnalysis frame loop. Never rewrites a CSV or the provenance file.

  --mode optimizer-run --run-dir R [--stride N] [--systems ...] [--force]
      Walks ref_traj/iter<N>/<System>/<T>K/<window>/ -- which only exist at
      RESAMPLE iterations, so between resamples no new frames exist and this
      script cannot and does not interpolate -- and writes the section-4.1
      CSVs, figures and provenance file into <run_dir>/analysis/overview/contact_share/
      (one level down since 2026-09-13, user: the folder name a held-out test uses). It
      refuses to start while a pre-2026-09-13 CSV still sits in analysis/overview/ itself,
      because it would recompute every cached iteration beside it. The legacy-log
      figure contact_share_sidechain_backbone_<System>.png is NOT written
      here -- it reads log/contact_share.txt directly and lives in
      plot_pmf_iteration.py instead, which adds no NEW
      trajectory-reading dependency of its own (see that file's module
      docstring for why it was already MDAnalysis-dependent regardless).

Cache: skip any (run, system, iteration) already present in
contact_share_by_pair_<System>.csv unless --force; both CSVs are written
incrementally so an interrupted run resumes.

Usage:
  python contact_share_analysis.py --mode trajectory --topology md.tpr \\
      --trajectory md.xtc --out-dir <sim_dir>/analysis/contact_share
  python contact_share_analysis.py --mode optimizer-run --run-dir output/<run>
"""
from __future__ import annotations

import argparse
import collections
import concurrent.futures
import csv
import json
import sys
import time
from pathlib import Path

import numpy as onp

try:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except ImportError:
    plt = None

import MDAnalysis as mda
from MDAnalysis.lib.distances import capped_distance

# Reuse load_system_configs/parse_params/parse_n_ref_states/window_name_to_r0/
# DIMER_SYSTEM_NAME from plot_pmf_iteration.py rather than re-typing them --
# this is the fix for the exact bug code_changes.md 2026-08-12 records
# (reading fit_range_nm from params.txt's global CLI echo instead of each
# system's own target YAML). plot_pmf_iteration.py is ALREADY MDAnalysis-
# dependent (it imports opt_wet_m3.py, which imports MDAnalysis at module
# level -- see that file's own docstring), so importing it from here adds no
# new dependency either way.
#
# The classification table and the itp/subtitle helpers live in
# contact_share_common.py -- "one definition of the classification" taken
# literally, shared with plot_pmf_iteration.py. contact_share_common.py is
# kept standard-library-only on its own merits (small, easy to reuse
# anywhere); plot_pmf_iteration.py cannot import THIS file directly only
# because that would be a circular import (this file already imports
# plot_pmf_iteration.py), not because of any MDAnalysis constraint.
_ANALYSES_DIR = Path(__file__).resolve().parent
if str(_ANALYSES_DIR) not in sys.path:
    sys.path.insert(0, str(_ANALYSES_DIR))
import plot_pmf_iteration as ppi
from contact_share_common import (
    CUTOFF_NM, PAIR_TOKENS, PAIR_POOLS, PAIR_WORDS, ROLLUP_MEMBERS, ROLLUP_WORDS,
    find_itp_near, read_bead_types_from_itp, subtitle_from_bead_types, two_line_pair_label,
    get_pair_or_rollup_share, load_pooled_csv,
)

SCRIPT_VERSION = "2026-08-20"

CUTOFF_ANGSTROM = 10.0 * CUTOFF_NM
PEPTIDE_SELECTION = "name BB or name SC1 or name SC2 or name SC3"
PAIR_INDEX = {token: i for i, token in enumerate(PAIR_TOKENS)}


# ----------------------------------------------------------------------
# Topology loading, with the tpx-138 / .gro fallback trap (section 2.4).
# ----------------------------------------------------------------------

# --------------------------------------------------------------------------
# The Martini 2.1-E reference series, for the per-pair vs-frame figures
# (user, 2026-08-23). Read from the panel run's own contact-share CSV -- never
# recomputed here, so the reference curve and the reference row of
# output/contact_share_vs_reference_*.csv can never disagree.
#
# The x axes line up by construction: every simulation in this fork is 800 FF
# molecules for 1.25 us written every 1.25 ns, 1001 frames. The loader asserts
# it rather than assuming it.
# --------------------------------------------------------------------------
REFERENCE_CSV = (Path(__file__).resolve().parent.parent / "output" / "sixff_panel_800mol"
                 / "run5_martini21E" / "analysis" / "contact_share" / "contact_share_by_frame.csv")
REFERENCE_NAME = "Martini 2.1-E reference"


def load_reference_series():
    """{'time_ns': [...], 'percentage': {token: [...]}, 'count': {token: [...]}}
    or None when the reference has not been analysed yet."""
    if not REFERENCE_CSV.exists():
        return None
    import csv as _csv
    times, pct, cnt = [], {t: [] for t in PAIR_TOKENS}, {t: [] for t in PAIR_TOKENS}
    with open(REFERENCE_CSV) as fh:
        for row in _csv.DictReader(fh):
            times.append(float(row["time_ns"]))
            total = sum(float(row[t]) for t in PAIR_TOKENS)
            for t in PAIR_TOKENS:
                c = float(row[t])
                cnt[t].append(c)
                pct[t].append(100.0 * c / total if total > 0 else 0.0)
    return {"time_ns": times, "percentage": pct, "count": cnt}


def load_universe_with_fallback(topology_path, trajectory_path):
    """Try the given topology as-is; if it is a .tpr and MDAnalysis cannot
    parse it (GROMACS 2026.0 writes tpx version 138, which MDAnalysis 2.10
    cannot read), fall back to a sibling .gro in the same directory. Returns
    (universe, topology_path_actually_used, fallback_was_used)."""
    topology_path = Path(topology_path)
    trajectory_path = Path(trajectory_path)
    try:
        universe = mda.Universe(str(topology_path), str(trajectory_path))
        return universe, str(topology_path), False
    except Exception as exc:
        if topology_path.suffix != ".tpr":
            raise
        fallback = None
        for candidate_name in ("eq.gro", "md.gro", "em2.gro", "em.gro", "md_input.gro"):
            candidate = topology_path.parent / candidate_name
            if candidate.exists():
                fallback = candidate
                break
        if fallback is None:
            raise ValueError(
                f"{topology_path} could not be parsed by MDAnalysis ({exc}) and no .gro fallback "
                f"(eq.gro/md.gro/em2.gro/em.gro/md_input.gro) was found beside it"
            ) from exc
        universe = mda.Universe(str(fallback), str(trajectory_path))
        return universe, str(fallback), True


# ----------------------------------------------------------------------
# Site classification (section 2.5). Fail loudly on any violation -- a
# silent one would misclassify every contact in the run.
# ----------------------------------------------------------------------

def classify_peptide_atoms(universe):
    peptide_atoms = universe.select_atoms(PEPTIDE_SELECTION)
    n_atoms = peptide_atoms.n_atoms
    if n_atoms == 0 or n_atoms % 8 != 0:
        raise AssertionError(
            f"Peptide selection {PEPTIDE_SELECTION!r} returned {n_atoms} atoms -- expected a nonzero "
            "multiple of 8 (BB, SC1, SC2, SC3 x 2 residues per FF dipeptide)"
        )
    names = onp.asarray(peptide_atoms.names)
    resindices = onp.asarray(peptide_atoms.resindices)
    molecule_id = resindices // 2
    n_molecules = n_atoms // 8

    unique_ids, counts = onp.unique(molecule_id, return_counts=True)
    if len(unique_ids) != n_molecules or not onp.all(counts == 8):
        bad_counts = sorted(set(int(c) for c in counts))
        raise AssertionError(
            f"molecule_id = resindices // 2 did not produce {n_molecules} groups of exactly 8 peptide "
            f"beads each (found {len(unique_ids)} groups; distinct group sizes seen: {bad_counts}) -- "
            "the dipeptide invariant (BB,SC1,SC2,SC3 x2 residues per molecule) is violated for this "
            "topology; refusing to classify contacts against a wrong molecule grouping"
        )
    expected_name_counts = collections.Counter({"BB": 2, "SC1": 2, "SC2": 2, "SC3": 2})
    for mol in unique_ids:
        mask = molecule_id == mol
        n_residues = len(onp.unique(resindices[mask]))
        if n_residues != 2:
            raise AssertionError(f"molecule {int(mol)} spans {n_residues} residues, expected exactly 2")
        got = collections.Counter(names[mask].tolist())
        if got != expected_name_counts:
            raise AssertionError(
                f"molecule {int(mol)} atom-name pattern is {dict(got)}, expected {dict(expected_name_counts)} "
                "-- classify_peptide_atoms refuses to proceed on a non-dipeptide molecule"
            )

    local_index = onp.arange(n_atoms)
    pools = {
        "SC1": local_index[names == "SC1"],
        "SC23": local_index[(names == "SC2") | (names == "SC3")],
        "BB": local_index[names == "BB"],
    }
    return peptide_atoms, molecule_id, pools, int(n_molecules)


# ----------------------------------------------------------------------
# Per-frame contact counting -- mirrors opt_wet_m3.py::compute_contact_share_series
# byte-for-byte in structure (same capped_distance + dedup + intermolecular
# filter pattern), generalized from its 3-pool (sc_sc/sc_bb/bb_bb) split to
# the 6-pair SC1/SC2,SC3/BB split (section 3).
# ----------------------------------------------------------------------

def count_frame_pairs(positions, box, pools, molecule_id):
    counts = {}
    for token in PAIR_TOKENS:
        left_name, right_name, self_pair = PAIR_POOLS[token]
        left = pools[left_name]
        right = pools[right_name]
        if len(left) == 0 or len(right) == 0:
            counts[token] = 0
            continue
        rel_pairs = capped_distance(
            positions[left], positions[right],
            max_cutoff=CUTOFF_ANGSTROM, box=box, return_distances=False,
        )
        if len(rel_pairs) == 0:
            counts[token] = 0
            continue
        left_idx = left[rel_pairs[:, 0]]
        right_idx = right[rel_pairs[:, 1]]
        keep = molecule_id[left_idx] != molecule_id[right_idx]
        if self_pair:
            keep &= left_idx < right_idx
        counts[token] = int(keep.sum())
    return counts


def compute_pair_matrix(universe, peptide_atoms, molecule_id, pools, stride=1, last_n=None):
    """Returns (frame_numbers, times_ns_or_None, counts_matrix[n_frames, 6]).
    last_n takes the LAST n_ref_states frames (optimizer-run mode, matching
    process_ff_sim's own positions[-system_n_ref_states:] slice exactly --
    required for the A2 cross-check); stride subsamples the whole trajectory
    (trajectory mode). The two are mutually exclusive."""
    trajectory = universe.trajectory
    n_total = len(trajectory)
    if last_n is not None:
        if last_n > n_total:
            raise ValueError(f"Requested last {last_n} frames but the trajectory only has {n_total}")
        frame_iterable = trajectory[n_total - last_n:n_total]
    else:
        frame_iterable = trajectory[::stride]

    try:
        dt_ps = float(trajectory.dt)
    except Exception:
        dt_ps = None

    frame_numbers = []
    times_ns = []
    rows = []
    for ts in frame_iterable:
        positions = onp.asarray(peptide_atoms.positions, dtype=onp.float64)
        box = onp.asarray(ts.dimensions, dtype=onp.float64)
        counts = count_frame_pairs(positions, box, pools, molecule_id)
        rows.append([counts[token] for token in PAIR_TOKENS])
        frame_numbers.append(int(ts.frame))
        times_ns.append(float(ts.time) / 1000.0 if dt_ps is not None else None)

    counts_matrix = onp.asarray(rows, dtype=onp.int64) if rows else onp.zeros((0, len(PAIR_TOKENS)), dtype=onp.int64)
    return frame_numbers, times_ns, counts_matrix


# ----------------------------------------------------------------------
# The two estimators (module docstring / section 3).
# ----------------------------------------------------------------------

def estimator_ratio_of_means(counts_matrix):
    """sum_frames(count_pair) / sum_frames(count_total) -- the default,
    plotted estimator. Returns {token: fraction}."""
    if counts_matrix.shape[0] == 0:
        return {token: float("nan") for token in PAIR_TOKENS}
    sum_counts = counts_matrix.sum(axis=0)
    sum_total = float(sum_counts.sum())
    if sum_total <= 0:
        return {token: 0.0 for token in PAIR_TOKENS}
    return {token: float(sum_counts[i]) / sum_total for i, token in enumerate(PAIR_TOKENS)}


def estimator_mean_of_ratios(counts_matrix):
    """mean over frames of (count_pair / count_total), 0 substituted for a
    frame with zero total contacts -- reproduces opt_wet_m3.py's own
    sc_bb_share exactly when applied to the sidechain_backbone rollup, which
    is the A2 cross-check. Returns ({token: fraction}, n_frames_with_zero_contacts)."""
    n_frames = counts_matrix.shape[0]
    if n_frames == 0:
        return {token: float("nan") for token in PAIR_TOKENS}, 0
    totals = counts_matrix.sum(axis=1).astype(onp.float64)
    n_zero_frames = int((totals == 0).sum())
    safe_totals = onp.maximum(totals, 1.0)
    per_frame_shares = onp.where(totals[:, None] > 0, counts_matrix / safe_totals[:, None], 0.0)
    means = per_frame_shares.mean(axis=0)
    return {token: float(means[i]) for i, token in enumerate(PAIR_TOKENS)}, n_zero_frames


def rollup_counts_matrix(counts_matrix):
    out = {}
    for rollup, members in ROLLUP_MEMBERS.items():
        idx = [PAIR_INDEX[m] for m in members]
        out[rollup] = counts_matrix[:, idx].sum(axis=1) if counts_matrix.shape[0] else onp.zeros(0, dtype=onp.int64)
    return out


# find_itp_near / read_bead_types_from_itp / subtitle_from_bead_types /
# two_line_pair_label (section 4.4) now live in contact_share_common.py,
# imported at the top of this file -- shared with plot_pmf_iteration.py.


# ----------------------------------------------------------------------
# --mode trajectory: one simulation -> section 4.2 outputs.
# ----------------------------------------------------------------------

def write_trajectory_figures(out_dir, label, bead_types, frame_numbers, times_ns,
                             counts_matrix, last_counts, stride):
    """Draw the trajectory-mode figures from the pair counts alone.

    Shared by --mode trajectory and --mode replot, so a redraw from the CSVs is the same drawing.
    Writes contact_share_last_frame_by_pair_percentage.png, contact_share_vs_frame_<pair>_percentage.png
    (x6, each against the Martini 2.1-E reference) and contact_share_vs_frame_all_pairs_{percentage,count}.png.
    The all-pairs figure is the only COUNT figure and no figure has a title (user, 2026-09-13).
    Returns the number of figures written.
    """
    if plt is None:
        print("matplotlib not available -- figures skipped")
        return 0
    out_dir = Path(out_dir)
    totals = counts_matrix.sum(axis=1) if counts_matrix.shape[0] else onp.zeros(0, dtype=onp.int64)
    last_total = sum(last_counts.values())

    # Relaxed 2026-08-24 at the user's request: this used to require an exact frame-
    # COUNT match, which rejected every run longer or shorter than the reference's own
    # 1.25 us / 1001 frames outright. Both curves are plotted against real simulation time,
    # so two series of different lengths overlay validly; what still matters is that this
    # run's own x axis is time, not a frame-index fallback.
    reference = load_reference_series()
    has_time_axis = bool(times_ns) and all(t is not None for t in times_ns)
    if reference is not None and not has_time_axis:
        print("NOTE: this run has no simulation-time axis (frame-index fallback) -- "
              "reference curve omitted, since comparing by frame index across "
              "differently sampled runs would be meaningless")
        reference = None
    elif reference is not None and len(reference["time_ns"]) != counts_matrix.shape[0]:
        print(f"NOTE: reference spans {reference['time_ns'][-1]:.1f} ns ({len(reference['time_ns'])} "
              f"frames), this run spans {times_ns[-1]:.1f} ns ({counts_matrix.shape[0]} frames) -- "
              "reference curve overlaid on its own (shorter) time range, not omitted")

    SHARE_AXIS = "contact share (%)\n(intermolecular peptide-peptide pairs within 0.65 nm)"
    COUNT_AXIS = "contact count\n(intermolecular peptide-peptide pairs within 0.65 nm)"

    def series_for(i, kind):
        if kind == "percentage":
            return [(100.0 * counts_matrix[j, i] / totals[j] if totals[j] > 0 else 0.0)
                    for j in range(counts_matrix.shape[0])]
        return [float(counts_matrix[j, i]) for j in range(counts_matrix.shape[0])]

    x_vals = times_ns if has_time_axis else frame_numbers
    x_label = "simulation time (ns)" if has_time_axis else f"frame index (stride {stride})"
    colors = plt.cm.tab10(onp.linspace(0, 1, len(PAIR_TOKENS)))
    n_written = 0

    # contact_share_last_frame_by_pair_percentage.png -- bar chart
    fig, ax = plt.subplots(figsize=(9.6, 5.0))
    values = [100.0 * last_counts[t] / last_total if last_total > 0 else 0.0 for t in PAIR_TOKENS]
    ax.bar(range(len(PAIR_TOKENS)), values, color=colors)
    ax.set_xticks(range(len(PAIR_TOKENS)))
    ax.set_xticklabels([two_line_pair_label(t, bead_types) for t in PAIR_TOKENS], fontsize=8)
    ax.set_ylabel(SHARE_AXIS)
    fig.tight_layout()
    fig.savefig(out_dir / "contact_share_last_frame_by_pair_percentage.png", dpi=180)
    plt.close(fig)
    n_written += 1

    # contact_share_vs_frame_<pair>_percentage.png x6, each against the Martini 2.1-E
    # reference as a green dashed line (user 3.1). The all-pairs figure below does not
    # get the reference: twelve curves on one axis would be unreadable.
    for i, token in enumerate(PAIR_TOKENS):
        fig, ax = plt.subplots(figsize=(7.6, 4.6))
        if reference is not None:
            ax.plot(reference["time_ns"], reference["percentage"][token],
                    color="tab:green", linestyle="--", linewidth=1.4,
                    label=REFERENCE_NAME)
        ax.plot(x_vals, series_for(i, "percentage"), color="tab:blue", linewidth=1.4,
                label=label)
        ax.set_xlabel(x_label)
        ax.set_ylabel(f"{token} {SHARE_AXIS}")
        if reference is not None:
            ax.legend(frameon=False, fontsize=8.5)
        fig.tight_layout()
        fig.savefig(out_dir / f"contact_share_vs_frame_{token}_percentage.png", dpi=180)
        plt.close(fig)
        n_written += 1

    # contact_share_vs_frame_all_pairs_{percentage,count}.png
    for kind, axis_label in (("percentage", SHARE_AXIS), ("count", COUNT_AXIS)):
        fig, ax = plt.subplots(figsize=(8.6, 5.0))
        for i, token in enumerate(PAIR_TOKENS):
            ax.plot(x_vals, series_for(i, kind), label=f"{token} ({PAIR_WORDS[token]})", linewidth=1.1)
        ax.set_xlabel(x_label)
        ax.set_ylabel(axis_label)
        ax.legend(frameon=False, fontsize=7, loc="center left", bbox_to_anchor=(1.0, 0.5))
        fig.tight_layout()
        fig.savefig(out_dir / f"contact_share_vs_frame_all_pairs_{kind}.png", dpi=180, bbox_inches="tight")
        plt.close(fig)
        n_written += 1

    print(f"Wrote {n_written} figures to {out_dir} (8 percentage + 1 all-pairs count)")
    return n_written


def run_trajectory_mode(args):
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    provenance_path = out_dir / "contact_share_provenance.json"
    if provenance_path.exists() and not args.force:
        print(f"cache hit: {provenance_path} already exists (pass --force to recompute) -- skipping")
        return

    label = args.label or out_dir.parent.name
    t_start = time.time()

    universe, topology_used, fallback_used = load_universe_with_fallback(args.topology, args.trajectory)
    peptide_atoms, molecule_id, pools, n_molecules = classify_peptide_atoms(universe)

    itp_path = Path(args.itp) if args.itp else find_itp_near(Path(args.topology))
    bead_types = read_bead_types_from_itp(itp_path) if itp_path else {}
    subtitle = subtitle_from_bead_types(bead_types)

    n_frames_total = len(universe.trajectory)
    frame_numbers, times_ns, counts_matrix = compute_pair_matrix(
        universe, peptide_atoms, molecule_id, pools, stride=args.stride
    )
    try:
        dt_ps = float(universe.trajectory.dt)
    except Exception:
        dt_ps = None
    total_span_ns = (n_frames_total - 1) * dt_ps / 1000.0 if dt_ps else None

    # --- contact_share_by_frame.csv ---
    by_frame_path = out_dir / "contact_share_by_frame.csv"
    totals = counts_matrix.sum(axis=1) if counts_matrix.shape[0] else onp.zeros(0, dtype=onp.int64)
    rollups = rollup_counts_matrix(counts_matrix)
    with open(by_frame_path, "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            ["frame", "time_ns"] + PAIR_TOKENS + ["sidechain_sidechain", "sidechain_backbone", "total"]
            + [f"{token}_share_fraction" for token in PAIR_TOKENS]
            + [f"{token}_share_percent" for token in PAIR_TOKENS]
        )
        for i, frame in enumerate(frame_numbers):
            row_counts = counts_matrix[i].tolist()
            total = int(totals[i])
            # Full precision on the fraction columns (A3: the six shares
            # must sum to 1 within 1e-9) -- the percent columns are a
            # rounded display convenience only, never used for that check.
            frac_shares = [(row_counts[j] / total if total > 0 else 0.0) for j in range(len(PAIR_TOKENS))]
            writer.writerow(
                [frame, times_ns[i]] + row_counts
                + [int(rollups["sidechain_sidechain"][i]), int(rollups["sidechain_backbone"][i]), total]
                + frac_shares
                + [round(s * 100, 4) for s in frac_shares]
            )
    print(f"Wrote {by_frame_path} ({len(frame_numbers)} frames, stride={args.stride})")

    # --- contact_share_last_frame.csv (also reproduces the A1 table) ---
    last_frame_numbers, last_times_ns, last_matrix = compute_pair_matrix(
        universe, peptide_atoms, molecule_id, pools, last_n=1
    )
    last_counts = {token: int(last_matrix[0, i]) for i, token in enumerate(PAIR_TOKENS)}
    last_total = sum(last_counts.values())
    last_frame_path = out_dir / "contact_share_last_frame.csv"
    with open(last_frame_path, "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["pair", "words", "count", "share_fraction", "share_percent"])
        for token in PAIR_TOKENS:
            # share_fraction is full precision (A3: the six shares must sum
            # to 1 within 1e-9); share_percent is a rounded display value.
            share = last_counts[token] / last_total if last_total > 0 else 0.0
            writer.writerow([token, PAIR_WORDS[token], last_counts[token], share, round(share * 100, 4)])
        writer.writerow(["TOTAL", "", last_total, 1.0 if last_total > 0 else 0.0, 100.0])
    print(f"Wrote {last_frame_path}")

    # --- figures ---
    # --notes stays in the provenance file: no figure carries a title or a caption line.
    write_trajectory_figures(out_dir, label, bead_types, frame_numbers, times_ns,
                             counts_matrix, last_counts, args.stride)

    # --- provenance ---
    provenance = {
        "script_version": SCRIPT_VERSION,
        "mode": "trajectory",
        "label": label,
        "topology_requested": str(args.topology),
        "topology_used": topology_used,
        "topology_fallback_used": fallback_used,
        "trajectory": str(args.trajectory),
        "itp_used": str(itp_path) if itp_path else None,
        "bead_types": bead_types,
        "subtitle": subtitle,
        "n_molecules": n_molecules,
        "n_frames_total": n_frames_total,
        "n_frames_used": len(frame_numbers),
        "stride": args.stride,
        "cutoff_nm": CUTOFF_NM,
        "trajectory_dt_ps": dt_ps,
        "total_span_ns": total_span_ns,
        "pair_definitions": PAIR_POOLS,
        "rollup_definitions": ROLLUP_MEMBERS,
        "last_frame_counts": last_counts,
        "last_frame_total": last_total,
        "elapsed_seconds": time.time() - t_start,
        "note": "peptide-peptide only, intermolecular only, water excluded from every selection -- "
                "peptide-water contact plots are out of scope this round.",
    }
    if args.notes:
        provenance["extra_notes"] = args.notes
    provenance_path.write_text(json.dumps(provenance, indent=2, default=str))
    print(f"Wrote {provenance_path}")


# ----------------------------------------------------------------------
# --mode optimizer-run: walks ref_traj/iter<N>/<System>/<T>K/<window>/ ->
# section 4.1 CSVs and figures in <run_dir>/analysis/overview/contact_share/.
# ----------------------------------------------------------------------

def discover_resample_iterations(run_dir):
    ref_traj_dir = run_dir / "ref_traj"
    iters = []
    for path in sorted(ref_traj_dir.glob("iter*")):
        if not path.is_dir():
            continue
        suffix = path.name[len("iter"):]
        if suffix.isdigit():
            iters.append((int(suffix), path))
    return sorted(iters)


def load_already_cached_iterations(csv_path):
    if not csv_path.exists():
        return set()
    cached = set()
    with open(csv_path, newline="") as handle:
        for row in csv.DictReader(handle):
            iter_str = row.get("iteration")
            if iter_str is not None and iter_str != "":
                cached.add(int(iter_str))
    return cached


def discover_itp_for_system(resample_iters, system):
    """The first FF_cg.itp found in any window of any resample iteration for
    this system -- every window carries its own copy (verified: ref_traj's
    window directories ship FF_cg.itp alongside md.tpr/md.xtc), so the first
    one found is representative of the whole run (bead types never change
    mid-run)."""
    for _iter_idx, iter_path in resample_iters:
        system_dir = iter_path / system
        if not system_dir.is_dir():
            continue
        for temp_dir in sorted(system_dir.iterdir()):
            if not temp_dir.is_dir():
                continue
            for window_dir in sorted(temp_dir.iterdir()):
                if not window_dir.is_dir() or not window_dir.name.startswith("w"):
                    continue
                candidate = window_dir / "FF_cg.itp"
                if candidate.exists():
                    return candidate
    return None


def process_one_window(window_dir, n_ref_states):
    """Loads one ref_traj window (md.tpr, falling back to eq.gro on a tpx
    read failure -- section 2.4) and returns the LAST n_ref_states frames'
    six-pair count matrix, matching process_ff_sim's own
    positions[-system_n_ref_states:] slice exactly (required for A2)."""
    tpr_path = window_dir / "md.tpr"
    traj_path = window_dir / "md.trr"
    if not traj_path.exists():
        traj_path = window_dir / "md.xtc"
    if not traj_path.exists():
        raise ValueError(f"Missing production trajectory in {window_dir}")

    universe, topology_used, fallback_used = load_universe_with_fallback(tpr_path, traj_path)
    peptide_atoms, molecule_id, pools, n_molecules = classify_peptide_atoms(universe)
    frame_numbers, _times_ns, counts_matrix = compute_pair_matrix(
        universe, peptide_atoms, molecule_id, pools, last_n=n_ref_states
    )
    return counts_matrix, topology_used, fallback_used, n_molecules


def run_optimizer_mode(args):
    run_dir = Path(args.run_dir).resolve()
    log_dir = run_dir / "log"
    overview_dir = run_dir / "analysis" / "overview"
    # Since 2026-09-13 (user) this mode writes one level down, in the folder name a held-out
    # test uses; plot_pmf_iteration.py reads the pooled CSV from the same place.
    contact_dir = overview_dir / ppi.CONTACT_SHARE_SUBDIR
    legacy = sorted(p.name for pattern in ("contact_share_by_pair_*.csv", "contact_share_pooled_*.csv",
                                           "contact_share_provenance.json")
                    for p in overview_dir.glob(pattern))
    if legacy:
        raise SystemExit(f"{overview_dir} still holds {legacy} from before 2026-09-13. Move every "
                         f"contact_share_* and contact_count_* file there into {contact_dir} first; "
                         f"otherwise the cache is not found and every iteration is recomputed beside it.")
    contact_dir.mkdir(parents=True, exist_ok=True)

    params = ppi.parse_params(log_dir / "params.txt")
    configs = ppi.load_system_configs(run_dir, params, no_target=True)
    n_ref_states_raw = ppi.parse_n_ref_states(params)

    resample_iters = discover_resample_iterations(run_dir)
    if not resample_iters:
        raise ValueError(f"No ref_traj/iter* directories found under {run_dir}")

    all_systems = sorted({system.name for _, iter_path in resample_iters for system in iter_path.iterdir() if system.is_dir()})
    if args.systems:
        wanted = set(s.strip() for s in args.systems.split(","))
        systems = [s for s in all_systems if s in wanted]
    else:
        systems = all_systems
    print(f"Run: {run_dir.name}  systems found: {all_systems}  processing: {systems}")

    provenance = {
        "script_version": SCRIPT_VERSION,
        "mode": "optimizer-run",
        "run_dir": str(run_dir),
        "systems_found": all_systems,
        "systems_processed": systems,
        "resample_iterations_found": [i for i, _ in resample_iters],
        "resample_iterations_processed": {},
        "stride_note": "optimizer-run mode always uses the LAST n_ref_states frames per window (stride is "
                        "not applied here) so the recomputation matches process_ff_sim exactly -- required "
                        "for the A2 cross-check against log/contact_share.txt.",
        "pair_definitions": PAIR_POOLS,
        "rollup_definitions": ROLLUP_MEMBERS,
        "cutoff_nm": CUTOFF_NM,
        "cache": {},
        "itp_used_by_system": {},
        "bead_types_by_system": {},
    }

    for system in systems:
        n_ref_states = n_ref_states_raw.get(system, n_ref_states_raw.get("__scalar__"))
        if n_ref_states is None:
            print(f"WARNING: no n_ref_states found for {system} in params.txt -- skipping")
            continue
        n_ref_states = int(n_ref_states)

        by_pair_path = contact_dir / f"contact_share_by_pair_{system}.csv"
        pooled_path = contact_dir / f"contact_share_pooled_{system}.csv"
        cached_iters = set() if args.force else load_already_cached_iterations(by_pair_path)

        by_pair_is_new = args.force or not by_pair_path.exists()
        pooled_is_new = args.force or not pooled_path.exists()
        by_pair_handle = open(by_pair_path, "w" if by_pair_is_new else "a", newline="")
        pooled_handle = open(pooled_path, "w" if pooled_is_new else "a", newline="")
        by_pair_writer = csv.writer(by_pair_handle)
        pooled_writer = csv.writer(pooled_handle)
        if by_pair_is_new:
            by_pair_writer.writerow(
                ["iteration", "window", "r0_nm", "pair", "count", "total",
                 "share_fraction", "share_percent",
                 "share_fraction_mean_of_ratios", "n_frames_used", "n_frames_with_zero_contacts",
                 "topology_used", "topology_fallback_used"]
            )
        if pooled_is_new:
            pooled_writer.writerow(
                ["iteration", "pair", "pooled_share_fraction", "pooled_share_percent",
                 "pooled_share_fraction_mean_of_ratios", "n_windows", "n_frames", "n_zero_frames"]
            )

        itp_path_for_system = discover_itp_for_system(resample_iters, system)
        provenance["itp_used_by_system"][system] = str(itp_path_for_system) if itp_path_for_system else None
        provenance["bead_types_by_system"][system] = (
            read_bead_types_from_itp(itp_path_for_system) if itp_path_for_system else {}
        )
        processed_this_system = []
        worst_a2_deviation = None

        # Parsed ONCE per system, not once per (iteration, pair) -- this file
        # only exists to feed the A2 cross-check (section 2.3/A2), never the
        # figures (those come from THIS script's own recomputed data).
        logged_contact_share_blocks = ppi.parse_contact_share(log_dir / "contact_share.txt")

        # get_pair_or_rollup_share is imported from contact_share_common.

        for iter_idx, iter_path in resample_iters:
            system_dir = iter_path / system
            if not system_dir.is_dir():
                continue
            if iter_idx in cached_iters:
                continue

            window_ratio_shares = {}   # window_name -> {token: fraction}
            window_mean_shares = {}    # window_name -> {token: fraction}
            window_r0 = {}
            window_n_frames = {}
            window_n_zero = {}
            iteration_temp_str = None

            # Collect every window this iteration needs FIRST, then dispatch
            # (serially, or across --workers processes -- windows are fully
            # independent, so this is the safe parallel granularity: one
            # window's trajectory load+count never touches another's).
            window_tasks = []  # (window_name, window_dir)
            for temp_dir in sorted(system_dir.iterdir()):
                if not temp_dir.is_dir():
                    continue
                iteration_temp_str = temp_dir.name.rstrip("K")
                for window_dir in sorted(temp_dir.iterdir()):
                    if window_dir.is_dir() and window_dir.name.startswith("w"):
                        window_tasks.append((window_dir.name, window_dir))

            window_results = {}  # window_name -> (counts_matrix, topology_used, fallback_used) or exception
            if args.workers > 1 and len(window_tasks) > 1:
                with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as pool:
                    futures = {
                        pool.submit(process_one_window, window_dir, n_ref_states): window_name
                        for window_name, window_dir in window_tasks
                    }
                    for future in concurrent.futures.as_completed(futures):
                        window_name = futures[future]
                        try:
                            counts_matrix, topology_used, fallback_used, _n_mol = future.result()
                            window_results[window_name] = (counts_matrix, topology_used, fallback_used)
                        except Exception as exc:
                            print(f"WARNING: {system}/iter{iter_idx}/{window_name} failed: {exc} -- skipping window")
            else:
                for window_name, window_dir in window_tasks:
                    try:
                        counts_matrix, topology_used, fallback_used, _n_mol = process_one_window(
                            window_dir, n_ref_states
                        )
                        window_results[window_name] = (counts_matrix, topology_used, fallback_used)
                    except Exception as exc:
                        print(f"WARNING: {system}/iter{iter_idx}/{window_name} failed: {exc} -- skipping window")

            for window_name, (counts_matrix, topology_used, fallback_used) in window_results.items():
                ratio_shares = estimator_ratio_of_means(counts_matrix)
                mean_shares, n_zero = estimator_mean_of_ratios(counts_matrix)
                r0 = ppi.window_name_to_r0(window_name)
                n_frames_used = counts_matrix.shape[0]
                totals = counts_matrix.sum(axis=1) if n_frames_used else onp.zeros(0, dtype=onp.int64)
                sum_counts = counts_matrix.sum(axis=0) if n_frames_used else onp.zeros(len(PAIR_TOKENS), dtype=onp.int64)
                sum_total = int(totals.sum())

                for i, token in enumerate(PAIR_TOKENS):
                    # share_fraction at full precision (A3: the six shares
                    # per window must sum to 1 within 1e-9); share_percent
                    # and the mean_of_ratios column are rounded display/
                    # cross-check values, never used for that sum check.
                    by_pair_writer.writerow(
                        [iter_idx, window_name, r0, token, int(sum_counts[i]), sum_total,
                         ratio_shares[token], round(ratio_shares[token] * 100, 4),
                         round(mean_shares[token], 8), n_frames_used, n_zero,
                         topology_used, fallback_used]
                    )

                window_ratio_shares[window_name] = ratio_shares
                window_mean_shares[window_name] = mean_shares
                window_r0[window_name] = r0
                window_n_frames[window_name] = n_frames_used
                window_n_zero[window_name] = n_zero
            by_pair_handle.flush()

            if not window_ratio_shares:
                continue

            temp_options = configs.get(system) or {}
            cfg = temp_options.get(iteration_temp_str) or next(iter(temp_options.values()), {})
            fit_lo = cfg.get("fit_lo", 0.45)
            fit_hi = cfg.get("fit_hi", 1.45)

            in_range = [name for name, r0 in window_r0.items() if fit_lo <= r0 <= fit_hi]
            all_tokens = PAIR_TOKENS + list(ROLLUP_MEMBERS.keys())
            for token in all_tokens:
                ratio_vals = [get_pair_or_rollup_share(window_ratio_shares, name, token) for name in in_range]
                mean_vals = [get_pair_or_rollup_share(window_mean_shares, name, token) for name in in_range]
                pooled_ratio = sum(ratio_vals) / len(ratio_vals) if ratio_vals else float("nan")
                pooled_mean = sum(mean_vals) / len(mean_vals) if mean_vals else float("nan")
                n_frames_sum = sum(window_n_frames[name] for name in in_range)
                n_zero_sum = sum(window_n_zero[name] for name in in_range)
                # pooled_share_fraction at full precision (A3: the six fine
                # pairs' pooled shares must sum to 1 within 1e-9 -- true
                # here since each window's own ratio-of-means shares sum to
                # 1 exactly, and the pool is a plain mean over windows).
                pooled_writer.writerow(
                    [iter_idx, token, pooled_ratio if pooled_ratio == pooled_ratio else "",
                     round(pooled_ratio * 100, 4) if pooled_ratio == pooled_ratio else "",
                     round(pooled_mean, 8) if pooled_mean == pooled_mean else "",
                     len(in_range), n_frames_sum, n_zero_sum]
                )

                if token == "sidechain_backbone":
                    logged = ppi.select_system(
                        logged_contact_share_blocks, system, iteration_temp_str or "303"
                    ).get(iter_idx)
                    if logged:
                        logged_vals = [v for name, v in logged.items() if fit_lo <= ppi.window_name_to_r0(name) <= fit_hi]
                        logged_pooled = sum(logged_vals) / len(logged_vals) if logged_vals else None
                        if logged_pooled is not None and pooled_mean == pooled_mean:
                            deviation = abs(pooled_mean - logged_pooled)
                            if worst_a2_deviation is None or deviation > worst_a2_deviation:
                                worst_a2_deviation = deviation

            pooled_handle.flush()
            processed_this_system.append(iter_idx)
            print(f"  {system} iter{iter_idx}: {len(window_ratio_shares)} windows processed")

        by_pair_handle.close()
        pooled_handle.close()
        provenance["resample_iterations_processed"][system] = processed_this_system
        provenance["cache"][system] = {"skipped_already_cached": sorted(cached_iters)}
        if worst_a2_deviation is not None:
            provenance.setdefault("a2_worst_deviation_sidechain_backbone", {})[system] = worst_a2_deviation
            print(f"  {system}: worst |mean_of_ratios(pooled) - log/contact_share.txt(pooled)| = {worst_a2_deviation:.3e}")

        plot_optimizer_run_system(contact_dir, system, by_pair_path, pooled_path)

    provenance_path = contact_dir / "contact_share_provenance.json"
    provenance_path.write_text(json.dumps(provenance, indent=2, default=str))
    print(f"Wrote {provenance_path}")


def plot_optimizer_run_system(contact_dir, system, by_pair_path, pooled_path):
    if plt is None:
        print("matplotlib not available -- skipping figures")
        return
    pooled = load_pooled_csv(pooled_path)
    if not pooled:
        print(f"No pooled data for {system} yet -- skipping its figures")
        return

    def finish(fig, ax, out_name, ylabel, title):
        ax.set_xlabel("optimizer iteration")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        fig.tight_layout()
        fig.savefig(contact_dir / out_name, dpi=180)
        plt.close(fig)

    # contact_share_sidechain_sidechain_<System>.png
    if "sidechain_sidechain" in pooled:
        series = pooled["sidechain_sidechain"]
        iters = sorted(series.keys())
        fig, ax = plt.subplots(figsize=(7.6, 4.6))
        ax.plot(iters, [series[i] * 100 for i in iters], marker="o", markersize=4, color="tab:orange")
        finish(fig, ax, f"contact_share_sidechain_sidechain_{system}.png",
               "sidechain<->sidechain contact share (%)\n(intermolecular peptide-peptide pairs within 0.65 nm)",
               f"{system}: pooled ring/ring contact share ({ROLLUP_WORDS['sidechain_sidechain']})")

    # contact_share_all_pairs_<System>.png
    fig, ax = plt.subplots(figsize=(8.6, 5.0))
    for token in PAIR_TOKENS:
        if token not in pooled:
            continue
        series = pooled[token]
        iters = sorted(series.keys())
        ax.plot(iters, [series[i] * 100 for i in iters], marker="o", markersize=3,
                label=f"{token} ({PAIR_WORDS[token]})", linewidth=1.1)
    ax.set_xlabel("optimizer iteration")
    ax.set_ylabel("contact share (%)\n(intermolecular peptide-peptide pairs within 0.65 nm)")
    ax.set_title(f"{system}: all six bead-pair contact shares, pooled over fit-range windows")
    ax.legend(frameon=False, fontsize=7, loc="center left", bbox_to_anchor=(1.0, 0.5))
    fig.tight_layout()
    fig.savefig(contact_dir / f"contact_share_all_pairs_{system}.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    # contact_share_<pair>_<System>.png x6
    for token in PAIR_TOKENS:
        if token not in pooled:
            continue
        series = pooled[token]
        iters = sorted(series.keys())
        fig, ax = plt.subplots(figsize=(7.6, 4.6))
        ax.plot(iters, [series[i] * 100 for i in iters], marker="o", markersize=4, color="tab:blue")
        finish(fig, ax, f"contact_share_{token}_{system}.png",
               f"{token} contact share (%)\n(intermolecular peptide-peptide pairs within 0.65 nm)",
               f"{system}: pooled {token} contact share ({PAIR_WORDS[token]})")

    print(f"Wrote figures for {system} to {contact_dir}")


# ----------------------------------------------------------------------

def run_replot_mode(args):
    """Redraw the trajectory-mode figures from contact_share_by_frame.csv,
    contact_share_last_frame.csv and contact_share_provenance.json already in --out-dir.

    Added 2026-09-13 so existing held-out tests could lose their titles and count figures
    without re-reading a trajectory. The counts are the integers the trajectory mode wrote,
    so the drawing is the same one. Nothing but PNGs is written.
    """
    out_dir = Path(args.out_dir)
    provenance = json.loads((out_dir / "contact_share_provenance.json").read_text())
    frame_numbers, times_ns, rows = [], [], []
    with open(out_dir / "contact_share_by_frame.csv", newline="") as handle:
        for row in csv.DictReader(handle):
            frame_numbers.append(int(row["frame"]))
            times_ns.append(None if row["time_ns"] in ("", "None") else float(row["time_ns"]))
            rows.append([int(row[token]) for token in PAIR_TOKENS])
    counts_matrix = (onp.asarray(rows, dtype=onp.int64) if rows
                     else onp.zeros((0, len(PAIR_TOKENS)), dtype=onp.int64))
    last_counts = {}
    with open(out_dir / "contact_share_last_frame.csv", newline="") as handle:
        for row in csv.DictReader(handle):
            if row["pair"] in PAIR_INDEX:
                last_counts[row["pair"]] = int(row["count"])
    if set(last_counts) != set(PAIR_TOKENS):
        raise SystemExit(f"{out_dir}: contact_share_last_frame.csv lacks pairs "
                         f"{sorted(set(PAIR_TOKENS) - set(last_counts))}")
    label = args.label or provenance.get("label") or out_dir.parent.name
    write_trajectory_figures(out_dir, label, provenance.get("bead_types") or {}, frame_numbers,
                             times_ns, counts_matrix, last_counts, int(provenance.get("stride") or 1))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mode", choices=["trajectory", "optimizer-run", "replot"], required=True)
    parser.add_argument("--topology", type=str, help="[trajectory mode] .tpr or .gro topology path")
    parser.add_argument("--trajectory", type=str, help="[trajectory mode] .xtc or .trr trajectory path")
    parser.add_argument("--out-dir", type=str, help="[trajectory and replot modes] output directory")
    parser.add_argument("--label", type=str, default=None, help="[trajectory and replot modes] simulation label, used in the legend")
    parser.add_argument("--itp", type=str, default=None, help="Explicit FF_cg.itp override for the bead-type subtitle")
    parser.add_argument("--stride", type=int, default=1, help="[trajectory mode] frame stride (default 1, every frame)")
    parser.add_argument("--run-dir", type=str, help="[optimizer-run mode] the run's output directory")
    parser.add_argument("--systems", type=str, default=None, help="[optimizer-run mode] comma-separated system filter")
    parser.add_argument("--workers", type=int, default=1,
                         help="[optimizer-run mode] parallel worker processes, one per window (default 1, "
                              "serial). Size this from live headroom -- never above the R5.4 ceiling.")
    parser.add_argument("--force", action="store_true", help="Recompute even if cached output already exists")
    parser.add_argument("--notes", type=str, default=None, help="Free-text note recorded in the provenance file")
    args = parser.parse_args()

    if args.mode == "trajectory":
        if not (args.topology and args.trajectory and args.out_dir):
            parser.error("--mode trajectory requires --topology, --trajectory and --out-dir")
        run_trajectory_mode(args)
    elif args.mode == "replot":
        if not args.out_dir:
            parser.error("--mode replot requires --out-dir")
        run_replot_mode(args)
    else:
        if not args.run_dir:
            parser.error("--mode optimizer-run requires --run-dir")
        run_optimizer_mode(args)


if __name__ == "__main__":
    main()
