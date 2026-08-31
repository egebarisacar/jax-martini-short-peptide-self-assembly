#!/usr/bin/env python3
"""V4 gate (plan_FF_PMF.md SS15.7), updated 2026-08-16 for the topology-exact
exclusion fix (Part XIII "S0"). Re-evaluate dimer-2p-200iter-adagrad's (formerly
phase6-dimer-2p-200iter, renamed 2026-08-26) own FINAL parameters, on that run's own final reference frames (ref_traj/iter199, the resample at
the run's own last iteration), under BOTH --group-scheme lumped and split.

The gate that matters (and that this script enforces) is now split == lumped: with the SAME
physical epsilon on every child of a parent, the split scheme must reproduce the (newly, correctly
computed) lumped depth exactly -- that is what actually proves the six new campaigns are
replications of their parents in a strictly larger parameter space, not a different experiment.

What this script no longer enforces as a gate, and why: it also reports the gap between the
recomputed lumped depth and phase6's own ORIGINAL logged number (6.5911 kJ/mol). That gap is now
EXPECTED to be nonzero and is not a bug -- phase6 (dimer-2p-200iter-adagrad) was run before the
exclusion fix, under the
over-broad "same molecule => always excluded" rule (report Part XIII measured this at ~10.85 kJ/mol
of wrongly-discarded energy on average across the 39-window dataset; here it is measured directly
via re-evaluation of that run's own frames). The gap is reported as a number, not asserted against a
tolerance, because it is a real, intended physics change, not a reproduction target.

No new simulation. Reuses this run's already-existing ref_traj/iter199 windows and its own logged
theta_ref (ref_traj/iter199/iter_params.txt, the scales GROMACS actually used to generate that
trajectory) and theta_final (log/group_scales.txt, Iteration 199).
"""
import sys
from pathlib import Path

import numpy as onp

FORK = Path(__file__).resolve().parent.parent
REPO = FORK.parent
sys.path.insert(0, str(FORK))

import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

import opt_wet_m3 as m
from observables import pmf as pmf_obs

RUN_DIR = FORK / "output" / "dimer_only" / "dimer-2p-200iter-adagrad"
# The LAST resample before (and including) iteration 199 -- verified from
# optimizer_iteration_timing.csv: iteration 199 itself has had_resample=yes,
# reference_iter_label=iter199 (NOT iter95 -- a plain `ls | tail` sorts
# directory names lexicographically, where "iter95" sorts after "iter199"
# even though 199 > 95 numerically; this cost one wasted run of this script).
REF_ITER_DIR = RUN_DIR / "ref_traj" / "iter199" / "FFdimer" / "303K"
PEPTIDE_ITP = FORK / "targets" / "ff_dimer_303K" / "FF_cg.itp"
TEMP = 303.0
KT = m.get_kt(TEMP)
UMBRELLA_K = 1000.0
FIT_LO, FIT_HI = 0.45, 1.45
PLATEAU_LO, PLATEAU_HI = 1.50, 1.75
GRID_SPACING = 0.05
N_REF_STATES = 1000
REPORTED_DEPTH = 6.5911  # log/pmf_depth.txt, Iteration 199

# theta_ref: the scales GROMACS actually used to generate ref_traj/iter199
# (read from that iteration's own iter_params.txt, not assumed). Since
# iteration 199 is the run's last iteration and it resampled at exactly that
# step, theta_ref == theta_final here.
THETA_REF_LUMPED = {
    "aromatic_aromatic": 1.4261607300281427,
    "aromatic_backbone": 1.379676630068539,
    "aromatic_water": 1.0,
    "backbone_water": 1.0,
    "backbone_backbone": 1.0,  # this group did not exist when phase6 ran; equivalent to unscaled
}
# theta_final: log/group_scales.txt, "Iteration 199:" (the run's own reported final answer).
THETA_FINAL_LUMPED = {
    "aromatic_aromatic": 1.4261607300281427,
    "aromatic_backbone": 1.379676630068539,
    "aromatic_water": 1.0,
    "backbone_water": 1.0,
    "backbone_backbone": 1.0,
}


def broadcast_to_split(theta_lumped):
    """Same physical value on every child of a parent (plan SS15.7 V4:
    'Set the split scales to the SAME parent values')."""
    return {group: theta_lumped[m.GROUP_PARENT_SPLIT[group]] for group in m.GROUP_ORDER_SPLIT}


def load_windows(args):
    window_dirs = sorted(p for p in REF_ITER_DIR.glob("w*p*") if p.is_dir())
    if not window_dirs:
        raise RuntimeError(f"No windows found under {REF_ITER_DIR}")

    base_lj_epsilons, base_lj_sigmas = m.utils.read_lj_params(
        fpath=FORK / "data" / "params" / "m3" / m.NONBONDED_FILE_NAME
    )
    base_lj_epsilons = onp.asarray(base_lj_epsilons)
    base_lj_sigmas = onp.asarray(base_lj_sigmas)

    per_window = []
    for wdir in window_dirs:
        centre = float(wdir.name[1:].replace("p", "."))
        positions, box_dimensions, _, atom_type_indices, selection_info = m.load_selected_reference_data(
            wdir / "eq.gro", wdir / "md.xtc", args, PEPTIDE_ITP
        )
        positions = positions[-N_REF_STATES:]
        box_dimensions = box_dimensions[-N_REF_STATES:]
        _, ref_energies = m.extract_energy_series(
            args["gromacs_path"], wdir / "md.edr", wdir / "md.tpr", "Potential",
            wdir / "check_v4_potential.xvg",
        )
        ref_energies = ref_energies[-N_REF_STATES:]
        n = min(positions.shape[0], len(ref_energies))
        positions, box_dimensions, ref_energies = positions[:n], box_dimensions[:n], ref_energies[:n]

        r_values = m.compute_pull_coordinate(positions, box_dimensions, selection_info)
        base_group_energies, _ = m.compute_group_base_energies(
            positions, box_dimensions, atom_type_indices, selection_info,
            base_lj_sigmas, base_lj_epsilons, args,
        )
        per_window.append({
            "name": wdir.name, "centre": centre,
            "r_values": jnp.asarray(r_values, dtype=jnp.float64),
            "base_group_energies": jnp.asarray(onp.asarray(base_group_energies), dtype=jnp.float64),
            "ref_energies": jnp.asarray(ref_energies, dtype=jnp.float64),
            "n_frames": n,
        })
    return per_window


def evaluate_depth(per_window, theta_ref, theta_final):
    theta_ref_vec = jnp.asarray([theta_ref[g] for g in m.GROUP_ORDER], dtype=jnp.float64)
    theta_final_vec = jnp.asarray([theta_final[g] for g in m.GROUP_ORDER], dtype=jnp.float64)
    beta = 1.0 / KT

    mu_list, var_list, nk_list, centres_list = [], [], [], []
    for w in per_window:
        ref_selected = jnp.dot(w["base_group_energies"], theta_ref_vec)
        ref_energy_corrections = w["ref_energies"] - ref_selected
        calc_energies = jnp.dot(w["base_group_energies"], theta_final_vec) + ref_energy_corrections
        diffs = calc_energies - w["ref_energies"]
        stable_diffs = diffs - jnp.min(diffs)
        boltzmann = jnp.exp(-beta * stable_diffs)
        weights = pmf_obs.normalize_weights(boltzmann)
        mu_k, var_k = pmf_obs.reweighted_moments(w["r_values"], weights)
        mu_list.append(mu_k)
        var_list.append(var_k)
        nk_list.append(float(w["n_frames"]))
        centres_list.append(w["centre"])

    mu_stack = jnp.stack(mu_list)
    var_stack = jnp.stack(var_list)
    nk_stack = jnp.asarray(nk_list, dtype=jnp.float64)
    centres_stack = jnp.asarray(centres_list, dtype=jnp.float64)

    grid_lo = min(FIT_LO, PLATEAU_LO, float(centres_stack.min()))
    grid_hi = max(FIT_HI, PLATEAU_HI, float(centres_stack.max()))
    grid_wide = jnp.asarray(onp.round(onp.arange(grid_lo, grid_hi + 1e-9, GRID_SPACING), 4), dtype=jnp.float64)

    w_theta_wide = pmf_obs.umbrella_integration_pmf(
        mu_stack, var_stack, nk_stack, centres_stack, grid_wide, UMBRELLA_K, KT, PLATEAU_LO, PLATEAU_HI,
    )
    depth, position = pmf_obs.depth_and_position(w_theta_wide, grid_wide, FIT_LO, FIT_HI)
    return float(depth), float(position)


def main():
    args = {
        "lj_cutoff_nm": 1.1, "pair_scope": "intermolecular",
        "peptide_selection": "name BB or name SC1 or name SC2 or name SC3",
        "aromatic_selection": "name SC1 or name SC2 or name SC3",
        "backbone_selection": "name BB",
        "water_selection": "name W or name SW or name TW or type W or type SW or type TW",
        "gromacs_path": "/home/go34rit/programs/gromacs-2025.3/bin/gmx_mpi",
    }

    print(f"Loading phase6's own ref_traj/iter95 windows from {REF_ITER_DIR} ...")
    m.configure_group_scheme("lumped")
    windows_lumped = load_windows(args)
    print(f"  {len(windows_lumped)} windows loaded (lumped scheme, {m.GROUP_ORDER})")
    depth_lumped, pos_lumped = evaluate_depth(windows_lumped, THETA_REF_LUMPED, THETA_FINAL_LUMPED)
    print(f"  lumped: depth = {depth_lumped:.4f} kJ/mol at r = {pos_lumped:.3f} nm "
          f"(phase6's own logged value: {REPORTED_DEPTH})")

    m.configure_group_scheme("split")
    windows_split = load_windows(args)
    print(f"  {len(windows_split)} windows loaded (split scheme, {m.GROUP_ORDER})")
    theta_ref_split = broadcast_to_split(THETA_REF_LUMPED)
    theta_final_split = broadcast_to_split(THETA_FINAL_LUMPED)
    depth_split, pos_split = evaluate_depth(windows_split, theta_ref_split, theta_final_split)
    print(f"  split:  depth = {depth_split:.4f} kJ/mol at r = {pos_split:.3f} nm")

    gap_from_original = depth_lumped - REPORTED_DEPTH
    err_split_vs_lumped = abs(depth_split - depth_lumped)
    print(f"\ndepth_lumped - phase6's own ORIGINAL reported {REPORTED_DEPTH} = {gap_from_original:+.4f} kJ/mol")
    print("  (NOT gated -- an expected, intended change: phase6 was computed under the pre-fix, "
          "over-broad 'same molecule => excluded' rule; this is the topology-exact rule instead. "
          "Reported so the size of the physics change is on record.)")
    print(f"\n|depth_split - depth_lumped| (BOTH under the new exclusion rule) = {err_split_vs_lumped:.5f} kJ/mol")
    print("  (gate: < 0.01 kJ/mol, plan SS15.7 V4 -- this is what actually proves split == lumped "
          "under a shared physical value, i.e. that the six new campaigns are replications)")

    passed = err_split_vs_lumped < 0.01
    print(f"\nV4 PASS? {passed}")
    if not passed:
        sys.exit(1)


if __name__ == "__main__":
    main()
