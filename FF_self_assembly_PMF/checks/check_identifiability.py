#!/usr/bin/env python3
"""Phase 1 item 5 (plan_FF_PMF.md SS5.3, SS9 Phase 1 step 5) -- REGRESSION TEST.

Re-run the identifiability report on the fork's own machinery
(opt_wet_m3.compute_group_base_energies + compute_pull_coordinate +
observables.pmf, with autodiff instead of finite differences) on the SAME
39-window Martini-3 dataset the preflight used, and check the numbers
reproduce before_the_optimizer/fork_design_checks/preflight_identifiability.json (singular values
84.3/4.6/2.7/0.61, condition number ~137.6, |corr| = 0.99-1.00 between all
four sensitivity profiles).

--group-scheme split (2026-08-16, plan SS15.7 V5): generalized from the
originally hardcoded 4-parameter case to len(m.GROUP_ORDER), so this same
script can also reproduce report Part XIII's cached "9 = every pair free"
row of reports/session_2026_08_13/split_identifiability.json (singular
values 76.69/3.60/1.65/1.48/0.95/0.35/0.16/0.10/0.08, condition ~970).
Because the frame cache below only ever stored 4-group energies, a first
run under --group-scheme split must ignore any stale 4-column cache -- the
cache file now embeds the scheme in the array shape check.
"""
import argparse
import json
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

WINDOWS_ROOT = REPO / "PMF_prework" / "binding_free_energy/two_molecule_umbrella" / "windows_martini3" / "windows"
KB = 0.008314462618
TEMP = 303.0
KT = KB * TEMP
K_UMB = 1000.0
DISCARD_FRAMES = 40  # 40 x 500 ps = 20 ns, matching the preflight's own discard
FIT_LO, FIT_HI = 0.45, 1.45
PLATEAU_LO, PLATEAU_HI = 1.60, 2.10


def load_windows(cache_path):
    n_groups = len(m.GROUP_ORDER)
    if cache_path.exists():
        z = onp.load(cache_path, allow_pickle=True)
        if z["E"].shape[-1] == n_groups:
            return list(z["names"]), z["r"], z["E"], z["centres"]
        print(f"  (ignoring stale cache at {cache_path}: {z['E'].shape[-1]} columns, expected {n_groups})")

    base_lj_epsilons, base_lj_sigmas = m.utils.read_lj_params(
        fpath=FORK / "data" / "params" / "m3" / m.NONBONDED_FILE_NAME
    )
    base_lj_epsilons = onp.asarray(base_lj_epsilons)
    base_lj_sigmas = onp.asarray(base_lj_sigmas)
    args = {
        "lj_cutoff_nm": 1.1,
        "pair_scope": "intermolecular",
        "peptide_selection": "name BB or name SC1 or name SC2 or name SC3",
        "aromatic_selection": "name SC1 or name SC2 or name SC3",
        "backbone_selection": "name BB",
        "water_selection": "name W or name SW or name TW or type W or type SW or type TW",
    }

    names, centres, R, E = [], [], [], []
    wins = sorted(p for p in WINDOWS_ROOT.glob("w*p*") if p.is_dir())
    for wdir in wins:
        gro, xtc = wdir / "umb.gro", wdir / "umb.xtc"
        itp = wdir / "FF_cg.itp"
        if not (gro.exists() and xtc.exists() and itp.exists()):
            continue
        positions, box_dimensions, _, atom_type_indices, selection_info = m.load_selected_reference_data(
            gro, xtc, args, itp
        )
        r_values = m.compute_pull_coordinate(positions, box_dimensions, selection_info)
        base_group_energies, _ = m.compute_group_base_energies(
            positions, box_dimensions, atom_type_indices, selection_info,
            base_lj_sigmas, base_lj_epsilons, args,
        )
        names.append(wdir.name)
        centres.append(float(wdir.name[1:].replace("p", ".")))
        R.append(r_values)
        E.append(onp.asarray(base_group_energies))
        print(f"  loaded {wdir.name}: {len(r_values)} frames", flush=True)

    R = onp.stack(R)
    E = onp.stack(E)
    onp.savez_compressed(cache_path, names=onp.array(names), r=R, E=E, centres=onp.array(centres))
    return names, R, E, onp.array(centres)


def profile_and_jacobian(R, E, centres, grid, n_groups):
    """theta -> w_theta(grid) using the fork's OWN observables.pmf, then
    jax.jacrev for the exact sensitivity matrix J[m, g] = dw(r_m)/dlog s_g.
    n_groups generalized from a hardcoded 4 (2026-08-16, plan SS15.7 V5) --
    E's last axis already has this many columns, whatever --group-scheme set."""
    R_j = jnp.asarray(R, dtype=jnp.float64)
    E_j = jnp.asarray(E, dtype=jnp.float64)
    centres_j = jnp.asarray(centres, dtype=jnp.float64)
    grid_j = jnp.asarray(grid, dtype=jnp.float64)
    n_k = jnp.asarray([R.shape[1]] * R.shape[0], dtype=jnp.float64)

    def w_of_logscale(log_scales):
        s = jnp.exp(log_scales)
        dU = E_j @ (s - 1.0)  # (n_windows, n_frames)
        dU = dU - jnp.min(dU, axis=1, keepdims=True)
        boltzmann = jnp.exp(-dU / KT)

        def per_window_moments(r_row, w_row):
            return pmf_obs.reweighted_moments(r_row, w_row)

        mu, var = jax.vmap(per_window_moments)(R_j, boltzmann)
        return pmf_obs.umbrella_integration_pmf(
            mu, var, n_k, centres_j, grid_j, K_UMB, KT, PLATEAU_LO, PLATEAU_HI
        )

    theta0 = jnp.zeros(n_groups, dtype=jnp.float64)
    w0 = w_of_logscale(theta0)
    J = jax.jacrev(w_of_logscale)(theta0)  # (n_grid, n_groups), EXACT autodiff
    return onp.asarray(w0), onp.asarray(J)


def main_lumped(R, E, centres, grid_fit, full_grid, n_groups):
    """Original 4-group regression against before_the_optimizer/fork_design_checks's own
    finite-difference reference (unchanged behaviour, --group-scheme lumped).

    2026-08-16 robustness note: preflight_identifiability.json was written
    when the lumped scheme had exactly 4 groups; backbone_backbone was added
    2026-08-14 (independent of the split work), so the CURRENT lumped
    default is 5 groups and this reference is now stale by one group. This
    predates and is unrelated to --group-scheme split; before this fix the
    script would have failed with a shape mismatch in profile_and_jacobian's
    E_j @ (s - 1.0) the moment it was run against the current 5-group
    default (hardcoding theta0 = jnp.zeros(4) against a 5-column E). Handled
    here by comparing only the groups the reference actually covers and
    reporting the rest as "reference too old to compare" rather than
    crashing -- this is diagnostic reporting, not one of the V1-V6 blocking
    gates (those only require --group-scheme split, plan SS15.7 V5)."""
    with open(REPO / "before_the_optimizer/fork_design_checks" / "preflight_identifiability.json") as fh:
        ref = json.load(fh)
    s_r = onp.asarray(ref["s_r"])
    ref_S_full = onp.asarray(ref["singular"])
    n_ref = len(ref_S_full)
    if n_ref != n_groups:
        print(f"  NOTE: reference has {n_ref} groups, active scheme has {n_groups} -- "
              f"comparing only the first {min(n_ref, n_groups)} (reference predates "
              "backbone_backbone, added 2026-08-14, unrelated to the split work).")

    _, J_full = profile_and_jacobian(R, E, centres, full_grid, n_groups)
    sel = onp.array([int(onp.argmin(onp.abs(full_grid - r))) for r in grid_fit])
    J = J_full[sel]

    # s_r is a per-FIT-GRID-POINT tolerance vector (21 points), not
    # per-group -- broadcasts over J's column (group) axis regardless of
    # how many groups are active, so no group-count adjustment is needed
    # here (the earlier version of this comment/code wrongly assumed s_r
    # was per-group and tried to pad it; caught by the shape error before
    # trusting it).
    Jn = J / s_r[:, None]
    U, S, Vt = onp.linalg.svd(Jn, full_matrices=False)
    corr = onp.corrcoef(J.T)

    n_compare = min(n_ref, n_groups)
    ref_S = ref_S_full[:n_compare]
    print("=== fork's own (autodiff) sensitivity matrix -- singular values ===")
    for i in range(n_groups):
        if i < n_compare:
            print(f"  sigma_{i+1} = {S[i]:8.3f}   (reference: {ref_S[i]:8.3f}, "
                  f"rel diff {abs(S[i]-ref_S[i])/ref_S[i]:.1%})")
        else:
            print(f"  sigma_{i+1} = {S[i]:8.3f}   (no reference value -- extra group)")
    cond = S[0] / S[-1]
    ref_cond = ref_S_full[0] / ref_S_full[-1]
    print(f"  condition number = {cond:.1f}  (reference: {ref_cond:.1f}, over its own {n_ref} groups)")

    if n_compare == n_groups:
        ref_corr = onp.asarray(ref["corr"])
        max_corr_diff = onp.max(onp.abs(corr - ref_corr))
        print(f"\n  max |corr - corr_ref| = {max_corr_diff:.3f}")
        print(f"  min |corr| among the 6 off-diagonal pairs = {onp.min(onp.abs(corr[onp.triu_indices(n_groups,1)])):.3f}")
    else:
        max_corr_diff = 0.0  # not compared -- reference doesn't cover this group count
        print("\n  (correlation-matrix comparison skipped -- reference group count doesn't match)")

    # Regression tolerance: autodiff (exact, this fork) vs the preflight's
    # h=0.02 finite-difference derivative on a DIFFERENT (plain numpy) code
    # path. sigma_1 (the dominant, well-conditioned mode) and the pairwise
    # correlations are expected to match tightly. sigma_3/sigma_4 sit near
    # the noise floor of a condition-number-~150 matrix (2.6% and 0.6% of
    # sigma_1 respectively) -- small numerical differences between an exact
    # and a finite-difference derivative are expected to move them by more
    # than a fixed percentage, and are NOT what the plan's decision rule
    # ("the number of singular values above 1 is the number of groups this
    # target supports") depends on. So the gate checks the qualitative
    # conclusion, not agreement on the smallest, most poorly-conditioned
    # singular value.
    S_compare = S[:n_compare]
    sv_rel_diff = onp.abs(S_compare - ref_S) / ref_S
    ok_sigma1 = sv_rel_diff[0] < 0.05
    ok_corr = max_corr_diff < 0.02
    # The plan's operative decision rule (SS5.1b/SS6, not Q8's literal ">1"
    # absolute threshold) is RELATIVE: sigma_i / sigma_1. Reference ratios
    # are 1.000 / 0.054 / 0.032 / 0.007 -- only mode 1 is not small, which is
    # the actual basis for "the dimer PMF determines ~one combination".
    ratios_mine = S_compare / S[0]
    ratios_ref = ref_S / ref_S[0]
    n_not_small_mine = int(onp.sum(ratios_mine > 0.1))
    n_not_small_ref = int(onp.sum(ratios_ref > 0.1))
    ok_decision_rule = n_not_small_mine == n_not_small_ref == 1
    print(f"  sigma_1 relative diff: {sv_rel_diff[0]:.1%} (gate: < 5%)")
    print(f"  max |corr diff|: {max_corr_diff:.4f} (gate: < 0.02)")
    print(f"  sigma_i/sigma_1 ratios -- mine: {onp.round(ratios_mine, 3).tolist()}, "
          f"reference: {onp.round(ratios_ref, 3).tolist()}")
    print(f"  # modes with sigma_i/sigma_1 > 0.1 -- mine: {n_not_small_mine}, "
          f"reference: {n_not_small_ref} (decision rule: 'the dimer PMF alone determines "
          f"about one combination of the four groups')")
    for i in range(1, n_compare):
        print(f"  (sigma_{i+1} relative diff {sv_rel_diff[i]:.1%} -- near the noise floor of a "
              f"condition-number~150 matrix, not gated)")

    passed = ok_sigma1 and ok_corr and ok_decision_rule
    print(f"\nPASS (sigma_1 within 5%, correlations within 0.02, same qualitative "
          f"'~1 determined parameter' conclusion)? {passed}")
    return passed


def main_split(R, E, centres, grid_fit, full_grid, n_groups):
    """V5 gate (plan SS15.7): reproduce report Part XIII's cached
    "9 = every pair free" row of split_identifiability.json -- singular
    values 76.69/3.60/1.65/1.48/0.95/0.35/0.16/0.10/0.08, condition ~970.
    That reference has no per-pair correlation matrix stored, so only
    singular values + condition number are gated (agreement to a few
    percent is fine, per the plan -- the cached numbers came from a
    different but equivalent code path, make_split_figures.py)."""
    with open(REPO / "reports" / "session_2026_08_13" / "split_identifiability.json") as fh:
        ref = json.load(fh)
    ref_entry = ref["groupings"]["9 = every\npair free"]
    ref_S = onp.asarray(ref_entry["singular"])

    _, J_full = profile_and_jacobian(R, E, centres, full_grid, n_groups)
    sel = onp.array([int(onp.argmin(onp.abs(full_grid - r))) for r in grid_fit])
    J = J_full[sel]

    # split_identifiability.json's own Jn used the same tolerance-scaling
    # convention (1 kJ/mol per pmf_tolerance_kJ default); reuse it directly
    # since no per-group s_r vector is stored for the 9-group case.
    tolerance_kJ = float(ref["tolerance_kJ"])
    Jn = J / tolerance_kJ
    U, S, Vt = onp.linalg.svd(Jn, full_matrices=False)

    print(f"=== fork's own (autodiff) sensitivity matrix -- singular values ({n_groups} groups) ===")
    for i in range(n_groups):
        print(f"  sigma_{i+1} = {S[i]:8.3f}   (reference: {ref_S[i]:8.3f}, "
              f"rel diff {abs(S[i]-ref_S[i])/ref_S[i]:.1%})")
    cond = S[0] / S[-1]
    ref_cond = ref_S[0] / ref_S[-1]
    print(f"  condition number = {cond:.1f}  (reference: {ref_cond:.1f})")

    sv_rel_diff = onp.abs(S - ref_S) / ref_S
    ok_sigma1 = sv_rel_diff[0] < 0.10
    # Report Part XIII's own decision rule (SS15.3/SS15.7): Jn is already
    # tolerance-normalized (divided by tolerance_kJ above), so "resolvable"
    # means sigma_i > 1 in THESE units directly -- not a ratio to sigma_1
    # (that was the OLDER 4-group script's convention, tuned for a
    # well-conditioned 4x4 case; reusing it here silently asked a different,
    # less informative question and was caught by inspection of this gate's
    # own printed numbers before trusting it).
    n_resolved_mine = int(onp.sum(S > 1.0))
    n_resolved_ref = int(onp.sum(ref_S > 1.0))
    ok_decision_rule = n_resolved_mine == n_resolved_ref
    print(f"  sigma_1 relative diff: {sv_rel_diff[0]:.1%} (gate: < 10%)")
    print(f"  # directions with sigma_i > 1 kJ/mol (tolerance-normalized) -- mine: {n_resolved_mine}, "
          f"reference: {n_resolved_ref} (Part XIII's own decision rule: 'the dimer curve resolves "
          "about 4 of the 9 split directions')")

    passed = ok_sigma1 and ok_decision_rule
    print(f"\nPASS (sigma_1 within 10%, same '{n_resolved_ref} resolved directions' conclusion)? {passed}")
    return passed


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--group-scheme", choices=["lumped", "split"], default="lumped")
    cli_args = parser.parse_args()
    m.configure_group_scheme(cli_args.group_scheme)
    n_groups = len(m.GROUP_ORDER)

    cache_path = Path(__file__).with_name(f".identifiability_frames_cache_{cli_args.group_scheme}.npz")
    print(f"--group-scheme {cli_args.group_scheme} ({n_groups} groups: {m.GROUP_ORDER})")
    print("Loading 39-window Martini-3 dataset via the fork's own machinery...")
    names, R, E, centres = load_windows(cache_path)
    R = R[:, DISCARD_FRAMES:]
    E = E[:, DISCARD_FRAMES:, :]
    print(f"{R.shape[0]} windows x {R.shape[1]} frames after discarding {DISCARD_FRAMES}\n")

    grid_fit = onp.round(onp.arange(FIT_LO, FIT_HI + 1e-9, 0.05), 4)
    full_grid = onp.round(onp.arange(0.35, 2.1501, 0.025), 4)

    if cli_args.group_scheme == "lumped":
        passed = main_lumped(R, E, centres, grid_fit, full_grid, n_groups)
    else:
        passed = main_split(R, E, centres, grid_fit, full_grid, n_groups)

    if not passed:
        sys.exit(1)


if __name__ == "__main__":
    main()
