#!/usr/bin/env python3
"""How many independent parameter directions does the TWO-PROFILE loss resolve?
(important.md Q35.8 item 1, open since 2026-08-13; answered 2026-08-22, Q88.)

`check_identifiability.py` answers this for the dimer curve alone, against a
cached reference. It cannot answer it for the 80-mer detachment curve, because
that curve's windows live inside a finished run's `ref_traj/`, not in a
standalone bank. This script builds both sensitivity matrices from one run's own
iteration-0 reference set -- stock Martini 3, every multiplier still at 1.0 --
and reports three spectra: the dimer alone, the 80-mer alone, and the two
stacked, which is what the joint loss actually sees.

  J[m, g] = d w(r_m) / d log s_g          exact autodiff through observables/pmf.py

The three things worth reading off it:

  * the number of singular values above the 1 kJ/mol fit tolerance -- that is
    how many independent parameter combinations the target can pin down;
  * the condition number -- the ratio between the best- and worst-seen
    direction;
  * the pairwise correlation between the nine columns -- two groups whose
    columns are parallel move the curve in the same shape, so no fit can
    separate them however long it runs.

A --split-half control re-derives all three on two disjoint halves of the
frames. The 80-mer's much better conditioning would be an artefact if it did
not survive that, because uncorrelated noise also lowers column correlations
and inflates the apparent rank.

Usage:
    python checks/check_two_profile_identifiability.py \
        --run output/dimer_80mer/dimer_80mer-9p-50iter-adagrad --stride 10
    python checks/check_two_profile_identifiability.py --split-half
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as onp

FORK = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(FORK))

import jax

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

import opt_wet_m3 as m
from observables import pmf as pmf_obs

KB = 0.008314462618
TEMP = 303.0
KT = KB * TEMP

SELECTION_ARGS = {
    "lj_cutoff_nm": 1.1,
    "pair_scope": "intermolecular",
    "peptide_selection": "name BB or name SC1 or name SC2 or name SC3",
    "aromatic_selection": "name SC1 or name SC2 or name SC3",
    "backbone_selection": "name BB",
    "water_selection": "name W or name SW or name TW or type W or type SW or type TW",
}

# Per-system geometry, taken from the two target YAMLs rather than guessed:
# targets/ff_dimer_303K/ff_dimer_303K.yaml and targets/phase8/ff_80mer_303K.yaml.
SYSTEMS = {
    "FFdimer": dict(itp="FF_cg.itp", n1=1, n2=1, k_umb=1000.0,
                    grid=(0.30, 1.80, 0.05), fit=(0.45, 1.45), plateau=(1.50, 1.75)),
    "FF80mer": dict(itp="FF_split.itp", n1=1, n2=79, k_umb=600.0,
                    grid=(2.70, 5.00, 0.10), fit=(2.80, 4.90), plateau=(4.00, 5.00)),
}


def make_grid(lo, hi, step):
    return onp.round(onp.arange(lo, hi + 1e-9, step), 4)


def load_system(iter_dir, system_name, stride):
    spec = SYSTEMS[system_name]
    base_epsilons, base_sigmas = m.utils.read_lj_params(
        fpath=FORK / "data" / "params" / "m3" / m.NONBONDED_FILE_NAME
    )
    root = iter_dir / system_name / "303K"
    windows = sorted(p for p in root.iterdir() if p.is_dir() and p.name.startswith("w"))
    centres, r_values, energies = [], [], []
    for window in windows:
        gro, xtc, itp = window / "md.gro", window / "md.xtc", window / spec["itp"]
        if not (gro.exists() and xtc.exists() and itp.exists()):
            continue
        positions, box_dimensions, _, atom_type_indices, selection_info = (
            m.load_selected_reference_data(gro, xtc, SELECTION_ARGS, itp)
        )
        positions = positions[::stride]
        box_dimensions = box_dimensions[::stride]
        r = m.compute_pull_coordinate(
            positions, box_dimensions, selection_info,
            group1_n_molecules=spec["n1"], group2_n_molecules=spec["n2"],
        )
        base_group_energies, _ = m.compute_group_base_energies(
            positions, box_dimensions, atom_type_indices, selection_info,
            base_sigmas, base_epsilons, SELECTION_ARGS,
        )
        centres.append(float(window.name[1:].replace("p", ".")))
        r_values.append(onp.asarray(r))
        energies.append(onp.asarray(base_group_energies))
        print(f"   {system_name} {window.name}: {len(r)} frames", flush=True)
    n_frames = min(len(x) for x in r_values)
    return (onp.array(centres),
            onp.stack([x[:n_frames] for x in r_values]),
            onp.stack([x[:n_frames] for x in energies]))


def sensitivity(r_values, energies, centres, system_name, frame_slice=slice(None)):
    """J[m, g] on that system's own fit grid, at theta = 0."""
    spec = SYSTEMS[system_name]
    grid = make_grid(*spec["grid"])
    fit_grid = make_grid(spec["fit"][0], spec["fit"][1], spec["grid"][2])
    r_j = jnp.asarray(r_values[:, frame_slice])
    e_j = jnp.asarray(energies[:, frame_slice])
    centres_j = jnp.asarray(centres)
    grid_j = jnp.asarray(grid)
    n_k = jnp.asarray([r_j.shape[1]] * r_j.shape[0], dtype=jnp.float64)
    # plateau_reference indexes with a boolean mask, which jax rejects under a
    # trace; the identical operation as a precomputed weight vector does not.
    plateau_mask = ((grid >= spec["plateau"][0]) & (grid <= spec["plateau"][1])).astype(float)
    plateau_weights = jnp.asarray(plateau_mask / plateau_mask.sum())

    def w_of_log_scales(log_scales):
        scales = jnp.exp(log_scales)
        delta_u = e_j @ (scales - 1.0)
        delta_u = delta_u - jnp.min(delta_u, axis=1, keepdims=True)
        boltzmann = jnp.exp(-delta_u / KT)
        mu, var = jax.vmap(lambda r, w: pmf_obs.reweighted_moments(r, w))(r_j, boltzmann)
        dAdr = pmf_obs.local_mean_force(mu, var, n_k, centres_j, grid_j, spec["k_umb"], KT)
        A = pmf_obs.integrate_mean_force(dAdr, grid_j)
        w_raw = A + pmf_obs.jacobian_term(grid_j, KT, "radial")
        return w_raw - jnp.dot(plateau_weights, w_raw)

    jacobian = onp.asarray(jax.jacrev(w_of_log_scales)(jnp.zeros(len(m.GROUP_ORDER))))
    rows = [int(onp.argmin(onp.abs(grid - r))) for r in fit_grid]
    return jacobian[rows]


def report(label, jacobian, tolerance_kJ):
    normalised = jacobian / tolerance_kJ
    _, singular, _ = onp.linalg.svd(normalised, full_matrices=False)
    correlations = onp.corrcoef(jacobian.T)
    upper = onp.triu_indices(jacobian.shape[1], 1)
    absolute = onp.abs(correlations[upper])
    print(f"\n=== {label} ===  ({jacobian.shape[0]} fit points, tolerance {tolerance_kJ} kJ/mol)")
    print("  singular values:", onp.round(singular, 4).tolist())
    print(f"  condition number {singular[0] / singular[-1]:.1f}; "
          f"directions above tolerance: {int((singular > 1.0).sum())} of {jacobian.shape[1]}")
    print(f"  pairwise |correlation| between the columns: min {absolute.min():.3f}, "
          f"median {onp.median(absolute):.3f}, max {absolute.max():.3f}")
    print("  column norms (how far the curve moves per unit log ε multiplier):")
    for j, name in enumerate(m.GROUP_ORDER):
        print(f"     {name:<20} {onp.linalg.norm(normalised[:, j]):8.2f}")
    return dict(singular=singular.tolist(),
                condition=float(singular[0] / singular[-1]),
                n_above_tolerance=int((singular > 1.0).sum()),
                corr_min=float(absolute.min()),
                corr_median=float(onp.median(absolute)),
                corr_max=float(absolute.max()),
                column_norms={name: float(onp.linalg.norm(normalised[:, j]))
                              for j, name in enumerate(m.GROUP_ORDER)})


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", default="output/dimer_80mer/dimer_80mer-9p-50iter-adagrad")
    parser.add_argument("--iteration", type=int, default=0,
                        help="which ref_traj/iter<N> to read; 0 is stock Martini 3")
    parser.add_argument("--group-scheme", choices=["lumped", "split"], default="split")
    parser.add_argument("--stride", type=int, default=10, help="frame stride")
    parser.add_argument("--tolerance-kJ", type=float, default=1.0)
    parser.add_argument("--split-half", action="store_true",
                        help="also report the spectra on two disjoint halves of the frames")
    parser.add_argument("--cache", default=str(Path(__file__).with_name(
        ".two_profile_frames_cache.npz")))
    parser.add_argument("--json", default=None)
    cli = parser.parse_args()

    m.configure_group_scheme(cli.group_scheme)
    iter_dir = (FORK / cli.run / "ref_traj" / f"iter{cli.iteration}")
    if not iter_dir.exists():
        iter_dir = Path(cli.run) / "ref_traj" / f"iter{cli.iteration}"
    if not iter_dir.exists():
        raise SystemExit(f"No reference iteration at {iter_dir}")

    cache = Path(cli.cache)
    if cache.exists():
        stored = onp.load(cache)
        if int(stored["stride"]) == cli.stride and stored["Ed"].shape[-1] == len(m.GROUP_ORDER):
            cd, Rd, Ed = stored["cd"], stored["Rd"], stored["Ed"]
            c8, R8, E8 = stored["c8"], stored["R8"], stored["E8"]
            print(f"reusing cached frames at {cache}")
        else:
            cache.unlink()
    if not cache.exists():
        start = time.time()
        print(f"reading {iter_dir} (stride {cli.stride}) ...")
        cd, Rd, Ed = load_system(iter_dir, "FFdimer", cli.stride)
        c8, R8, E8 = load_system(iter_dir, "FF80mer", cli.stride)
        onp.savez_compressed(cache, cd=cd, Rd=Rd, Ed=Ed, c8=c8, R8=R8, E8=E8,
                             stride=cli.stride)
        print(f"read in {time.time() - start:.0f} s")

    results = {}
    slices = {"all frames": (slice(None), slice(None))}
    if cli.split_half:
        nd, n8 = Rd.shape[1], R8.shape[1]
        slices["first half of the frames"] = (slice(0, nd // 2), slice(0, n8 // 2))
        slices["second half of the frames"] = (slice(nd // 2, nd), slice(n8 // 2, n8))

    for label, (sd, s8) in slices.items():
        print(f"\n########## {label} ##########")
        Jd = sensitivity(Rd, Ed, cd, "FFdimer", sd)
        J8 = sensitivity(R8, E8, c8, "FF80mer", s8)
        results[label] = {
            "dimer": report("dimer curve alone", Jd, cli.tolerance_kJ),
            "mer80": report("80-mer detachment curve alone", J8, cli.tolerance_kJ),
            "both": report("both curves together (stacked)",
                           onp.vstack([Jd, J8]), cli.tolerance_kJ),
        }

    if cli.json:
        Path(cli.json).write_text(json.dumps(results, indent=1))
        print(f"\nWrote {cli.json}")


if __name__ == "__main__":
    main()
