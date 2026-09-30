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

⭐ IT NOW STACKS ANY NUMBER OF CURVES, generalised 2026-09-11. The file keeps its name,
because eighteen documents and three campaign scripts point at it, and because two curves
is still the default and still byte-identical to what it computed before. Give --systems
two names for a single-shape training and five for the combined one (the two-molecule
curve plus all four shapes). Every curve is reported alone, and then all of them stacked,
which is what the joint loss actually sees.

⚑ WHAT THE STACKED SPECTRUM ANSWERS, and it is the question that decides whether a
combined training is worth its cost. Adding a fourth detachment curve is only worth
about 140 to 330 hours of machine time if that curve resolves a parameter DIRECTION the
others do not. Two shapes whose free-energy curves differ by tens of kJ/mol can still
have parallel sensitivity columns, in which case stacking them adds rows and no new
direction. Read "directions above tolerance" for each curve alone and for the stack: if
the stack resolves no more directions than the best single curve does, the extra shapes
are averaging noise, not adding information.

Usage:
    python checks/check_two_profile_identifiability.py \
        --run output/dimer_80mer/carved_droplet/dimer_80mer-9p-50iter-adagrad --stride 10
    python checks/check_two_profile_identifiability.py --split-half
    python checks/check_two_profile_identifiability.py \
        --run output/dimer_80mer/vesicle/dimer_vesicle-8p-50iter-lm \
        --systems FFdimer,FF80vesicle --check-specs-only
    python checks/check_two_profile_identifiability.py \
        --run output/dimer_80mer/combined/dimer_4shapes-8p-50iter-lm \
        --systems FFdimer,FF80sphere,FF80vesicle,FF80bidisc,FF80torus --stride 10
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


# ---------------------------------------------------------------------------------
#  SYSTEM GEOMETRY FROM A RUN'S OWN TARGET YAMLs (added 2026-09-02)
#
#  The table above is complete for every run that existed when it was written, because
#  FFdimer and FF80mer were the only two systems. September Campaign 1 adds FF80sphere,
#  FF80vesicle and FF80bidisc, which share the 80-molecule pull geometry and differ only
#  in their window centres, fit range and plateau. Rather than extend the table by hand
#  for each, read those five numbers from the YAML the run was actually trained against.
#
#  ⚑ THE GATE. This duplicates a calculation the table already performs, so it carries the
#  runtime check this project's own rules demand of a duplicate: whenever a YAML is
#  available for FFdimer or FF80mer, its spec is rebuilt from that YAML and compared
#  against the hardcoded entry, and any disagreement aborts. See lm_check_consistency()
#  in opt_wet_m3.py for the pattern.
# ---------------------------------------------------------------------------------
def targets_dir_of(run_dir):
    """The targets directory this run was trained against, from its own params.txt."""
    params = Path(run_dir) / "log" / "params.txt"
    if not params.exists():
        return None
    for line in params.read_text().splitlines():
        if line.startswith("targets_dir:"):
            return (FORK / line.split(":", 1)[1].strip()).resolve()
    return None


def spec_from_yaml(targets_dir, system_name):
    """Build one SYSTEMS entry from the target YAML that defines that system."""
    if targets_dir is None or not Path(targets_dir).is_dir():
        return None
    for path in sorted(Path(targets_dir).glob("**/*.yaml")):
        data = json.loads(Path(path).read_text())
        if data.get("system") != system_name:
            continue
        sim = data.get("Simulation", {})
        blk = data["Temperature"]["303"]["Dimer"]
        centres = [float(c) for c in blk["window_centres"]]
        step = float(blk.get("grid_spacing_nm", 0.05))
        return dict(itp=sim["peptide_itp"],
                    n1=int(blk.get("pull_group1_n_molecules", 1)),
                    n2=int(blk.get("pull_group2_n_molecules", 1)),
                    k_umb=float(blk.get("umbrella_k", 1000.0)),
                    grid=(round(min(centres), 4), round(max(centres), 4), step),
                    fit=tuple(float(v) for v in blk["fit_range_nm"]),
                    plateau=tuple(float(v) for v in blk["plateau_range_nm"]))
    return None


def resolve_systems(run_dir, system_names, targets_dir=None):
    """Fill SYSTEMS for every requested system, and gate the two hardcoded ones."""
    tdir = Path(targets_dir).resolve() if targets_dir else targets_dir_of(run_dir)
    for name in system_names:
        derived = spec_from_yaml(tdir, name)
        if name in SYSTEMS:
            if derived is None:
                print(f"   {name}: hardcoded spec used; no YAML found in {tdir} to check it against")
                continue
            for key, hard in SYSTEMS[name].items():
                new_value = derived[key]
                same = (tuple(hard) == tuple(new_value)
                        if isinstance(hard, tuple) else hard == new_value)
                if not same:
                    raise SystemExit(
                        f"GATE FAILED for {name}.{key}: the hardcoded table says {hard!r} and "
                        f"{tdir} says {new_value!r}. One of them is wrong; do not trust either "
                        "spectrum until that is resolved.")
            print(f"   {name}: gate passed, YAML in {tdir.name} reproduces the hardcoded spec exactly")
        else:
            if derived is None:
                raise SystemExit(
                    f"{name} is not in the hardcoded table and no YAML defining it was found in "
                    f"{tdir}. Pass --targets-dir explicitly.")
            SYSTEMS[name] = derived
            print(f"   {name}: spec read from {tdir.name} -- "
                  f"n1={derived['n1']} n2={derived['n2']} k={derived['k_umb']} "
                  f"grid={derived['grid']} fit={derived['fit']} plateau={derived['plateau']}")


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
    parser.add_argument("--run", default="output/dimer_80mer/carved_droplet/dimer_80mer-9p-50iter-adagrad")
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
    parser.add_argument("--systems", default="FFdimer,FF80mer",
                        help="comma-separated, in the order they are stacked. The first is "
                             "the two-molecule curve; every later one is an 80-molecule "
                             "detachment curve. Two or more; five covers the combined "
                             "training (dimer plus all four shapes).")
    parser.add_argument("--targets-dir", default=None,
                        help="where the target YAMLs live. Default: whatever the run's own "
                             "log/params.txt recorded.")
    parser.add_argument("--check-specs-only", action="store_true",
                        help="resolve every system's geometry, run the consistency gate, "
                             "print the specs and exit. Reads no trajectory.")
    cli = parser.parse_args()

    m.configure_group_scheme(cli.group_scheme)
    iter_dir = (FORK / cli.run / "ref_traj" / f"iter{cli.iteration}")
    if not iter_dir.exists():
        iter_dir = Path(cli.run) / "ref_traj" / f"iter{cli.iteration}"
    if not iter_dir.exists():
        raise SystemExit(f"No reference iteration at {iter_dir}")

    system_names = [n.strip() for n in cli.systems.split(",") if n.strip()]
    if len(system_names) < 2:
        raise SystemExit(
            f"--systems needs at least two names and got {len(system_names)}. The first is "
            "the two-molecule curve and every later one is a detachment curve; stacking one "
            "curve on its own is what check_identifiability.py already does.")
    if len(set(system_names)) != len(system_names):
        raise SystemExit(f"--systems repeats a name: {system_names}. Each curve is read once.")
    print("resolving system geometry:")
    resolve_systems(cli.run, system_names, cli.targets_dir)
    if cli.check_specs_only:
        for name in system_names:
            print(f"  {name}: {SYSTEMS[name]}")
        print("\n--check-specs-only: no trajectory was read.")
        return

    # ⚑ THE CACHE IS KEYED ON WHAT IT HOLDS, not only on the stride. It used to be
    # keyed on the stride and the group count alone, which was safe while FFdimer and
    # FF80mer were the only systems that existed. With FF80sphere, FF80vesicle and
    # FF80bidisc it would silently hand a shape run the previous run's frames and report
    # a spectrum for the wrong system. The run directory, the iteration and the system
    # names are part of the key now, and a cache written before this change has none of
    # them and is discarded.
    cache_key = f"{Path(cli.run).resolve()}|{iter_dir.name}|{','.join(system_names)}|{cli.stride}"
    cache = Path(cli.cache)
    # One (centres, r_values, energies) triple per system, in --systems order. The
    # two-system case stores exactly the same arrays the old cd/Rd/Ed and c8/R8/E8 names
    # held; only the container changed, so a two-curve report is unchanged.
    loaded = None
    if cache.exists():
        stored = onp.load(cache)
        if (str(stored.get("key", "")) == cache_key
                and stored["E0"].shape[-1] == len(m.GROUP_ORDER)):
            loaded = [(stored[f"c{i}"], stored[f"R{i}"], stored[f"E{i}"])
                      for i in range(len(system_names))]
            print(f"reusing cached frames at {cache}")
        else:
            print(f"cache at {cache} was written for something else; re-reading")
            cache.unlink()
    if loaded is None:
        start = time.time()
        print(f"reading {iter_dir} (stride {cli.stride}) ...")
        loaded = [load_system(iter_dir, name, cli.stride) for name in system_names]
        payload = {"stride": cli.stride, "key": cache_key}
        for i, (c, r, e) in enumerate(loaded):
            payload[f"c{i}"], payload[f"R{i}"], payload[f"E{i}"] = c, r, e
        onp.savez_compressed(cache, **payload)
        print(f"read in {time.time() - start:.0f} s")

    results = {}
    # A frame slice per system, because the systems do not all have the same frame count.
    n_frames = [r.shape[1] for _, r, _ in loaded]
    slices = {"all frames": [slice(None)] * len(loaded)}
    if cli.split_half:
        slices["first half of the frames"] = [slice(0, n // 2) for n in n_frames]
        slices["second half of the frames"] = [slice(n // 2, n) for n in n_frames]

    for label, per_system in slices.items():
        print(f"\n########## {label} ##########")
        jacobians = [sensitivity(r, e, c, name, sl)
                     for (c, r, e), name, sl in zip(loaded, system_names, per_system)]
        block = {}
        for name, jac in zip(system_names, jacobians):
            kind = "curve" if name == system_names[0] else "detachment curve"
            block[name] = report(f"{name} {kind} alone", jac, cli.tolerance_kJ)
        n = len(jacobians)
        block["stacked"] = report(
            f"all {n} curves together (stacked)" if n > 2 else "both curves together (stacked)",
            onp.vstack(jacobians), cli.tolerance_kJ)
        # Kept for readers of older JSON files: the first curve and the second one under
        # the names the two-system version wrote.
        block["dimer"] = block[system_names[0]]
        block["mer80"] = block[system_names[1]]
        block["both"] = block["stacked"]
        results[label] = block

    if cli.json:
        Path(cli.json).write_text(json.dumps(results, indent=1))
        print(f"\nWrote {cli.json}")


if __name__ == "__main__":
    main()
