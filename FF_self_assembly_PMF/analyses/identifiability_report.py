#!/usr/bin/env python3
"""identifiability_report.py -- what a finished run's answer is actually
supported by, computed AT THAT RUN'S OWN LANDING POINT and on ITS OWN LAST
REFERENCE BANK (important.md Q88.13, plan_FF_PMF.md SS30.4 item 1).

A run prints one epsilon multiplier per group at the end. Those numbers look
like N independent measurements. They are not: the objective only pins down a
few COMBINATIONS of them, and everything left over is set by the update rule
(Q88.1) rather than by the data. This writes that down for the run in question.

Three quantities, all from the run's own files, no new simulation:

  1. the sensitivity matrix  J[m, g] = d w(r_m) / d log s_g, by exact autodiff
     through observables/pmf.py, evaluated at the run's FINAL multipliers on the
     frames of its LAST reference iteration -- not at stock Martini 3 and not on
     the pre-flight bank, which is what checks/check_two_profile_identifiability.py
     and checks/check_group_profile.py do;
  2. its singular values, i.e. how many independent parameter directions this
     run's own target resolved above the fit tolerance, and what the leading
     direction is made of;
  3. a per-group interval: how far one group's multiplier can be moved, with the
     others re-fitted, before the curve leaves tolerance. A group whose interval
     spans the whole search box was not measured by this run at all.

Written to <run_dir>/analysis/overview/identifiability.{png,csv,json}.

Cost. Reading a reference iteration's trajectories is the expensive part, so the
frames are strided (--stride, default 10) and the result is cached next to the
run. Typical: ~1 min for a dimer-only run, ~4 min with the 80-mer. This is a
once-per-run analysis and is deliberately NOT on the per-iteration path.

Fails soft. If the trajectories are gone, the group set cannot be mapped, or the
run is too short, it says why and exits 0, so it can be wired into the overview
step without ever being able to fail a run.

Usage:
    python analyses/identifiability_report.py <run_dir> [--stride 10] [--no-profile]
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
import traceback
from pathlib import Path

import numpy as onp

try:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except ImportError:
    plt = None

_FORK_DIR = Path(__file__).resolve().parent.parent
if str(_FORK_DIR) not in sys.path:
    sys.path.insert(0, str(_FORK_DIR))

KB = 0.008314462618

# Per-system umbrella geometry. Read from the target YAML where one is
# reachable; these are the fallbacks for the two systems this fork has, taken
# from targets/ff_dimer_303K/ff_dimer_303K.yaml and targets/phase8/ff_80mer_303K.yaml.
SYSTEM_FALLBACK = {
    "FFdimer": dict(itp="FF_cg.itp", n1=1, n2=1, k_umb=1000.0, spacing=0.05,
                    grid=(0.30, 1.80), fit=(0.45, 1.45), plateau=(1.50, 1.75),
                    reference="ff_dimer_303K/reference/pmf_m21E_Pstar.npz"),
    "FF80mer": dict(itp="FF_split.itp", n1=1, n2=79, k_umb=600.0, spacing=0.10,
                    grid=(2.70, 5.00), fit=(2.80, 4.90), plateau=(4.00, 5.00),
                    reference="ff_80mer_303K/reference/pmf_m21E_r.npz"),
}

PRETTY = {
    "aromatic_aromatic": "ring<->ring", "aromatic_backbone": "ring<->backbone",
    "aromatic_water": "ring<->water", "backbone_water": "backbone<->water",
    "backbone_backbone": "backbone<->backbone",
    "S_ring_S_ring": "ring S<->ring S", "S_ring_T_ring": "ring S<->ring T",
    "T_ring_T_ring": "ring T<->ring T", "S_ring_backbone": "ring S<->backbone",
    "T_ring_backbone": "ring T<->backbone", "S_ring_water": "ring S<->water",
    "T_ring_water": "ring T<->water", "water_water": "water<->water",
}


class Skip(Exception):
    """Not an error: a reason this run cannot be reported on."""


def parse_params(path):
    values = {}
    for line in path.read_text().splitlines():
        if ":" in line:
            key, value = line.split(":", 1)
            values[key.strip()] = value.strip()
    return values


def landing_point(log_dir, group_order):
    """The multipliers the run ended on, in GROUP_ORDER, plus the group set it
    actually logged. A run started before a group existed logs fewer names than
    today's GROUP_ORDER has, and grads/scale columns are positional, so the
    logged set has to be a PREFIX of the active order or nothing downstream can
    be trusted (same rule as plot_pmf_iteration.py's own figure)."""
    path = log_dir / "group_scales.txt"
    if not path.exists():
        raise Skip("log/group_scales.txt is missing")
    blocks = re.findall(r"Iteration\s+(\d+):\s*\n(\{[^}]*\})", path.read_text())
    if len(blocks) < 2:
        raise Skip(f"only {len(blocks)} logged iteration(s); nothing to report on")
    final = eval(blocks[-1][1])
    active = [g for g in group_order if g in final]
    if active != list(group_order[:len(active)]):
        raise Skip(f"this run logs {sorted(final)}, which is not a prefix of the active "
                   f"GROUP_ORDER {list(group_order)}")
    return active, onp.array([onp.log(final[g]) for g in active]), int(blocks[-1][0])


def reference_scales(iter_dir, active):
    """The multipliers the reference SIMULATION was run at.

    This matters and it is easy to get wrong. The DiffTRe weight is
    exp(-beta (E(theta) - E_ref)), and E_ref is the frame's real GROMACS
    potential -- which, for a reference iteration, IS the energy at that
    iteration's own parameters. So the reconstruction is

        dU_i = sum_g (s_g - s_ref,g) * E_g,i

    and using s_ref = 1 is correct ONLY for iter0. Every later reference bank was
    generated at moved parameters, and pretending otherwise adds a spurious
    per-frame energy offset that shows up as a large fake residual at the run's
    own landing point. opt_wet_m3.run() records the right numbers in
    ref_traj/iter<N>/iter_params.txt; the file is opened append-mode, so a
    resumed run can hold more than one block and the LAST one is the live one.
    """
    path = iter_dir / "iter_params.txt"
    if not path.exists():
        raise Skip(f"{path} is missing, so the reference parameters are unknown")
    text = re.sub(r"Array\(([^,()]+),\s*dtype=\w+\)", r"\1", path.read_text())
    blocks = re.findall(r"\{'group_scales':\s*(\{[^}]*\})", text)
    if not blocks:
        raise Skip(f"no group_scales block in {path}")
    scales = eval(blocks[-1])
    missing = [g for g in active if g not in scales]
    if missing:
        raise Skip(f"{path} does not record {missing}")
    return onp.array([float(scales[g]) for g in active])


def latest_reference_iteration(run_dir):
    root = run_dir / "ref_traj"
    if not root.is_dir():
        raise Skip("no ref_traj/ directory")
    iters = []
    for path in root.glob("iter*"):
        suffix = path.name.replace("iter", "", 1)
        if path.is_dir() and suffix.isdigit():
            iters.append((int(suffix), path))
    if not iters:
        raise Skip("no ref_traj/iter<N>/ directory")
    return max(iters)[1]


def system_config(run_dir, params, system_name):
    """Umbrella geometry and target curve for one system. The YAML is the
    authority; SYSTEM_FALLBACK only covers a run whose targets_dir has moved."""
    spec = dict(SYSTEM_FALLBACK.get(system_name, {}))
    targets_dir = _FORK_DIR / params.get("targets_dir", "")
    yaml_path = None
    if targets_dir.is_dir():
        for candidate in sorted(targets_dir.glob("*.yaml")):
            try:
                block = json.loads(candidate.read_text())
            except (ValueError, OSError):
                continue
            if block.get("system") != system_name:
                continue
            yaml_path = candidate
            temps = block.get("Temperature", {})
            temp_block = next(iter(temps.values()), {})
            dimer = temp_block.get("Dimer", {})
            template = (candidate.parent / dimer.get("template_dir",
                        block.get("Simulation", {}).get("template_dir", "."))).resolve()
            if "umbrella_k" in dimer:
                spec["k_umb"] = float(dimer["umbrella_k"])
            if "grid_spacing_nm" in dimer:
                spec["spacing"] = float(dimer["grid_spacing_nm"])
            if "fit_range_nm" in dimer:
                spec["fit"] = tuple(float(v) for v in dimer["fit_range_nm"])
            if "plateau_range_nm" in dimer:
                spec["plateau"] = tuple(float(v) for v in dimer["plateau_range_nm"])
            if "window_centres" in dimer:
                centres = [float(v) for v in dimer["window_centres"]]
                spec["grid"] = (min(centres), max(centres))
            if "pull_group2_n_molecules" in dimer:
                spec["n2"] = int(dimer["pull_group2_n_molecules"])
            if "pull_group1_n_molecules" in dimer:
                spec["n1"] = int(dimer["pull_group1_n_molecules"])
            spec["jacobian"] = dimer.get("jacobian", "radial")
            reference = dimer.get("reference")
            if reference:
                resolved = (template / reference)
                if not resolved.exists():
                    resolved = (candidate.parent / reference)
                spec["reference_path"] = resolved
            spec["peptide_itp"] = block.get("Simulation", {}).get("peptide_itp", spec.get("itp"))
            break
    if "reference_path" not in spec:
        fallback = _FORK_DIR / "targets" / spec.get("reference", "")
        if fallback.exists():
            spec["reference_path"] = fallback
    spec.setdefault("peptide_itp", spec.get("itp"))
    spec["yaml"] = str(yaml_path) if yaml_path else None
    return spec


def read_windows(iter_dir, system_name, spec, stride, module, selection_args, sigmas, epsilons,
                 n_active):
    root = iter_dir / system_name / "303K"
    if not root.is_dir():
        candidates = [p for p in (iter_dir / system_name).glob("*K") if p.is_dir()]
        if not candidates:
            raise Skip(f"no temperature directory under {iter_dir / system_name}")
        root = candidates[0]
    windows = sorted(p for p in root.iterdir() if p.is_dir() and p.name.startswith("w"))
    centres, r_values, energies = [], [], []
    for window in windows:
        gro, xtc = window / "md.gro", window / "md.xtc"
        itp = window / spec["peptide_itp"]
        if not (gro.exists() and xtc.exists() and itp.exists()):
            continue
        positions, box, _, atom_types, selection = module.load_selected_reference_data(
            gro, xtc, selection_args, itp)
        positions, box = positions[::stride], box[::stride]
        r = module.compute_pull_coordinate(positions, box, selection,
                                           group1_n_molecules=spec["n1"],
                                           group2_n_molecules=spec["n2"])
        group_energies, _ = module.compute_group_base_energies(
            positions, box, atom_types, selection, sigmas, epsilons, selection_args)
        # compute_group_base_energies returns one column per group in the CURRENT
        # GROUP_ORDER. A run started before a group existed has fewer -- phase6/6b/6c
        # predate backbone_backbone -- and its own group set is a prefix of today's
        # (landing_point enforces that), so the extra trailing columns belong to
        # groups that run never scaled. They sit inside ref_energy_corrections for
        # that run and must not enter the reconstruction here.
        group_energies = onp.asarray(group_energies)[:, :n_active]
        centres.append(float(window.name[1:].replace("p", ".")))
        r_values.append(onp.asarray(r))
        energies.append(onp.asarray(group_energies))
    if len(centres) < 3:
        raise Skip(f"only {len(centres)} usable window(s) for {system_name} in {root}")
    n_frames = min(len(x) for x in r_values)
    return (onp.array(centres),
            onp.stack([x[:n_frames] for x in r_values]),
            onp.stack([x[:n_frames] for x in energies]))


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run_dir")
    parser.add_argument("--stride", type=int, default=10,
                        help="frame stride when reading the reference trajectories")
    parser.add_argument("--iteration", type=int, default=None,
                        help="which ref_traj/iter<N> to use; default is the latest")
    parser.add_argument("--no-profile", action="store_true",
                        help="skip the per-group interval, which is the slow half")
    parser.add_argument("--profile-points", type=int, default=7)
    parser.add_argument("--neff-floor", type=float, default=0.30,
                        help="smallest per-window N_eff/N the interval re-fit may reach")
    cli = parser.parse_args()

    run_dir = Path(cli.run_dir).resolve()
    overview = run_dir / "analysis" / "overview"
    overview.mkdir(parents=True, exist_ok=True)
    log_path = overview / "identifiability.log"

    def note(message):
        print(message, flush=True)
        with log_path.open("a") as handle:
            handle.write(message + "\n")

    try:
        run_report(run_dir, overview, cli, note)
    except Skip as reason:
        note(f"identifiability report skipped for {run_dir.name}: {reason}")
    except Exception:                                   # noqa: BLE001
        note(f"identifiability report FAILED for {run_dir.name}, traceback below; "
             "this never fails the run")
        note(traceback.format_exc())


def run_report(run_dir, overview, cli, note):
    import jax

    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp
    import opt_wet_m3 as m
    from observables import pmf as pmf_obs

    log_dir = run_dir / "log"
    if not (log_dir / "params.txt").exists():
        raise Skip("log/params.txt is missing")
    params = parse_params(log_dir / "params.txt")
    scheme = params.get("group_scheme", "lumped")
    include_water = params.get("include_water_water", "False").strip() == "True"
    m.configure_group_scheme(scheme, include_water)
    active, theta_star, last_iteration = landing_point(log_dir, m.GROUP_ORDER)
    note(f"{run_dir.name}: {scheme} scheme, {len(active)} group(s), landing point from "
         f"iteration {last_iteration}")

    iter_dir = (run_dir / "ref_traj" / f"iter{cli.iteration}") if cli.iteration is not None \
        else latest_reference_iteration(run_dir)
    s_ref = reference_scales(iter_dir, active)
    note(f"  reference frames: {iter_dir.name}, stride {cli.stride}")
    note("  reference multipliers: "
         + ", ".join(f"{g}={v:.4f}" for g, v in zip(active, s_ref)))

    selection_args = {
        "lj_cutoff_nm": float(params.get("lj_cutoff_nm", 1.1)),
        "pair_scope": params.get("pair_scope", "intermolecular"),
        "peptide_selection": params.get("peptide_selection",
                                        "name BB or name SC1 or name SC2 or name SC3"),
        "aromatic_selection": params.get("aromatic_selection",
                                         "name SC1 or name SC2 or name SC3"),
        "backbone_selection": params.get("backbone_selection", "name BB"),
        "water_selection": params.get(
            "water_selection",
            "name W or name SW or name TW or type W or type SW or type TW"),
    }
    epsilons, sigmas = m.utils.read_lj_params(
        fpath=_FORK_DIR / "data" / "params" / "m3" / m.NONBONDED_FILE_NAME)

    systems = sorted(p.name for p in iter_dir.iterdir() if p.is_dir())
    if not systems:
        raise Skip(f"no system directory under {iter_dir}")

    cache_path = run_dir / "analysis" / "overview" / ".identifiability_frames.npz"
    blocks = {}
    if cache_path.exists():
        stored = onp.load(cache_path, allow_pickle=True)
        if (str(stored["iter_dir"]) == iter_dir.name and int(stored["stride"]) == cli.stride
                and int(stored["n_groups"]) == len(active)):
            for system in systems:
                if f"{system}_R" in stored:
                    blocks[system] = (stored[f"{system}_c"], stored[f"{system}_R"],
                                      stored[f"{system}_E"])
            note(f"  reusing cached frames ({', '.join(blocks)})")
    if set(blocks) != set(systems):
        blocks = {}
        started = time.time()
        for system in systems:
            spec = system_config(run_dir, params, system)
            if not spec.get("peptide_itp"):
                raise Skip(f"no peptide .itp known for system {system}")
            note(f"  reading {system} ...")
            blocks[system] = read_windows(iter_dir, system, spec, cli.stride, m,
                                          selection_args, sigmas, epsilons, len(active))
        note(f"  read in {time.time() - started:.0f} s")
        payload = {"iter_dir": iter_dir.name, "stride": cli.stride, "n_groups": len(active)}
        for system, (c, R, E) in blocks.items():
            payload[f"{system}_c"], payload[f"{system}_R"], payload[f"{system}_E"] = c, R, E
        onp.savez_compressed(cache_path, **payload)

    # ---------------------------------------------------------------- curves
    curves, targets, tolerances, fit_grids = {}, {}, {}, {}
    for system in systems:
        spec = system_config(run_dir, params, system)
        reference_path = spec.get("reference_path")
        if reference_path is None or not Path(reference_path).exists():
            raise Skip(f"no target reference .npz found for {system}")
        reference = onp.load(reference_path)
        centres, R, E = blocks[system]
        grid = onp.round(onp.arange(spec["grid"][0], spec["grid"][1] + 1e-9, spec["spacing"]), 4)
        fit = onp.round(onp.arange(spec["fit"][0], spec["fit"][1] + 1e-9, spec["spacing"]), 4)
        rows = jnp.asarray([int(onp.argmin(onp.abs(grid - r))) for r in fit])
        R_j, E_j = jnp.asarray(R), jnp.asarray(E)
        centres_j, grid_j = jnp.asarray(centres), jnp.asarray(grid)
        n_k = jnp.asarray([R.shape[1]] * R.shape[0], dtype=jnp.float64)
        plateau = ((grid >= spec["plateau"][0]) & (grid <= spec["plateau"][1])).astype(float)
        plateau_w = jnp.asarray(plateau / plateau.sum())
        kT = KB * 303.0
        k_umb, jac = spec["k_umb"], spec.get("jacobian", "radial")

        s_ref_j = jnp.asarray(s_ref)

        def make(R_j=R_j, E_j=E_j, centres_j=centres_j, grid_j=grid_j, n_k=n_k,
                 plateau_w=plateau_w, rows=rows, k_umb=k_umb, kT=kT, jac=jac,
                 s_ref_j=s_ref_j):
            def curve(theta):
                scales = jnp.exp(theta)
                du = E_j @ (scales - s_ref_j)
                du = du - jnp.min(du, axis=1, keepdims=True)
                boltzmann = jnp.exp(-du / kT)
                mu, var = jax.vmap(lambda r, w: pmf_obs.reweighted_moments(r, w))(R_j, boltzmann)
                dAdr = pmf_obs.local_mean_force(mu, var, n_k, centres_j, grid_j, k_umb, kT)
                A = pmf_obs.integrate_mean_force(dAdr, grid_j)
                raw = A + pmf_obs.jacobian_term(grid_j, kT, jac)
                return (raw - jnp.dot(plateau_w, raw))[rows]

            def smallest_n_eff(theta):
                scales = jnp.exp(theta)
                du = E_j @ (scales - s_ref_j)
                du = du - jnp.min(du, axis=1, keepdims=True)
                boltzmann = jnp.exp(-du / kT)
                weights = boltzmann / jnp.sum(boltzmann, axis=1, keepdims=True)
                per = jnp.exp(-jnp.sum(weights * jnp.log(jnp.clip(weights, 1e-300)), axis=1))
                return jnp.min(per) / R_j.shape[1]

            return curve, smallest_n_eff

        curves[system] = make()
        targets[system] = jnp.asarray(reference["w_target"])
        tolerances[system] = jnp.asarray(reference["tolerance_kJ"])
        fit_grids[system] = fit
        if len(fit) != len(reference["w_target"]):
            raise Skip(f"{system}: {len(fit)} fit points against a target of "
                       f"{len(reference['w_target'])}")

    theta_j = jnp.asarray(theta_star)
    jacobians, residuals = {}, {}
    for system in systems:
        curve, _ = curves[system]
        J = onp.asarray(jax.jacrev(curve)(theta_j)) / onp.asarray(tolerances[system])[:, None]
        jacobians[system] = J
        residuals[system] = onp.asarray((curve(theta_j) - targets[system]) / tolerances[system])

    stacked = onp.vstack([jacobians[s] for s in systems])
    report = {"run": run_dir.name, "groups": active, "scheme": scheme,
              "reference_iteration": iter_dir.name, "stride": cli.stride,
              "reference_multipliers": {g: float(v) for g, v in zip(active, s_ref)},
              "landing_multipliers": {g: float(onp.exp(theta_star[j]))
                                      for j, g in enumerate(active)},
              "per_system": {}, "combined": {}}

    def describe(label, J):
        _, singular, Vt = onp.linalg.svd(J, full_matrices=False)
        corr = onp.corrcoef(J.T)
        upper = onp.triu_indices(J.shape[1], 1)
        block = {
            "n_fit_points": int(J.shape[0]),
            "singular": singular.tolist(),
            "condition": float(singular[0] / singular[-1]),
            "n_above_tolerance": int((singular > 1.0).sum()),
            "leading_direction": {active[j]: float(Vt[0][j]) for j in range(len(active))},
            "column_norms": {active[j]: float(onp.linalg.norm(J[:, j]))
                             for j in range(len(active))},
            "corr_median": float(onp.median(onp.abs(corr[upper]))),
            "corr_min": float(onp.min(onp.abs(corr[upper]))),
            "corr_max": float(onp.max(onp.abs(corr[upper]))),
        }
        note(f"  {label}: {block['n_above_tolerance']} of {len(active)} directions above the "
             f"1 kJ/mol tolerance, condition number {block['condition']:.1f}, "
             f"median |corr| {block['corr_median']:.3f}")
        return block

    for system in systems:
        report["per_system"][system] = describe(system, jacobians[system])
        report["per_system"][system]["rms_residual"] = float(
            onp.sqrt((residuals[system] ** 2).mean()))
    report["combined"] = describe("all systems stacked", stacked) if len(systems) > 1 \
        else dict(report["per_system"][systems[0]])

    # ------------------------------------------------------- per-group interval
    if not cli.no_profile:
        from scipy.optimize import minimize

        # The run's own bounds, from its params.txt. Since 2026-09-14 a run may have none on a side
        # ("None", important.md Q147): the re-fit is then unbounded on that side too, like the run,
        # and the scan covers the old [0.70, 1.60] box widened to hold every landing multiplier
        # with a 10 % margin. A bounded run takes exactly the path it took before.
        def recorded_bound(key, default):
            value = str(params.get(key, default)).strip()
            return None if value in ("None", "") else float(value)

        run_lo, run_hi = recorded_bound("scale_lo", 0.70), recorded_bound("scale_hi", 1.60)
        lo_bounded = run_lo is not None and run_lo > 0.0
        hi_bounded = run_hi is not None and bool(onp.isfinite(run_hi))
        landing = onp.exp(onp.asarray(theta_star, dtype=float))
        lo = onp.log(run_lo) if lo_bounded else onp.log(min(0.70, 0.9 * float(landing.min())))
        hi = onp.log(run_hi) if hi_bounded else onp.log(max(1.60, 1.1 * float(landing.max())))
        refit_bounds = (lo if lo_bounded else None, hi if hi_bounded else None)
        if not (lo_bounded and hi_bounded):
            note(f"  this run has no multiplier bound on {'either side' if not (lo_bounded or hi_bounded) else ('the low side' if not lo_bounded else 'the high side')}: "
                 f"scanning {float(onp.exp(lo)):.3f}-{float(onp.exp(hi)):.3f} and re-fitting without it")
        penalty = 200.0
        floor = cli.neff_floor

        def total_objective(theta):
            value = 0.0
            for system in systems:
                curve, n_eff = curves[system]
                resid = (curve(theta) - targets[system]) / tolerances[system]
                value = value + jnp.mean(resid ** 2)
                value = value + penalty * jnp.maximum(0.0, floor - n_eff(theta)) ** 2
            return value / len(systems)

        objective = jax.jit(total_objective)
        gradient = jax.jit(jax.grad(total_objective))

        def rms_at(theta):
            parts = [onp.asarray(((curves[s][0](theta) - targets[s]) / tolerances[s]) ** 2)
                     for s in systems]
            return float(onp.sqrt(onp.concatenate(parts).mean()))

        base_rms = rms_at(theta_j)
        note(f"  landing point: combined root-mean-square residual {base_rms:.3f} kJ/mol")
        grid_points = onp.linspace(lo, hi, cli.profile_points)
        profile = {}
        started = time.time()
        for index, group in enumerate(active):
            free = [k for k in range(len(active)) if k != index]
            best_rms, held = [], []
            for pinned in grid_points:
                best = None
                for guess in (onp.array(theta_star)[free], onp.zeros(len(free))):
                    def fun(x, index=index, free=free, pinned=pinned):
                        theta = onp.array(theta_star)
                        theta[index] = pinned
                        theta[free] = x
                        tj = jnp.asarray(theta)
                        return float(objective(tj)), onp.asarray(gradient(tj))[free]
                    candidate = minimize(fun, guess, jac=True, method="L-BFGS-B",
                                         bounds=[refit_bounds] * len(free),
                                         options=dict(maxiter=200, ftol=1e-12, gtol=1e-10))
                    if best is None or candidate.fun < best.fun:
                        best = candidate
                theta = onp.array(theta_star)
                theta[index] = pinned
                theta[free] = best.x
                best_rms.append(rms_at(jnp.asarray(theta)))
                held.append(float(onp.exp(pinned)))
            # The supported interval is the CONTIGUOUS run of in-tolerance grid
            # points containing the value the run actually landed on. Taking
            # min/max of every in-tolerance point instead would report a gap as
            # if it were solid -- which is exactly what happens to
            # backbone<->water, whose profile crosses the tolerance in the
            # middle of the box and comes back under it at the top.
            ok = [r < 1.0 for r in best_rms]
            fitted = float(onp.exp(theta_star[index]))
            centre = int(onp.argmin(onp.abs(onp.array(held) - fitted)))
            if ok[centre]:
                left = centre
                while left > 0 and ok[left - 1]:
                    left -= 1
                right = centre
                while right < len(ok) - 1 and ok[right + 1]:
                    right += 1
                lo_v, hi_v = held[left], held[right]
                whole = left == 0 and right == len(ok) - 1
            else:
                lo_v = hi_v = None
                whole = False
            profile[group] = {"multiplier": held, "rms": best_rms,
                              "fitted": fitted,
                              "supported_lo": lo_v, "supported_hi": hi_v,
                              "n_inside": int(sum(ok)), "n_points": len(ok),
                              "whole_box": whole}
            if whole:
                message = "the whole search box"
            elif lo_v is None:
                message = "no point inside tolerance (not even where the run landed)"
            else:
                message = (f"{lo_v:.2f}-{hi_v:.2f}  "
                           f"({sum(ok)}/{len(ok)} scanned points inside tolerance)")
            note(f"    {group:<20} supported over {message}")
        note(f"  interval scan in {time.time() - started:.0f} s")
        report["profile"] = profile
        report["landing_rms"] = base_rms

    (overview / "identifiability.json").write_text(json.dumps(report, indent=1))
    write_csv(overview, report, active)
    if plt is not None:
        draw(overview, report, active, systems)
    note(f"  wrote identifiability.{{png,csv,json}} to {overview}")


def write_csv(overview, report, active):
    import csv

    with (overview / "identifiability.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["group", "landing_multiplier", "leading_direction_weight",
                         "column_norm", "supported_lo", "supported_hi", "whole_search_box"])
        combined = report["combined"]
        profile = report.get("profile", {})
        for group in active:
            row = profile.get(group, {})
            writer.writerow([
                group,
                f"{report['landing_multipliers'][group]:.6f}",
                f"{combined['leading_direction'][group]:+.4f}",
                f"{combined['column_norms'][group]:.4f}",
                "" if row.get("supported_lo") is None else f"{row['supported_lo']:.3f}",
                "" if row.get("supported_hi") is None else f"{row['supported_hi']:.3f}",
                "yes" if row.get("whole_box") else ("no" if row else ""),
            ])
        writer.writerow([])
        writer.writerow(["reference_iteration", report["reference_iteration"]])
        writer.writerow(["frame_stride", report["stride"]])
        for system, block in report["per_system"].items():
            writer.writerow([f"{system}_condition_number", f"{block['condition']:.2f}"])
            writer.writerow([f"{system}_directions_above_tolerance",
                             block["n_above_tolerance"]])
            writer.writerow([f"{system}_rms_residual_kJ", f"{block['rms_residual']:.4f}"])
        writer.writerow(["combined_condition_number", f"{combined['condition']:.2f}"])
        writer.writerow(["combined_directions_above_tolerance",
                         combined["n_above_tolerance"]])
        writer.writerow(["combined_singular_values",
                         " ".join(f"{v:.4f}" for v in combined["singular"])])


def draw(overview, report, active, systems):
    labels = [PRETTY.get(g, g) for g in active]
    combined = report["combined"]
    has_profile = "profile" in report
    fig, axes = plt.subplots(1, 3 if has_profile else 2,
                             figsize=(15.5 if has_profile else 10.5, 4.4))

    ax = axes[0]
    for system in systems:
        block = report["per_system"][system]
        ax.semilogy(range(1, len(block["singular"]) + 1), block["singular"], "-o", ms=4,
                    lw=1.5, label=f"{system} alone")
    if len(systems) > 1:
        ax.semilogy(range(1, len(combined["singular"]) + 1), combined["singular"], "-^",
                    ms=4, lw=1.8, color="#111111", label="both together")
    ax.axhline(1.0, color="gray", ls="--", lw=1.1)
    ax.text(1.0, 1.1, "fit tolerance", fontsize=7.4, color="gray", va="bottom")
    ax.set_xlabel("direction, best-seen first")
    ax.set_ylabel("strength (kJ/mol per unit log_scale)")
    ax.set_xticks(range(1, len(active) + 1))
    ax.set_title(f"(a) {combined['n_above_tolerance']} of {len(active)} directions measured\n"
                 f"condition number {combined['condition']:.0f}", fontsize=10)
    ax.legend(fontsize=7.4, frameon=False)
    ax.grid(alpha=0.25)

    ax = axes[1]
    weights = onp.array([combined["leading_direction"][g] for g in active])
    order = onp.argsort(-onp.abs(weights))
    y = onp.arange(len(active))
    ax.barh(y, weights[order], color=["#1B6CA8" if w > 0 else "#C1443C" for w in weights[order]],
            height=0.66)
    ax.axvline(0.0, color="gray", lw=0.8)
    ax.set_yticks(y)
    ax.set_yticklabels([labels[j] for j in order], fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel("weight in the best-measured direction")
    ax.set_title("(b) what this run actually measured\n"
                 "the one combination the target pins down", fontsize=10)
    ax.grid(alpha=0.25, axis="x")

    if has_profile:
        ax = axes[2]
        cmap = plt.get_cmap("viridis")
        profile = report["profile"]
        for j, group in enumerate(active):
            row = profile[group]
            ax.plot(row["multiplier"], row["rms"], "-o", ms=3,
                    color=cmap(j / max(len(active) - 1, 1)), lw=1.3,
                    label=PRETTY.get(group, group))
        ax.axhline(1.0, color="#C1443C", ls="--", lw=1.3)
        ax.text(min(profile[active[0]]["multiplier"]), 1.03, "fit tolerance",
                fontsize=7.4, color="#C1443C", va="bottom")
        ax.axhline(report["landing_rms"], color="gray", ls=":", lw=1.1)
        ax.set_xlabel("value the one pinned group is held at")
        ax.set_ylabel("best residual the others can still reach (kJ/mol)")
        ax.set_ylim(bottom=0)
        n_free = sum(1 for g in active if profile[g]["whole_box"])
        ax.set_title(f"(c) {n_free} of {len(active)} groups can sit ANYWHERE in the\n"
                     "search box with the others re-fitted, and still fit", fontsize=10)
        ax.legend(fontsize=6.4, ncol=2, frameon=False)
        ax.grid(alpha=0.25)

    fig.suptitle(f"What {report['run']}'s answer is supported by "
                 f"(at its own landing point, frames from {report['reference_iteration']})",
                 fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(overview / "identifiability.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()
