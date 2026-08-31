#!/usr/bin/env python3
"""Is any single ε multiplier actually pinned down by the dimer curve?
(important.md Q88, reports/parameter_weighting.pdf.)

The singular values say how many *combinations* the target resolves. This says
what that means for one group at a time. For each group in turn, its multiplier
is held fixed at a series of values across the whole search box, the other eight
are re-fitted, and the best residual they can still reach is recorded. A group
whose curve stays flat and under tolerance across the box is not measured by
this target at all; the number the optimizer prints for it came from somewhere
other than the data.

Two things keep the answer honest:

  * the re-fit is bounded by the run's own [--scale-lo, --scale-hi] box, so no
    point is bought with an unphysical force field;
  * a penalty holds the smallest per-window effective sample size at or above
    --neff-floor, so no point is bought with a collapsed weight set either. The
    re-weighting identity is only worth trusting while that number is healthy.

The bank is one frozen reference set. That is the correct setting for a
landscape question -- every candidate is scored on the same frames -- but it is
not a substitute for running fresh simulations at a candidate point, and the
script never claims to be.

Usage:
    python checks/check_group_profile.py                       # cached preflight bank
    python checks/check_group_profile.py --json profile.json
"""
import argparse
import json
import re
import sys
from pathlib import Path

import numpy as onp
from scipy.optimize import minimize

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
K_UMB = 1000.0
DISCARD_FRAMES = 40
FIT_LO, FIT_HI = 0.45, 1.45
PLATEAU_LO, PLATEAU_HI = 1.60, 2.10


def load_landing_point(run_dir, group_order):
    """The multipliers a finished run ended on, in GROUP_ORDER."""
    path = Path(run_dir) / "log" / "group_scales.txt"
    if not path.exists():
        path = FORK / run_dir / "log" / "group_scales.txt"
    blocks = re.findall(r"Iteration\s+(\d+):\s*\n(\{[^}]*\})", path.read_text())
    final = eval(blocks[-1][1])
    return onp.array([onp.log(final[name]) for name in group_order])


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", default="output/dimer_only/dimer-9p-50iter-adagrad",
                        help="the run whose landing point the profile starts from")
    parser.add_argument("--group-scheme", choices=["lumped", "split"], default="split")
    parser.add_argument("--scale-lo", type=float, default=0.70)
    parser.add_argument("--scale-hi", type=float, default=1.60)
    parser.add_argument("--neff-floor", type=float, default=0.30,
                        help="smallest per-window N_eff/N the re-fit is allowed to reach")
    parser.add_argument("--json", default=None)
    cli = parser.parse_args()

    m.configure_group_scheme(cli.group_scheme)
    group_order = list(m.GROUP_ORDER)

    cache = Path(__file__).with_name(f".identifiability_frames_cache_{cli.group_scheme}.npz")
    if not cache.exists():
        raise SystemExit(
            f"{cache} is missing. Run checks/check_identifiability.py "
            f"--group-scheme {cli.group_scheme} once to build it."
        )
    stored = onp.load(cache, allow_pickle=True)
    r_values = stored["r"][:, DISCARD_FRAMES:]
    energies = stored["E"][:, DISCARD_FRAMES:, :]
    centres = stored["centres"]
    n_frames = r_values.shape[1]

    r_j = jnp.asarray(r_values)
    e_j = jnp.asarray(energies)
    centres_j = jnp.asarray(centres)
    grid = onp.round(onp.arange(0.35, 2.1501, 0.025), 4)
    fit_grid = onp.round(onp.arange(FIT_LO, FIT_HI + 1e-9, 0.05), 4)
    rows = jnp.asarray([int(onp.argmin(onp.abs(grid - r))) for r in fit_grid])
    grid_j = jnp.asarray(grid)
    n_k = jnp.asarray([n_frames] * r_values.shape[0], dtype=jnp.float64)
    plateau_mask = ((grid >= PLATEAU_LO) & (grid <= PLATEAU_HI)).astype(float)
    plateau_weights = jnp.asarray(plateau_mask / plateau_mask.sum())

    reference = onp.load(FORK / "targets" / "ff_dimer_303K" / "reference" / "pmf_m21E_Pstar.npz")
    w_target = jnp.asarray(reference["w_target"])
    tolerance = jnp.asarray(reference["tolerance_kJ"])

    penalty_weight = 200.0

    def curve_and_neff(log_scales):
        scales = jnp.exp(log_scales)
        delta_u = e_j @ (scales - 1.0)
        delta_u = delta_u - jnp.min(delta_u, axis=1, keepdims=True)
        boltzmann = jnp.exp(-delta_u / KT)
        weights = boltzmann / jnp.sum(boltzmann, axis=1, keepdims=True)
        n_eff = jnp.exp(-jnp.sum(weights * jnp.log(jnp.clip(weights, 1e-300)), axis=1)) / n_frames
        mu, var = jax.vmap(lambda r, w: pmf_obs.reweighted_moments(r, w))(r_j, boltzmann)
        dAdr = pmf_obs.local_mean_force(mu, var, n_k, centres_j, grid_j, K_UMB, KT)
        A = pmf_obs.integrate_mean_force(dAdr, grid_j)
        w_raw = A + pmf_obs.jacobian_term(grid_j, KT, "radial")
        return (w_raw - jnp.dot(plateau_weights, w_raw))[rows], jnp.min(n_eff)

    def objective(log_scales):
        curve, n_eff = curve_and_neff(log_scales)
        mean_square = jnp.mean(((curve - w_target) / tolerance) ** 2)
        return mean_square + penalty_weight * jnp.maximum(0.0, cli.neff_floor - n_eff) ** 2

    objective_jit = jax.jit(objective)
    objective_grad = jax.jit(jax.grad(objective))
    curve_jit = jax.jit(curve_and_neff)

    start = load_landing_point(cli.run, group_order)
    lo, hi = onp.log(cli.scale_lo), onp.log(cli.scale_hi)
    pinned_values = onp.log(onp.round(onp.linspace(cli.scale_lo, cli.scale_hi, 10), 3))

    start_curve, start_neff = curve_jit(jnp.asarray(start))
    start_rms = float(jnp.sqrt(jnp.mean(((start_curve - w_target) / tolerance) ** 2)))
    print(f"{cli.run} landing point: root-mean-square residual {start_rms:.3f} kJ/mol, "
          f"smallest N_eff/N {float(start_neff):.3f}")
    print(f"re-fit bounded to [{cli.scale_lo}, {cli.scale_hi}], "
          f"N_eff/N held at or above {cli.neff_floor}\n")

    header = f"{'group':<20}" + "".join(f"{onp.exp(v):>7.2f}" for v in pinned_values)
    print("Best dimer-curve residual (kJ/mol) reachable with one group pinned:")
    print(header)
    print("-" * len(header))

    results = {}
    for index, name in enumerate(group_order):
        free = [k for k in range(len(group_order)) if k != index]
        residuals, neffs, vectors = [], [], []
        for pinned in pinned_values:
            best = None
            for guess in (onp.array(start)[free], onp.zeros(len(free))):
                def fun(x):
                    theta = onp.array(start)
                    theta[index] = pinned
                    theta[free] = x
                    theta_j = jnp.asarray(theta)
                    return (float(objective_jit(theta_j)),
                            onp.asarray(objective_grad(theta_j))[free])
                candidate = minimize(fun, guess, jac=True, method="L-BFGS-B",
                                     bounds=[(lo, hi)] * len(free),
                                     options=dict(maxiter=500, ftol=1e-13, gtol=1e-11))
                if best is None or candidate.fun < best.fun:
                    best = candidate
            theta = onp.array(start)
            theta[index] = pinned
            theta[free] = best.x
            curve, n_eff = curve_jit(jnp.asarray(theta))
            residuals.append(float(jnp.sqrt(jnp.mean(((curve - w_target) / tolerance) ** 2))))
            neffs.append(float(n_eff))
            vectors.append(theta.tolist())
        results[name] = dict(mult=onp.exp(pinned_values).tolist(), rms=residuals,
                             neff=neffs, theta=vectors,
                             fitted=float(onp.exp(start[index])))
        print(f"{name:<20}" + "".join(f"{v:>7.3f}" for v in residuals))

    print("\nSmallest N_eff/N at those points:")
    print(header)
    print("-" * len(header))
    for name in group_order:
        print(f"{name:<20}" + "".join(f"{v:>7.3f}" for v in results[name]["neff"]))

    inside = [name for name in group_order
              if max(results[name]["rms"]) < 1.0]
    print(f"\n{len(inside)} of {len(group_order)} groups can be pinned ANYWHERE in "
          f"[{cli.scale_lo}, {cli.scale_hi}] and the other groups still fit inside "
          f"the 1.0 kJ/mol tolerance:")
    for name in inside:
        print(f"   {name}")

    if cli.json:
        Path(cli.json).write_text(json.dumps(dict(
            run=cli.run, landing_rms=start_rms, neff_floor=cli.neff_floor,
            bounds=[cli.scale_lo, cli.scale_hi], profile=results), indent=1))
        print(f"Wrote {cli.json}")


if __name__ == "__main__":
    main()
