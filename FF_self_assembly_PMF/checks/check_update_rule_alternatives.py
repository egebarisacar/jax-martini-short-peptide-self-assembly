#!/usr/bin/env python3
"""What would a different update rule have returned? (important.md Q88.)

Identical loss, identical frozen reference bank, identical step count, identical
[--scale-lo, --scale-hi] bounds. The only thing that changes between the rows is
the rule that turns a gradient into a step. If the returned parameter set were
set by the data, the rows would agree.

This is a frozen-bank experiment, not a DiffTRe run: no resampling happens, so
none of these rows is a substitute for the real loop. It answers one question
only -- how much of the answer comes from the update rule -- and the smallest
effective sample size is reported for every row so it is visible when a rule has
walked out of the region where re-weighting is meaningful.

The comparison rows:

  adagrad         what every run in this fork has used
  adam, rmsprop   the other per-coordinate normalisers on the CLI
  plain gradient  the gradient's own magnitude decides the step; NOT on the CLI
                  today (choose_optimizer offers no `sgd`)
  Levenberg-      the standard treatment for a small, badly conditioned
  Marquardt       parameter-estimation problem: precondition by the curvature
                  (J^T J) and damp the directions the data cannot see

Usage:
    python checks/check_update_rule_alternatives.py
    python checks/check_update_rule_alternatives.py --n-steps 50 --json out.json
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as onp

FORK = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(FORK))

import jax

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import optax

import opt_wet_m3 as m
from observables import pmf as pmf_obs

KB = 0.008314462618
TEMP = 303.0
KT = KB * TEMP
K_UMB = 1000.0
DISCARD_FRAMES = 40
FIT_LO, FIT_HI = 0.45, 1.45
PLATEAU_LO, PLATEAU_HI = 1.60, 2.10

# The drift-regularizer weights compute_drift_lambda_defaults() produces for the
# nine-group split scheme with --drift-split-normalize on (the default).
DRIFT_LAMBDA_SPLIT = {
    "S_ring_S_ring": 0.20 / 3, "S_ring_T_ring": 0.20 / 3, "T_ring_T_ring": 0.20 / 3,
    "S_ring_backbone": 0.02 / 2, "T_ring_backbone": 0.02 / 2,
    "S_ring_water": 0.50 / 2, "T_ring_water": 0.50 / 2,
    "backbone_backbone": 0.20, "backbone_water": 0.50,
}


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--n-steps", type=int, default=50)
    parser.add_argument("--lr", type=float, default=0.02)
    parser.add_argument("--scale-lo", type=float, default=0.70)
    parser.add_argument("--scale-hi", type=float, default=1.60)
    parser.add_argument("--json", default=None)
    cli = parser.parse_args()

    m.configure_group_scheme("split")
    order = list(m.GROUP_ORDER)

    cache = Path(__file__).with_name(".identifiability_frames_cache_split.npz")
    if not cache.exists():
        raise SystemExit(f"{cache} is missing. Run checks/check_identifiability.py "
                         "--group-scheme split once to build it.")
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
    lam = jnp.asarray([DRIFT_LAMBDA_SPLIT[name] for name in order])
    gamma = 1.0 / len(fit_grid)

    def curve(log_scales):
        scales = jnp.exp(log_scales)
        delta_u = e_j @ (scales - 1.0)
        delta_u = delta_u - jnp.min(delta_u, axis=1, keepdims=True)
        boltzmann = jnp.exp(-delta_u / KT)
        mu, var = jax.vmap(lambda r, w: pmf_obs.reweighted_moments(r, w))(r_j, boltzmann)
        dAdr = pmf_obs.local_mean_force(mu, var, n_k, centres_j, grid_j, K_UMB, KT)
        A = pmf_obs.integrate_mean_force(dAdr, grid_j)
        w_raw = A + pmf_obs.jacobian_term(grid_j, KT, "radial")
        return (w_raw - jnp.dot(plateau_weights, w_raw))[rows]

    def loss(log_scales):
        residual = (curve(log_scales) - w_target) / tolerance
        return jnp.sqrt(jnp.sum(gamma * pmf_obs.huber(residual, 3.0))
                        + jnp.sum(lam * log_scales ** 2))

    def smallest_n_eff(log_scales):
        scales = jnp.exp(jnp.asarray(log_scales))
        delta_u = e_j @ (scales - 1.0)
        delta_u = delta_u - jnp.min(delta_u, axis=1, keepdims=True)
        boltzmann = jnp.exp(-delta_u / KT)
        weights = boltzmann / jnp.sum(boltzmann, axis=1, keepdims=True)
        per_window = jnp.exp(-jnp.sum(weights * jnp.log(jnp.clip(weights, 1e-300)), axis=1))
        return float(jnp.min(per_window)) / n_frames

    loss_jit = jax.jit(loss)
    value_and_grad = jax.jit(jax.value_and_grad(loss))
    curve_jit = jax.jit(curve)
    jacobian_jit = jax.jit(jax.jacrev(curve))

    lo, hi = onp.log(cli.scale_lo), onp.log(cli.scale_hi)

    def run_optax(transform):
        theta = jnp.zeros(len(order))
        state = transform.init(theta)
        for _ in range(cli.n_steps):
            _, gradient = value_and_grad(theta)
            updates, state = transform.update(gradient, state, theta)
            theta = jnp.clip(optax.apply_updates(theta, updates), lo, hi)
        return onp.asarray(theta)

    def run_levenberg_marquardt(radius, damping=1.0):
        """Same trust-region size per step as Adagrad's own average travel."""
        theta = onp.zeros(len(order))
        mu = damping
        tolerance_np = onp.asarray(tolerance)
        lam_np = onp.asarray(lam)
        n_bins = len(fit_grid)
        for _ in range(cli.n_steps):
            theta_j = jnp.asarray(theta)
            J = onp.asarray(jacobian_jit(theta_j)) / tolerance_np[:, None]
            residual = onp.asarray((curve_jit(theta_j) - w_target) / tolerance)
            hessian = (J.T @ J) / n_bins + onp.diag(lam_np)
            gradient = (J.T @ residual) / n_bins + lam_np * theta
            for _attempt in range(40):
                step = -onp.linalg.solve(hessian + mu * onp.eye(len(order)), gradient)
                if onp.linalg.norm(step) <= radius:
                    break
                mu *= 2.0
            candidate = onp.clip(theta + step, lo, hi)
            if float(loss_jit(jnp.asarray(candidate))) < float(loss_jit(jnp.asarray(theta))):
                theta, mu = candidate, max(mu / 1.5, 1e-6)
            else:
                mu *= 3.0
        return theta

    # Adagrad's own mean per-step travel, so the trust region is matched.
    radius = cli.lr * 2 * onp.sqrt(cli.n_steps) / cli.n_steps

    # Every rule --optimizer-type actually accepts, in the order choose_optimizer
    # lists them, plus the curvature-preconditioned step for reference. The
    # trained quantity here is ONE array of nine numbers, i.e. a single "layer",
    # so the layer-wise rules (lamb/lars/fromage) see one group -- worth knowing
    # before reading their rows, because a scalar rescale of the whole vector
    # leaves the RELATIVE per-group sizes alone.
    candidates = {}
    for label, builder in [
        (f"sgd, lr {cli.lr}", lambda: optax.sgd(cli.lr)),
        (f"sgd, lr {cli.lr / 4}", lambda: optax.sgd(cli.lr / 4)),
        (f"adagrad, lr {cli.lr} (the default)", lambda: optax.adagrad(cli.lr)),
        (f"adam, lr {cli.lr}", lambda: optax.adam(cli.lr)),
        (f"rmsprop, lr {cli.lr}", lambda: optax.rmsprop(cli.lr)),
        (f"yogi, lr {cli.lr}", lambda: optax.yogi(cli.lr)),
        (f"lamb, lr {cli.lr}", lambda: optax.lamb(cli.lr)),
        (f"lars, lr {cli.lr}", lambda: optax.lars(cli.lr)),
        (f"fromage, lr {cli.lr}", lambda: optax.fromage(cli.lr)),
        (f"lbfgs, lr {cli.lr}", lambda: optax.lbfgs(cli.lr)),
    ]:
        try:
            candidates[label] = run_optax(builder())
        except Exception as exc:                                  # noqa: BLE001
            # lbfgs is the expected casualty: optax's implementation wants the
            # objective itself for its line search, which this fork never passes.
            print(f"  {label}: NOT USABLE as called -- {type(exc).__name__}: "
                  f"{str(exc).splitlines()[0][:110]}")
    candidates["Levenberg-Marquardt (not on the CLI)"] = run_levenberg_marquardt(radius)

    # The one number that says whether a rule kept the loss's own weighting:
    # the correlation between how sensitive the loss is to each group and how far
    # that group ended up moving. +1 means the weighting survived intact.
    base_gradient = onp.abs(onp.asarray(jax.grad(loss)(jnp.zeros(len(order)))))

    print(f"Same loss, same frozen {r_values.shape[0]}-window Martini-3 bank "
          f"({n_frames} frames per window),")
    print(f"same {cli.n_steps} steps, same [{cli.scale_lo}, {cli.scale_hi}] bounds. "
          "Only the update rule differs.\n")
    header = f"{'group':<22}" + "".join(f"{name.split(',')[0][:15]:>17}" for name in candidates)
    print(header)
    print("-" * len(header))
    for j, name in enumerate(order):
        print(f"{name:<22}" + "".join(f"{onp.exp(theta[j]):>17.4f}"
                                      for theta in candidates.values()))
    print()
    results = {}
    for label, theta in candidates.items():
        theta_j = jnp.asarray(theta)
        w = curve_jit(theta_j)
        residual_rms = float(jnp.sqrt(jnp.mean(((w - w_target) / tolerance) ** 2)))
        moves = onp.abs(theta)
        corr = float(onp.corrcoef(base_gradient, moves)[0, 1]) if moves.std() > 0 else float("nan")
        results[label] = dict(
            multipliers={name: float(onp.exp(theta[j])) for j, name in enumerate(order)},
            loss=float(loss_jit(theta_j)), residual_rms=residual_rms,
            depth=float(-jnp.min(w)), min_n_eff=smallest_n_eff(theta),
            move_spread=float(moves.max() / max(moves.min(), 1e-12)),
            corr_with_sensitivity=corr,
            # The max/min ratio explodes whenever one parameter happens to sit
            # near its starting value, so the spread is also reported as a
            # coefficient of variation, which does not.
            move_dispersion=float(moves.std() / moves.mean()),
        )
        r = results[label]
        print(f"  {label:<36} loss {r['loss']:.4f}  resid {r['residual_rms']:.3f}  "
              f"depth {r['depth']:6.3f}  minNeff {r['min_n_eff']:.3f}  "
              f"spread {r['move_spread']:7.2f}x  disp {r['move_dispersion']:.2f}  "
              f"corr(sensitivity, move) {r['corr_with_sensitivity']:+.3f}")

    dispersion = onp.array([r["move_dispersion"] for r in results.values()])
    print(f"\nAcross the {len(results)} rules the dispersion of per-group movement ranges "
          f"{dispersion.min():.2f} to {dispersion.max():.2f}, on identical data.")
    if cli.json:
        Path(cli.json).write_text(json.dumps(results, indent=1))
        print(f"Wrote {cli.json}")


if __name__ == "__main__":
    main()
