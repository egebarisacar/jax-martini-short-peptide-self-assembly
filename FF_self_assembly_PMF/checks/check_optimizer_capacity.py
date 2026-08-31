#!/usr/bin/env python3
"""Can each optimizer on `--optimizer-type` learn HOW FAR each non-bonded
parameter should move? (important.md Q101, reports/parameter_weighting.pdf §17.)

The question is not which rule fits best. It is narrower and comes first: when
the loss says one epsilon group matters eight times more than another, does the
rule pass that on to the step, or throw it away?

THE TEST ISOLATES THE RULE FROM EVERYTHING ELSE. Every rule is handed the SAME
fixed gradient vector for the same number of steps, starting from log s = 0,
which is where every run in this fork starts. Nothing else varies -- no loss, no
simulation, no resampling. So the total distance each group travels is a
property of the update rule and of nothing else.

Read the result like this. The gradient's own components span a factor of 8.11.
A rule that passes the loss's weighting through moves the nine groups by
distances that also span 8.11 and correlate with the gradient at +1.000. A rule
that throws it away moves them all the same distance, spread 1.00, correlation
undefined.

⚑ The fixed gradient is the MEASURED per-group mean of |dL/dlog s_g| over
phase13e's own 50 iterations, not an invented vector.

Usage:
    python checks/check_optimizer_capacity.py
    python checks/check_optimizer_capacity.py --n-steps 50 --json out.json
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

# dimer-9p-50iter-adagrad (formerly phase13e-dimer-split_5to9p-50iter), mean |dL/dlog s_g| over its own 50 logged
# gradients, in GROUP_ORDER_SPLIT order. Spread 3.060 / 0.377 = 8.11x.
GROUPS = ["S_ring_S_ring", "S_ring_T_ring", "T_ring_T_ring", "S_ring_backbone",
          "T_ring_backbone", "S_ring_water", "T_ring_water",
          "backbone_backbone", "backbone_water"]
GRADIENT = onp.array([0.385, 0.810, 0.570, 0.480, 0.377, 0.710, 0.801, 1.326, 3.060])
SIGNS = onp.array([-1, -1, -1, -1, -1, +1, +1, -1, +1], dtype=float)   # measured directions

# Every name choose_optimizer accepts, plus the learning rate each was measured
# at in important.md Q88.22.
RULES = [
    ("sgd", 0.005), ("sgd", 0.02),
    ("adagrad", 0.02), ("adam", 0.02), ("rmsprop", 0.02), ("yogi", 0.02),
    ("lamb", 0.02), ("lars", 0.02), ("fromage", 0.02),
    ("lbfgs", 0.02),
]
FAMILY = {"sgd": "plain",
          "adagrad": "per-coordinate", "adam": "per-coordinate",
          "rmsprop": "per-coordinate", "yogi": "per-coordinate",
          "lamb": "layer-wise", "lars": "layer-wise", "fromage": "layer-wise",
          "lbfgs": "curvature"}


def run_rule(name, lr, n_steps, start):
    """Total distance each group travels under a CONSTANT gradient. Returns
    None with a reason when the rule cannot be run at all."""
    grad = jnp.asarray(GRADIENT * SIGNS)
    params = jnp.full(len(GROUPS), float(start))
    try:
        opt = m.choose_optimizer(name, lr)
        state = opt.init(params)
    except Exception as exc:                       # noqa: BLE001
        return None, f"{type(exc).__name__}: {exc}"
    travelled = onp.zeros(len(GROUPS))
    for _ in range(n_steps):
        try:
            updates, state = opt.update(grad, state, params)
        except Exception as exc:                   # noqa: BLE001
            return None, f"{type(exc).__name__}: {str(exc)[:90]}"
        params = optax.apply_updates(params, updates)
        travelled += onp.abs(onp.asarray(updates))
    return travelled, None


def summarise(travelled):
    spread = float(travelled.max() / travelled.min()) if travelled.min() > 0 else float("inf")
    corr = (float(onp.corrcoef(GRADIENT, travelled)[0, 1])
            if travelled.std() > 1e-15 else float("nan"))
    return spread, corr


# A rule whose largest group travels less than this in log space over the whole
# run has not moved the parameters at all, whatever its spread says: a ratio of
# two numbers near zero carries no information.
FROZEN = 1e-4


def verdict_for(travelled, spread, grad_spread):
    if travelled.max() < FROZEN:
        return "FROZEN, never moves"
    if spread > 0.9 * grad_spread:
        return "keeps the weighting"
    if spread < 1.10:
        return "erases the weighting"
    return "keeps part of it"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-steps", type=int, default=50)
    ap.add_argument("--json", type=Path)
    args = ap.parse_args()

    grad_spread = float(GRADIENT.max() / GRADIENT.min())
    # Two starting points, because three of the rules scale by the length of the
    # parameter vector and every run in this fork starts at log s = 0, where that
    # length is zero. Reporting only the fork's own start would hide why they
    # behave as they do; reporting only a displaced start would hide that the
    # fork never uses one.
    starts = [0.0, 0.1]
    print(f"Fixed gradient, {len(GROUPS)} groups, spread {grad_spread:.2f}x, "
          f"{args.n_steps} steps.")
    print("A rule that passes the loss's weighting through shows a distance spread "
          f"of {grad_spread:.2f}. One that erases it shows 1.00.\n")
    print(f"{'rule':16s} {'family':16s} {'spread':>8s} {'largest step':>14s}"
          f" {'spread':>8s} {'largest step':>14s}  verdict at log s = 0")
    print(f"{'':16s} {'':16s} {'from log s = 0':>23s} {'from log s = 0.1':>23s}")

    out = {}
    for name, lr in RULES:
        key = f"{name} lr {lr}"
        row = {"family": FAMILY[name]}
        cells, verdict = [], None
        for start in starts:
            travelled, err = run_rule(name, lr, args.n_steps, start)
            if travelled is None:
                row["runnable"] = False
                row["error"] = err
                break
            spread, corr = summarise(travelled)
            biggest = float(travelled.max() / args.n_steps)
            cells.append((spread, biggest))
            row[f"start_{start:g}"] = {
                "spread": spread, "corr": corr, "largest_step": biggest,
                "distance": {g: float(t) for g, t in zip(GROUPS, travelled)}}
            if start == 0.0:
                verdict = verdict_for(travelled, spread, grad_spread)
                row["verdict"] = verdict
        if not cells:
            print(f"{key:16s} {FAMILY[name]:16s} {'--':>8s} {'--':>14s} {'--':>8s}"
                  f" {'--':>14s}  NOT RUNNABLE")
            print(f"{'':34s}{row['error']}")
            out[key] = row
            continue
        row["runnable"] = True
        (s0, b0), (s1, b1) = cells
        print(f"{key:16s} {FAMILY[name]:16s} {s0:8.2f} {b0:14.3e} {s1:8.2f} {b1:14.3e}"
              f"  {verdict}")
        out[key] = row

    if args.json:
        args.json.write_text(json.dumps(
            {"gradient": dict(zip(GROUPS, GRADIENT.tolist())),
             "gradient_spread": grad_spread, "n_steps": args.n_steps,
             "frozen_threshold": FROZEN, "rules": out}, indent=1))
        print(f"\nwrote {args.json}")


if __name__ == "__main__":
    main()
