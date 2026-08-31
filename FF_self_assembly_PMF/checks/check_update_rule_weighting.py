#!/usr/bin/env python3
"""Does the DATA decide how far each epsilon multiplier moves, or does the
UPDATE RULE decide it? (important.md Q88, reports/parameter_weighting.pdf.)

Reads a finished run's own log/ files -- grads.txt, group_scales.txt,
params.txt -- and answers three questions with no new simulation:

  1. How far apart are the per-group gradient magnitudes the loss produces?
  2. How far apart are the per-group parameter steps that actually happened?
  3. Does replaying the logged gradients through the run's own optimizer
     reproduce the logged parameter trajectory? (A yes proves the answer to
     question 2 is a property of the update rule and nothing else.)

Adagrad's update is  dtheta_g = -lr * g_g / sqrt(a0 + sum_t g_g,t^2),
with optax's default a0 = 0.1. The denominator carries the same units as the
numerator, so the gradient's SIZE cancels and only its SIGN survives once
|g| >> sqrt(a0) = 0.316. Every group whose gradient clears that threshold
therefore takes the same step, however different their sensitivities are.

Usage:
    python checks/check_update_rule_weighting.py                  # every run
    python checks/check_update_rule_weighting.py --run output/dimer_80mer/dimer_80mer-9p-50iter-adagrad
    python checks/check_update_rule_weighting.py --json out.json
"""
import argparse
import json
import re
import sys
from pathlib import Path

import numpy as onp

FORK = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(FORK))

# The active GROUP_ORDER is what grads.txt's columns are written in; the
# group_scales.txt dict is alphabetical, so the two need mapping onto each
# other before any per-group number is compared (getting this wrong silently
# pairs one group's gradient with another group's step).
GROUP_ORDER_LUMPED = ["aromatic_aromatic", "aromatic_backbone", "aromatic_water",
                      "backbone_water", "backbone_backbone"]
GROUP_ORDER_SPLIT = ["S_ring_S_ring", "S_ring_T_ring", "T_ring_T_ring",
                     "S_ring_backbone", "T_ring_backbone", "S_ring_water",
                     "T_ring_water", "backbone_backbone", "backbone_water"]
GROUP_ORDER_SPLIT_WATER = GROUP_ORDER_SPLIT + ["water_water"]

ADAGRAD_INITIAL_ACCUMULATOR = 0.1   # optax.adagrad's own default
ADAGRAD_EPS = 1e-7


def parse_params(path):
    values = {}
    for line in path.read_text().splitlines():
        if ":" in line:
            key, value = line.split(":", 1)
            values[key.strip()] = value.strip()
    return values


def parse_group_scales(path):
    blocks = re.findall(r"Iteration\s+(\d+):\s*\n(\{[^}]*\})", path.read_text())
    if not blocks:
        return None, None
    dicts = [eval(block) for _, block in blocks]
    names = sorted(dicts[0].keys())
    return names, onp.array([[d[name] for name in names] for d in dicts])


def parse_grads(path):
    rows = re.findall(r"Array\(\[([^\]]+)\]", path.read_text(), re.S)
    parsed = [[float(v) for v in re.split(r"[,\s]+", row.strip()) if v] for row in rows]
    if not parsed:
        return None
    width = max(len(row) for row in parsed)
    return onp.array([row for row in parsed if len(row) == width])


def resolve_group_order(params, n_columns, scale_names):
    """Which group each gradient column belongs to.

    grads.txt's columns are written in GROUP_ORDER, and a run started before a
    group existed has a GROUP_ORDER that is a PREFIX of today's -- phase6/6b/6c
    predate `backbone_backbone` and log four columns against today's five, and
    every split run predates `water_water` unless it passed
    --include-water-water. Returns None rather than guessing if the run's own
    logged group names do not line up with that prefix, because a wrong mapping
    silently pairs one group's gradient with another group's step.
    """
    full = GROUP_ORDER_SPLIT_WATER if params.get("group_scheme") == "split" else GROUP_ORDER_LUMPED
    order = full[:n_columns]
    if set(order) != set(scale_names) or len(order) != n_columns:
        return None
    return order


def replay_update_rule(gradients, learning_rate, start, trainable_mask, optimizer_type):
    """optax.adagrad and optax.sgd, transcribed. Returns the log-space
    trajectory the rule implies, or None for a rule not transcribed here.

    Two details that must match opt_wet_m3.run() or the comparison is not a
    test of anything. `grads.txt` is written BEFORE --freeze-groups zeroes the
    frozen columns, so the mask has to be applied here too; and a run may start
    from multipliers other than 1.0 (`2ndstart`), so the trajectory starts at
    that run's own initial log-scales rather than at zero.
    """
    if optimizer_type not in ("adagrad", "sgd"):
        return None
    accumulator = onp.full(gradients.shape[1], ADAGRAD_INITIAL_ACCUMULATOR)
    theta = onp.array(start, dtype=float)
    trajectory = [theta.copy()]
    for gradient in gradients:
        gradient = gradient * trainable_mask
        if optimizer_type == "adagrad":
            accumulator = accumulator + gradient * gradient
            theta = theta - learning_rate * gradient / onp.sqrt(accumulator + ADAGRAD_EPS)
        else:  # sgd
            theta = theta - learning_rate * gradient
        trajectory.append(theta.copy())
    return onp.array(trajectory)


def analyse(run_dir):
    log_dir = run_dir / "log"
    for name in ("grads.txt", "group_scales.txt", "params.txt"):
        if not (log_dir / name).exists():
            return None
    params = parse_params(log_dir / "params.txt")
    scale_names, scales = parse_group_scales(log_dir / "group_scales.txt")
    gradients = parse_grads(log_dir / "grads.txt")
    if scales is None or gradients is None or len(scales) < 3:
        return None
    learning_rate = float(params.get("lr", "nan"))
    order = resolve_group_order(params, gradients.shape[1], scale_names)
    if order is None:
        return None

    log_scales = onp.log(scales)
    steps = onp.diff(log_scales, axis=0)
    n = min(len(gradients), len(steps))
    column = [scale_names.index(name) for name in order]

    trainable = [j for j in range(len(order))
                 if not onp.allclose(steps[:n, column[j]], 0.0)]
    if len(trainable) < 2:
        return None

    mean_abs_gradient = onp.abs(gradients[:n]).mean(axis=0)
    mean_abs_step = onp.abs(steps[:n][:, column]).mean(axis=0)
    total_move = log_scales[-1, column] - log_scales[0, column]

    result = {
        "run": run_dir.name,
        "scheme": params.get("group_scheme", "lumped"),
        "optimizer": params.get("optimizer_type"),
        "learning_rate": learning_rate,
        "n_iterations": int(n),
        "freeze_groups": params.get("freeze_groups", ""),
        "groups": [],
    }
    for j in trainable:
        result["groups"].append({
            "group": order[j],
            "mean_abs_gradient": float(mean_abs_gradient[j]),
            "mean_abs_step": float(mean_abs_step[j]),
            "total_log_move": float(total_move[j]),
            "final_multiplier": float(scales[-1, column[j]]),
        })
    g = onp.array([r["mean_abs_gradient"] for r in result["groups"]])
    s = onp.array([r["mean_abs_step"] for r in result["groups"]])
    result["gradient_spread"] = float(g.max() / g.min())
    result["step_spread"] = float(s.max() / s.min())
    result["corr_gradient_step"] = float(onp.corrcoef(g, s)[0, 1])

    trainable_mask = onp.zeros(len(order))
    trainable_mask[trainable] = 1.0
    start = log_scales[0, column]
    replay = replay_update_rule(gradients[:n], learning_rate, start, trainable_mask,
                                params.get("optimizer_type"))
    if replay is not None:
        logged = log_scales[:n + 1, column]
        result["replay_max_abs_difference"] = float(
            onp.abs(replay[:len(logged)] - logged).max()
        )
        if params.get("optimizer_type") == "adagrad":
            first = gradients[0]
            result["first_step_fraction_of_lr"] = {
                order[j]: float(onp.abs(first[j])
                                / onp.sqrt(ADAGRAD_INITIAL_ACCUMULATOR + first[j] ** 2))
                for j in trainable
            }
    return result


def print_result(result):
    print("=" * 96)
    print(f"{result['run']}   optimizer {result['optimizer']}, lr {result['learning_rate']}, "
          f"scheme {result['scheme']}, {result['n_iterations']} iterations")
    if result["freeze_groups"]:
        print(f"   frozen: {result['freeze_groups']}")
    print(f"   {'group':<22}{'mean |gradient|':>17}{'mean |step|':>13}"
          f"{'|step| / lr':>13}{'final multiplier':>18}")
    for row in result["groups"]:
        print(f"   {row['group']:<22}{row['mean_abs_gradient']:>17.3f}"
              f"{row['mean_abs_step']:>13.5f}"
              f"{row['mean_abs_step'] / result['learning_rate']:>13.3f}"
              f"{row['final_multiplier']:>18.4f}")
    print(f"   gradient magnitudes span   {result['gradient_spread']:8.2f}x across the trained groups")
    print(f"   realised steps span        {result['step_spread']:8.2f}x")
    print(f"   correlation between them   {result['corr_gradient_step']:+8.3f}")
    if "replay_max_abs_difference" in result:
        print(f"   replaying the logged gradients through {result['optimizer']} reproduces the "
              f"logged")
        print(f"   parameter trajectory to {result['replay_max_abs_difference']:.2e} in log-space.")
    fractions = result.get("first_step_fraction_of_lr")
    if fractions:
        saturated = sum(1 for v in fractions.values() if v > 0.9)
        print(f"   on iteration 0, {saturated} of {len(fractions)} groups already take a step "
              f"within 10 % of the learning-rate ceiling.")


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", default=None,
                        help="one run directory; default is every run under output/")
    parser.add_argument("--output-dir", default=str(FORK / "output"))
    parser.add_argument("--json", default=None, help="also write the numbers here")
    cli = parser.parse_args()

    if cli.run:
        candidates = [Path(cli.run)]
    else:
        candidates = sorted(p for p in Path(cli.output_dir).iterdir()
                            if p.is_dir() and (p / "log" / "grads.txt").exists())

    results = []
    for run_dir in candidates:
        result = analyse(run_dir)
        if result is None:
            continue
        results.append(result)
        print_result(result)

    if not results:
        print("No run with a usable log/ directory was found.")
        return
    print("=" * 96)
    by_rule = {}
    for r in results:
        by_rule.setdefault(r["optimizer"], []).append(r)
    for rule, rows in sorted(by_rule.items()):
        g = onp.array([r["gradient_spread"] for r in rows])
        s_ = onp.array([r["step_spread"] for r in rows])
        print(f"Across {len(rows)} {rule} run(s): gradient magnitudes span "
              f"{g.min():.2f}x to {g.max():.2f}x, "
              f"realised steps span {s_.min():.2f}x to {s_.max():.2f}x.")
    if cli.json:
        Path(cli.json).write_text(json.dumps(results, indent=1))
        print(f"Wrote {cli.json}")


if __name__ == "__main__":
    main()
