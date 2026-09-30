#!/usr/bin/env python3
"""compare_shape_targets.py -- are two 80-molecule detachment curves different ENOUGH
to be worth training against separately?

WHY THIS EXISTS, AND WHAT "DIFFERENT ENOUGH" MEANS HERE
-------------------------------------------------------
The user's question, 2026-09-11: "if the free-energy curves of the new shapes turn out to
be very close to the current 80-molecule one, there may be no point in using them."

That question has a precise answer, because the optimizer does not see a curve, it sees a
residual. loss_fn divides every point's deviation by that point's own tolerance,

    residual(r) = (w_model(r) - w_target(r)) / tolerance(r)

and the tolerance is the bootstrap error at that point, floored at 1.0 kJ/mol
(build_80mer_target.py). So two target curves that differ everywhere by less than the
tolerance are, to the loss, the SAME target. That is the criterion this script measures:

    D = root mean square over the shared fit grid of (w_A - w_B) / tolerance_pooled
    tolerance_pooled(r) = sqrt(tolerance_A(r)^2 + tolerance_B(r)^2) / sqrt(2)

    D <  1.0   the two curves are indistinguishable to the loss. Training against both
               is training against one target twice.
    D >= 1.0   the curves differ by more than their own measurement error, so they are
               genuinely two targets.

⚑ D IS NOT A DECISION ON ITS OWN, and the reason matters. A large D says the two curves
sit at different HEIGHTS; it says nothing about whether they pull the parameters in
different DIRECTIONS. Two shapes whose curves differ by 10 kJ/mol can still have parallel
sensitivity columns dw/dlog(eps), in which case stacking them in one loss adds rows to the
Jacobian and no new resolvable direction. The direction question is answered by
checks/check_two_profile_identifiability.py, which reads iteration-0 frames and reports
how many independent directions each curve resolves alone and all of them stacked. Read
both before committing to a combined training.

⚑ AND ONE COMPARISON IN THIS SCRIPT IS NOT PROTOCOL-EQUIVALENT. The four September
shapes are all measured the same way: backbone restraint k = 125 kJ/mol/nm^2, umbrella
k = 600 kJ/mol/nm^2, 5 ns equilibration then 25 ns per window, first 5 ns of production
discarded, 30 windows from 1.70 to 4.60 nm. The CARVED DROPLET target every existing
training used was measured at k = 1000, 50 ns windows with 10 ns discarded, 24 windows
from 2.70 to 5.00 nm. So a shape-against-droplet difference carries the restraint and the
window length inside it and cannot be attributed to shape. A shape-against-shape
difference can. The script labels every pair accordingly and refuses to quote a
shape-against-droplet D without that sentence.

Usage:
    compare_shape_targets.py --npz sphere=<a.npz> vesicle=<b.npz> ... [--json out.json]
    compare_shape_targets.py --targets-root targets --shapes sphere,vesicle,bidisc,torus

Each .npz is a build_80mer_target.py reference file: r_fit, w_target, tolerance_kJ,
bootstrap_err_kJ, depth, position.
"""
from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import numpy as onp

FORK = Path(__file__).resolve().parent.parent

# Measured on the built structures, 2026-09-11, and printed here so a reader does not
# have to trust a name: the protocol each family of curves was measured under.
PROTOCOLS = {
    "september_shape": ("backbone restraint k = 125 kJ/mol/nm^2, 30 windows 1.70-4.60 nm, "
                        "5 ns equilibration then 25 ns, first 5 ns discarded"),
    "carved_droplet": ("backbone restraint k = 1000 kJ/mol/nm^2, 24 windows 2.70-5.00 nm, "
                       "50 ns each, first 10 ns discarded"),
}


def load(path):
    d = onp.load(path)
    return {"r": onp.asarray(d["r_fit"], dtype=float),
            "w": onp.asarray(d["w_target"], dtype=float),
            "tol": onp.asarray(d["tolerance_kJ"], dtype=float),
            "depth": float(d["depth"]), "position": float(d["position"])}


def compare(a, b):
    """D on the shared fit grid, plus what the shared grid actually was."""
    # Round to 4 decimals before intersecting: both grids are built by arange and can
    # differ in the last bit even where they mean the same separation.
    ra, rb = onp.round(a["r"], 4), onp.round(b["r"], 4)
    shared = onp.intersect1d(ra, rb)
    if shared.size == 0:
        return None
    ia = onp.searchsorted(ra, shared)
    ib = onp.searchsorted(rb, shared)
    dw = a["w"][ia] - b["w"][ib]
    pooled = onp.sqrt((a["tol"][ia] ** 2 + b["tol"][ib] ** 2) / 2.0)
    scaled = dw / pooled
    return {"n_shared_points": int(shared.size),
            "shared_range_nm": [float(shared.min()), float(shared.max())],
            "rms_scaled": float(onp.sqrt(onp.mean(scaled ** 2))),
            "max_scaled": float(onp.max(onp.abs(scaled))),
            "rms_kJ_per_mol": float(onp.sqrt(onp.mean(dw ** 2))),
            "max_kJ_per_mol": float(onp.max(onp.abs(dw))),
            "depth_difference_kJ_per_mol": float(a["depth"] - b["depth"]),
            "mean_pooled_tolerance_kJ_per_mol": float(pooled.mean())}


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--npz", nargs="*", default=[], metavar="NAME=PATH",
                   help="one or more named reference .npz files")
    p.add_argument("--targets-root", default=str(FORK / "targets"),
                   help="where targets/ff_80mer_<shape>_303K/ live")
    p.add_argument("--shapes", default="",
                   help="comma-separated shapes to pull out of --targets-root")
    p.add_argument("--with-droplet", action="store_true",
                   help="also compare against the carved-droplet target every existing "
                        "training used. NOT protocol-equivalent; see the docstring.")
    p.add_argument("--threshold", type=float, default=1.0,
                   help="D below this means the two curves are the same target to the "
                        "loss. Default 1.0, which is the loss's own tolerance scale.")
    p.add_argument("--json", default=None)
    cli = p.parse_args()

    curves, family = {}, {}
    for item in cli.npz:
        name, _, path = item.partition("=")
        curves[name] = load(path)
        family[name] = "september_shape"
    root = Path(cli.targets_root)
    for shape in [s.strip() for s in cli.shapes.split(",") if s.strip()]:
        path = root / f"ff_80mer_{shape}_303K" / "reference" / "pmf_m21E_r.npz"
        if not path.exists():
            print(f"  {shape}: {path} does not exist yet, skipped")
            continue
        curves[shape] = load(path)
        family[shape] = "september_shape"
    if cli.with_droplet:
        path = root / "ff_80mer_303K" / "reference" / "pmf_m21E_r.npz"
        if path.exists():
            curves["carved_droplet"] = load(path)
            family["carved_droplet"] = "carved_droplet"
    if len(curves) < 2:
        raise SystemExit(f"need at least two curves and got {len(curves)}: {sorted(curves)}")

    print("=== the curves ===")
    # ⚑ "fit points", not "windows". These .npz files hold the curve on its FIT GRID, and a
    # fit grid is one window in from each end of the window grid. Calling the column
    # "windows" made the sphere read 28 where it has 30 windows.
    print(f"{'name':<18s} {'fit pts':>8s} {'fit range (nm)':>17s} {'depth (kJ/mol)':>15s} "
          f"{'at r (nm)':>10s}")
    for name, c in curves.items():
        print(f"{name:<18s} {c['r'].size:8d} "
              f"{c['r'].min():7.2f} to {c['r'].max():5.2f} {c['depth']:15.3f} "
              f"{c['position']:10.3f}")
    print()
    for key in sorted(set(family.values())):
        print(f"  protocol '{key}': {PROTOCOLS[key]}")
    print()

    print("=== pairwise difference, in units of the loss's own tolerance ===")
    print("  D = root mean square of (w_A - w_B) / pooled tolerance, over the shared fit grid.")
    print(f"  D below {cli.threshold:.1f} means the two are the SAME target as far as the loss")
    print("  can tell. D is a difference in HEIGHT; it does not say the two curves pull the")
    print("  parameters in different directions. Run checks/check_two_profile_identifiability.py")
    print("  for that.")
    print()
    print(f"{'pair':<34s} {'pts':>4s} {'shared (nm)':>14s} {'D':>7s} {'max|d|/tol':>11s} "
          f"{'rms (kJ/mol)':>13s} {'verdict':>14s}")
    results, comparable, not_comparable = {}, [], []
    for a, b in itertools.combinations(curves, 2):
        r = compare(curves[a], curves[b])
        if r is None:
            print(f"{a + ' vs ' + b:<34s}   the two fit grids do not overlap at all")
            continue
        same_protocol = family[a] == family[b]
        r["protocol_equivalent"] = same_protocol
        verdict = "SAME target" if r["rms_scaled"] < cli.threshold else "different"
        if not same_protocol:
            verdict += " *"
        results[f"{a} vs {b}"] = r
        (comparable if same_protocol else not_comparable).append((a, b, r))
        print(f"{a + ' vs ' + b:<34s} {r['n_shared_points']:4d} "
              f"{r['shared_range_nm'][0]:6.2f} to {r['shared_range_nm'][1]:4.2f} "
              f"{r['rms_scaled']:7.2f} {r['max_scaled']:11.2f} {r['rms_kJ_per_mol']:13.3f} "
              f"{verdict:>14s}")
    if not_comparable:
        print()
        print("  * NOT PROTOCOL-EQUIVALENT. Those pairs differ in the backbone restraint, the")
        print("    window length and the discarded fraction as well as in shape, so their D")
        print("    cannot be attributed to shape. Quote that sentence with the number.")

    print()
    print("=== what this says about the campaign ===")
    if comparable:
        worst = min(r["rms_scaled"] for _, _, r in comparable)
        best = max(r["rms_scaled"] for _, _, r in comparable)
        n_same = sum(1 for _, _, r in comparable if r["rms_scaled"] < cli.threshold)
        print(f"  {len(comparable)} protocol-equivalent shape pairs, D from {worst:.2f} to {best:.2f}.")
        if n_same == len(comparable):
            print("  EVERY pair is below threshold. The shapes produce one curve measured four")
            print("  times, so four separate trainings would be four replicates of one training")
            print("  and the combined one would stack four copies of the same residual. That is")
            print("  a real, reportable negative result: at 80 molecules, architecture does not")
            print("  move this free-energy curve. Say so and stop.")
        elif n_same:
            print(f"  {n_same} of {len(comparable)} pairs are below threshold. The shapes that")
            print("  cannot be told apart should be collapsed to one arm before any training.")
        else:
            print("  NO pair is below threshold, so the four shapes are four different targets.")
            print("  Separate trainings are justified. Whether COMBINING them is justified is a")
            print("  different question, and check_two_profile_identifiability.py answers it.")
    else:
        print("  no protocol-equivalent pair was available.")

    if cli.json:
        Path(cli.json).write_text(json.dumps(
            {"threshold": cli.threshold,
             "curves": {k: {"depth_kJ_per_mol": v["depth"], "position_nm": v["position"],
                            "n_fit_points": int(v["r"].size), "family": family[k]}
                        for k, v in curves.items()},
             "pairs": results}, indent=2) + "\n")
        print(f"\nWrote {cli.json}")


if __name__ == "__main__":
    main()
