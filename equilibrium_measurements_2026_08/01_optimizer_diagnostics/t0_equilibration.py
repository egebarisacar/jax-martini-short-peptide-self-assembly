#!/usr/bin/env python3
"""
t0_equilibration.py -- do the optimiser's reference trajectories reach equilibrium?

This is the diagnostic for the actual objection. DiffTRe estimates

    <O>_theta = Integral O(x) pi_theta(x) dx

by reweighting frames drawn from a reference ensemble. That is only an estimate of
anything if the reference frames ARE a sample from pi_theta -- the Boltzmann
distribution of the force field at those parameters. If the resampling run is
stopped before it gets there, the frames are a sample of "wherever the trajectory
happened to be when the clock ran out", and every top-down target computed from
them inherits that, no matter how good the estimator downstream is.

The test needs no new simulation and no assumption. Each retained reference
trajectory was produced at FIXED parameters, so within one trajectory the
equilibrium distribution is not moving. An observable sampled from an equilibrium
distribution fluctuates about a constant mean. One that is still relaxing drifts.
So for every reference trajectory and every observable we compare:

    * the mean over the first half vs the mean over the second half,
      expressed in standard errors of the difference  (the "drift z-score"), and
    * the drift across the trajectory as a fraction of the frame-to-frame spread.

A trajectory in equilibrium gives |z| of order 1. A trajectory still condensing
gives a large negative z on SASA.

Reads frames that already exist. Nothing is simulated here.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as onp

FORK = Path("/ds/students/go34rit_ege_baris_acar/Thesis/jax-martini/FF_self_assembly_AP_TFI")
sys.path.insert(0, str(FORK))

import opt_wet_m3 as O  # noqa: E402
from observables import shape as shape_observable  # noqa: E402


def build_args() -> dict:
    return {
        "peptide_selection": "name BB or name SC1 or name SC2 or name SC3",
        "aromatic_selection": "name SC1 or name SC2 or name SC3",
        "backbone_selection": "name BB",
        "water_selection": "name W or name SW or name TW or type W or type SW or type TW",
        "ap_ndx_command": "a BB SC1 SC2 SC3",
        "pair_scope": "intermolecular",
        "lj_cutoff_nm": 1.1,
    }


def drift_stats(y: onp.ndarray) -> dict:
    """Split-half test plus a linear trend, both on the same series."""
    n = len(y)
    h = n // 2
    a, b = y[:h], y[-h:]
    # Standard error of the difference of two means. Frames inside one reference
    # trajectory are correlated, so this UNDERSTATES the error and the test is
    # therefore conservative in the direction of calling things equilibrated.
    se = onp.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b))
    z = float((b.mean() - a.mean()) / se) if se > 0 else 0.0
    t = onp.arange(n, dtype=float)
    slope = float(onp.polyfit(t, y, 1)[0])
    return {
        "n_frames": int(n),
        "mean": float(y.mean()), "sd": float(y.std(ddof=1)),
        "first_half_mean": float(a.mean()), "second_half_mean": float(b.mean()),
        "drift_z": z,
        "slope_per_frame": slope,
        "total_drift": float(slope * (n - 1)),
        "drift_over_sd": float(slope * (n - 1) / y.std(ddof=1)) if y.std(ddof=1) > 0 else 0.0,
        "equilibrated": bool(abs(z) < 2.0),
    }


def analyse(ref_dir: Path, gromacs: str, iteration: int) -> dict | None:
    args = build_args()
    peptide_itp = ref_dir / "FF_cg.itp"
    traj = ref_dir / "md.trr"
    if not traj.exists():
        traj = ref_dir / "md.xtc"
    topol = ref_dir / "eq.gro"
    if not (traj.exists() and topol.exists() and peptide_itp.exists()):
        print(f"[eq] {ref_dir.name}: incomplete, skipping", flush=True)
        return None

    positions, box_dimensions, _, atom_type_indices, selection_info = \
        O.load_selected_reference_data(topol, traj, args, peptide_itp)
    _, sasa = O.compute_sasa_timeseries(gromacs, topol, traj, args["ap_ndx_command"])
    sasa = onp.asarray(sasa, dtype=onp.float64)

    pep = positions[:, selection_info["peptide_indices"], :]
    shape = shape_observable.compute_shape_series(onp.asarray(pep))

    n = min(len(sasa), *(len(v) for v in shape.values()))
    series = {"SASA": sasa[-n:]}
    for k, v in shape.items():
        series[k] = onp.asarray(v, dtype=onp.float64)[-n:]

    out = {"ref_dir": str(ref_dir), "iteration": iteration,
           "observables": {k: drift_stats(v) for k, v in series.items()},
           "sasa_series": [float(x) for x in series["SASA"]]}
    s = out["observables"]["SASA"]
    print(f"[eq] iter{iteration}: SASA {s['first_half_mean']:.1f} -> "
          f"{s['second_half_mean']:.1f} nm^2, drift z = {s['drift_z']:+.1f}, "
          f"{'EQUILIBRATED' if s['equilibrated'] else 'STILL DRIFTING'}", flush=True)
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run-dir", default="/ds/students/go34rit_ege_baris_acar/Thesis/"
                                        "jax-martini/output/phase8-ff50-prescreen-3Msteps-100iter")
    p.add_argument("--gromacs", default="/home/go34rit/programs/gromacs-2025.3/bin/gmx_mpi")
    p.add_argument("--limit", type=int, default=0, help="0 = all retained iterations")
    p.add_argument("--out", default="t0_equilibration.json")
    a = p.parse_args()

    ref_root = Path(a.run_dir) / "ref_traj"
    dirs = sorted(ref_root.glob("iter*"),
                  key=lambda d: int(d.name.replace("iter", "")))
    if a.limit:
        dirs = dirs[:a.limit]

    results = []
    for d in dirs:
        # Layout is ref_traj/iterN/<system>/<temperature>/ ; descend to the
        # deepest directory that actually holds the trajectory.
        cand = [c for c in d.rglob("eq.gro")]
        if not cand:
            print(f"[eq] {d.name}: no eq.gro anywhere below, skipping", flush=True)
            continue
        r = analyse(cand[0].parent, a.gromacs, int(d.name.replace("iter", "")))
        if r:
            results.append(r)

    n_drift = sum(1 for r in results
                  if not r["observables"]["SASA"]["equilibrated"])
    summary = {
        "n_reference_trajectories": len(results),
        "n_still_drifting_in_SASA": n_drift,
        "fraction_still_drifting": (n_drift / len(results)) if results else None,
        "median_abs_drift_z_SASA": (float(onp.median(
            [abs(r["observables"]["SASA"]["drift_z"]) for r in results]))
            if results else float("nan")),
        "criterion": "|split-half z| < 2 counts as equilibrated; frames are correlated "
                     "so the standard error is understated and the test is conservative",
    }
    Path(a.out).write_text(json.dumps({"summary": summary, "per_iteration": results},
                                      indent=2) + "\n")
    print(f"\n[eq] {n_drift}/{len(results)} reference trajectories are still drifting "
          f"in SASA (median |z| = {summary['median_abs_drift_z_SASA']:.1f})")
    print(f"[eq] wrote {a.out}")


if __name__ == "__main__":
    main()
