#!/usr/bin/env python3
"""phase5c_correlation_check.py -- Phase 5c check 4 (plan_FF_PMF.md Phase 5c):
per-window statistical inefficiency, independent-sample count, and the
run-length / correlation-time ratio, using the same method (pymbar's
subsample_correlated_data) as PMF_prework/binding_free_energy/two_molecule_atomistic_protocol/mbar_pmf.py,
for direct comparability with the plan's cited Task-R numbers.

Caveat printed in the report: this fork's own pull output stride (sample_every,
20 ps by default) is comparable to Task R's separately-measured ~14-16 ps
correlation time, so a g computed at THIS stride measures whether the frames
actually fed to the estimator are independent (the operationally relevant
question), not a finely-resolved continuum correlation time. Read-only.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from pymbar.timeseries import statistical_inefficiency, subsample_correlated_data


def read_pullx(path: Path):
    t, x = [], []
    for line in path.read_text().splitlines():
        if line.startswith(("#", "@")):
            continue
        parts = line.split()
        if len(parts) >= 2:
            t.append(float(parts[0]))
            x.append(float(parts[1]))
    return np.array(t), np.array(x)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ref-traj-dir", required=True)
    p.add_argument("--deffnm", default="md")
    p.add_argument("--out", required=True)
    a = p.parse_args()

    root = Path(a.ref_traj_dir)
    window_dirs = sorted(d for d in root.iterdir() if d.is_dir() and d.name.startswith("w"))
    results = []
    for wd in window_dirs:
        pullx = wd / f"{a.deffnm}_pullx.xvg"
        if not pullx.exists():
            continue
        t, r = read_pullx(pullx)
        dt = float(np.median(np.diff(t)))
        n_raw = r.size
        g = float(statistical_inefficiency(r, r))
        g = max(g, 1.0)
        idx = subsample_correlated_data(r, g=g)
        n_indep = len(idx)
        tau_ps = g * dt
        run_length_ps = t[-1] - t[0]
        ratio = run_length_ps / tau_ps
        results.append({
            "window": wd.name,
            "n_raw_frames": n_raw,
            "stride_ps": dt,
            "run_length_ps": run_length_ps,
            "statistical_inefficiency_g": g,
            "tau_decorr_ps": tau_ps,
            "n_independent_samples": n_indep,
            "run_length_over_tau": ratio,
        })
        print(f"{wd.name:8s} g={g:6.2f}  tau_decorr={tau_ps:7.2f} ps  "
              f"n_indep={n_indep:4d}/{n_raw}  run_length/tau={ratio:8.1f}")

    g_vals = [r["statistical_inefficiency_g"] for r in results]
    ratios = [r["run_length_over_tau"] for r in results]
    summary = {
        "n_windows": len(results),
        "mean_g": float(np.mean(g_vals)),
        "median_g": float(np.median(g_vals)),
        "min_ratio": float(np.min(ratios)),
        "mean_ratio": float(np.mean(ratios)),
        "note": ("g measured at this fork's own pull-output stride (dt shown per window); "
                 "compare to Task R's finer-grained tau_decorr ~= 14-16 ps (plan SS6.2), "
                 "not re-derived here at finer resolution."),
        "windows": results,
    }
    Path(a.out).write_text(json.dumps(summary, indent=2) + "\n")
    print(f"\n[corr] mean g = {summary['mean_g']:.2f}, median g = {summary['median_g']:.2f}")
    print(f"[corr] min(run_length/tau) = {summary['min_ratio']:.1f}, "
          f"mean = {summary['mean_ratio']:.1f}")
    print(f"[corr] wrote {a.out}")


if __name__ == "__main__":
    main()
