#!/usr/bin/env python3
"""phase5c_drift_check.py -- Phase 5c check 1 (plan_FF_dimer_PMF.md SS Phase 5c):
within-window drift.

Splits each window's production pullx.xvg into four equal-length blocks,
computes the mean force k(r0 - <r>) in each block, and fits a WEIGHTED linear
trend across the four block means (weights = 1/SE_i^2, SE_i from the
within-block sampling error of the mean, k_umb * std(r_i)/sqrt(n_i)). Reports
the trend z-score (slope / SE_slope) per window; pass requires max|z| < 3.

Read-only: only reads md_pullx.xvg files already on disk, writes a JSON + text
report next to them. Does not touch any protected script.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

K_B = 0.008314462618  # kJ/mol/K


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


def window_centre_from_name(name: str) -> float:
    return float(name.replace("w", "").replace("p", "."))


def weighted_linear_fit(x, y, sigma):
    """Closed-form weighted least squares slope + its standard error."""
    w = 1.0 / sigma**2
    sw = w.sum()
    xbar = (w * x).sum() / sw
    ybar = (w * y).sum() / sw
    sxx = (w * (x - xbar) ** 2).sum()
    sxy = (w * (x - xbar) * (y - ybar)).sum()
    slope = sxy / sxx
    se_slope = np.sqrt(1.0 / sxx)
    return slope, se_slope


def analyse_window(pullx_path: Path, r0: float, k_umb: float, n_blocks: int = 4):
    t, r = read_pullx(pullx_path)
    t_min, t_max = t.min(), t.max()
    edges = np.linspace(t_min, t_max, n_blocks + 1)
    block_f, block_se, block_mid = [], [], []
    for i in range(n_blocks):
        lo, hi = edges[i], edges[i + 1]
        if i == n_blocks - 1:
            mask = (t >= lo) & (t <= hi)
        else:
            mask = (t >= lo) & (t < hi)
        r_block = r[mask]
        n = r_block.size
        mean_r = r_block.mean()
        f_mean = k_umb * (r0 - mean_r)
        se_r = r_block.std(ddof=1) / np.sqrt(n) if n > 1 else np.nan
        se_f = k_umb * se_r
        block_f.append(f_mean)
        block_se.append(se_f)
        block_mid.append(0.5 * (lo + hi))
    block_f = np.array(block_f)
    block_se = np.array(block_se)
    block_mid = np.array(block_mid)
    # Guard against a degenerate zero SE (would blow up the z-score spuriously).
    block_se = np.maximum(block_se, 1e-6)
    slope, se_slope = weighted_linear_fit(block_mid, block_f, block_se)
    z = slope / se_slope
    return {
        "window": pullx_path.parent.name,
        "r0_nm": r0,
        "block_mean_force_kJ_mol_nm": block_f.tolist(),
        "block_se_kJ_mol_nm": block_se.tolist(),
        "block_midpoint_ps": block_mid.tolist(),
        "trend_slope_kJ_mol_nm_per_ps": float(slope),
        "trend_se": float(se_slope),
        "trend_z_score": float(z),
        "endpoint_drift_kJ_mol_nm": float(block_f[-1] - block_f[0]),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ref-traj-dir", required=True,
                    help="e.g. output/<run>/ref_traj/iter0/FFdimer/303K")
    p.add_argument("--deffnm", default="md")
    p.add_argument("--umbrella-k", type=float, default=1000.0)
    p.add_argument("--n-blocks", type=int, default=4)
    p.add_argument("--out", required=True, help="output JSON path")
    a = p.parse_args()

    root = Path(a.ref_traj_dir)
    window_dirs = sorted(d for d in root.iterdir() if d.is_dir() and d.name.startswith("w"))
    results = []
    for wd in window_dirs:
        pullx = wd / f"{a.deffnm}_pullx.xvg"
        if not pullx.exists():
            print(f"[drift] skipping {wd.name}: no {pullx.name}")
            continue
        r0 = window_centre_from_name(wd.name)
        res = analyse_window(pullx, r0, a.umbrella_k, a.n_blocks)
        results.append(res)
        print(f"{wd.name:8s} r0={r0:.2f}  trend_z={res['trend_z_score']:+7.3f}  "
              f"endpoint_drift={res['endpoint_drift_kJ_mol_nm']:+.4f} kJ/mol/nm")

    z_scores = [r["trend_z_score"] for r in results]
    worst = max(results, key=lambda r: abs(r["trend_z_score"]))
    summary = {
        "n_windows": len(results),
        "max_abs_z": float(max(abs(z) for z in z_scores)),
        "worst_window": worst["window"],
        "pass_3sigma": bool(max(abs(z) for z in z_scores) < 3.0),
        "windows": results,
    }
    Path(a.out).write_text(json.dumps(summary, indent=2) + "\n")
    print(f"\n[drift] max|z| = {summary['max_abs_z']:.3f} (window {worst['window']}), "
          f"pass(<3 sigma) = {summary['pass_3sigma']}")
    print(f"[drift] wrote {a.out}")


if __name__ == "__main__":
    main()
