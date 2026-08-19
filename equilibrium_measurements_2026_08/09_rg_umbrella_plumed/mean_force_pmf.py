#!/usr/bin/env python3
"""
mean_force_pmf.py -- free energy along a biased CV by integrating the mean force.

Why not WHAM or MBAR
--------------------
Those need adjacent windows to overlap. Here they cannot. The free-energy
gradient along an assembly coordinate is steep, so a soft restraint does not
hold the system at its target at all, while a restraint stiff enough to hold it
produces windows far narrower than the spacing between them. Measured on the
coordination run: window standard deviation 24 against a window spacing of 350.
No overlap, so no histogram-reweighting estimator applies.

What does apply is the mean force. In a window restrained at x0 with stiffness
k, the average restraint force balances the free-energy gradient at the sampled
position:

    dF/dx |_<x>  =  k * (x0 - <x>)

That is exact at equilibrium inside the window and needs no overlap whatsoever.
Collecting (<x>, dF/dx) from every window gives the gradient on a scattered grid,
and integrating it gives F(x) up to a constant. This is umbrella integration in
its simplest form.

The uncertainty on each mean force comes from a block average over the window's
own time series, so a window that has not settled shows up as a large error bar
rather than as a confident wrong number.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

KB = 0.008314462618


def block_error(x, n_blocks=5):
    """Standard error of the mean from block averages, which respects the
    correlation between consecutive frames far better than n**-0.5 does."""
    n = len(x) // n_blocks
    if n < 2:
        return float(np.std(x, ddof=1) / np.sqrt(max(len(x), 1)))
    means = np.array([x[i * n:(i + 1) * n].mean() for i in range(n_blocks)])
    return float(np.std(means, ddof=1) / np.sqrt(n_blocks))


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--windows", required=True, help="directory holding w*/COLVAR")
    p.add_argument("--kappa", type=float, required=True, help="kJ/mol per CV unit^2")
    p.add_argument("--temp", type=float, default=303.0)
    p.add_argument("--discard-frac", type=float, default=0.5,
                   help="fraction of each window's series treated as equilibration")
    p.add_argument("--label", required=True)
    p.add_argument("--cv-name", default="collective variable")
    p.add_argument("--out", required=True)
    a = p.parse_args()

    kT = KB * a.temp
    rows = []
    for f in sorted(Path(a.windows).glob("w*/COLVAR")):
        target = float(f.parent.name[1:].replace("p", "."))
        data = [l.split() for l in f.read_text().splitlines() if not l.startswith("#")]
        if len(data) < 10:
            print(f"[mf] {f.parent.name}: {len(data)} frames, skipping"); continue
        x = np.array([float(r[1]) for r in data])
        x = x[int(len(x) * a.discard_frac):]
        mean = float(x.mean())
        force = a.kappa * (target - mean)          # dF/dx at <x>
        err = a.kappa * block_error(x)
        rows.append({"window": f.parent.name, "target": target,
                     "mean_cv": mean, "sd_cv": float(x.std(ddof=1)),
                     "n_frames": len(x),
                     "dF_dx": force, "dF_dx_err": err})
        print(f"[mf] {f.parent.name}: <x> = {mean:9.1f} (target {target:8.1f}), "
              f"dF/dx = {force:+8.3f} +/- {err:.3f}", flush=True)

    if len(rows) < 3:
        raise SystemExit("need at least three usable windows")

    rows.sort(key=lambda r: r["mean_cv"])
    x = np.array([r["mean_cv"] for r in rows])
    g = np.array([r["dF_dx"] for r in rows])
    ge = np.array([r["dF_dx_err"] for r in rows])

    # Trapezoidal integration of the gradient, with the error propagated as
    # independent per-segment contributions.
    F = np.concatenate([[0.0], np.cumsum(0.5 * (g[1:] + g[:-1]) * np.diff(x))])
    seg_err = 0.5 * np.sqrt(ge[1:] ** 2 + ge[:-1] ** 2) * np.abs(np.diff(x))
    Ferr = np.concatenate([[0.0], np.sqrt(np.cumsum(seg_err ** 2))])
    F -= F.min(); ref = int(np.argmin(F))

    out = {
        "label": a.label, "cv_name": a.cv_name,
        "temperature_K": a.temp, "kT_kJ_per_mol": kT,
        "kappa": a.kappa, "method": "mean-force (umbrella) integration",
        "why_not_mbar": ("window sd is far smaller than the window spacing, so adjacent "
                         "windows do not overlap and histogram reweighting does not apply"),
        "n_windows": len(rows),
        "median_window_sd": float(np.median([r["sd_cv"] for r in rows])),
        "window_spacing": float(np.median(np.diff(sorted(r["target"] for r in rows)))),
        "cv": [float(v) for v in x],
        "F_kJ_per_mol": [float(v) for v in F],
        "F_err_kJ_per_mol": [float(v) for v in Ferr],
        "minimum_at_cv": float(x[ref]),
        "total_dF_kJ_per_mol": float(F[-1] - F[0]),
        "total_dF_err_kJ_per_mol": float(Ferr[-1]),
        "total_dF_kT": float((F[-1] - F[0]) / kT),
        "windows": rows,
    }
    Path(a.out).write_text(json.dumps(out, indent=2) + "\n")
    print(f"\n[mf] {a.label}: dF across the sampled range = "
          f"{out['total_dF_kJ_per_mol']:.1f} +/- {out['total_dF_err_kJ_per_mol']:.1f} kJ/mol "
          f"({out['total_dF_kT']:.1f} kT); minimum at {out['minimum_at_cv']:.0f}")
    print(f"[mf] window sd {out['median_window_sd']:.0f} vs spacing "
          f"{out['window_spacing']:.0f} -- overlap {'OK' if out['median_window_sd'] > 0.4 * out['window_spacing'] else 'ABSENT, mean-force integration required'}")
    print(f"[mf] wrote {a.out}")


if __name__ == "__main__":
    main()
