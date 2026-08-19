#!/usr/bin/env python3
"""Reweight the existing Martini 3 dimer windows to SC3/TC3-Q3 -- the only
   *combined S/T* set Sasselli & Coluzza report as tube-forming, and the only
   tube-forming set of theirs that is reachable by epsilon-scaling alone
   (their three best sets, SC4/SC4-Q4 0.58 / SC3/SC3-Q3 0.54 / SC4/SC5-Q4 0.42,
   are all S-only and need sigma 0.340 -> 0.410 on the two ring T beads).
   Expressed as epsilon multipliers (FINDINGS-2026-08-01 Route A), and see what
   happens to the dimer PMF."""
import json, sys
import numpy as np
sys.path.insert(0, ".")
from preflight_pmf_sensitivity import (load_all_windows, profile_for, GROUPS,
                                       DISCARD_FRAMES, FIT_LO, FIT_HI, WEEK, KT)

names, R, E, centres = load_all_windows()
R = R[:, DISCARD_FRAMES:]; E = E[:, DISCARD_FRAMES:, :]
grid = np.round(np.arange(0.35, 2.1501, 0.025), 4)
fit = (grid >= FIT_LO) & (grid <= FIT_HI)

tgt = np.load(WEEK / "pmf_results/pmf_m21E.npz")
target = np.interp(grid, tgt["r"], tgt["w_jac"])
w0, mu0, var0, ne0 = profile_for(np.zeros(4), R, E, centres, grid)

print("mean |E_g| per frame at stock Martini 3 (kJ/mol), averaged over windows:")
for gi, g in enumerate(GROUPS):
    print(f"  {g:<20s} mean {E[:, :, gi].mean():+9.2f}   sd(within-window) "
          f"{E[:, :, gi].std(axis=1).mean():6.2f}")
print()

SETS = {
  "stock Martini 3":                      (1.000, 1.000, 1.000, 1.000),
  "Route A  SC3/TC3-Q3 (tube-forming S/T set)": (1.000, 1.390, 0.900, 0.897),
  "  ... only the arom-backbone x1.39":    (1.000, 1.390, 1.000, 1.000),
  "  ... only backbone-water x0.897":      (1.000, 1.000, 1.000, 0.897),
  "  ... only aromatic-water x0.900":      (1.000, 1.000, 0.900, 1.000),
  "AP-fork optimum (iter 7, 1200-FF)":     (1.060, 1.000, 0.943, 0.942),
}
print(f"{'parameter set':<40s} {'depth':>7s} {'at r':>6s} {'rms vs 2.1-E':>13s} {'min Neff/N':>11s}")
print(f"{'  (Martini 2.1-E target)':<40s} {-target[fit].min():7.2f} "
      f"{grid[fit][np.argmin(target[fit])]:6.3f} {0.0:13.2f} {'-':>11s}")
rows=[]
for label, s in SETS.items():
    dlog = np.log(np.array(s))
    w, mu, var, ne = profile_for(dlog, R, E, centres, grid)
    depth = -w[fit].min(); pos = grid[fit][np.argmin(w[fit])]
    rms = float(np.sqrt(((w[fit]-target[fit])**2).mean()))
    frac = float((ne/R.shape[1]).min())
    rows.append(dict(label=label, scales=s, depth=depth, pos=float(pos), rms=rms, min_neff=frac))
    print(f"{label:<40s} {depth:7.2f} {pos:6.3f} {rms:13.2f} {frac:11.3f}")
json.dump(rows, open("preflight_routeA.json","w"), indent=2)
