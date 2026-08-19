#!/usr/bin/env python3
"""(a) How many parameters does a dimer PMF actually support?  -> SVD of the
       sensitivity matrix dw(r_m)/dlog s_g, scaled by the fitting tolerance.
   (b) Does the Martini 2.1-E vs 2.1-C difference add anything to the tolerance?"""
import json, sys
import numpy as np
sys.path.insert(0, ".")
from preflight_pmf_sensitivity import (load_all_windows, profile_for, GROUPS,
                                       DISCARD_FRAMES, WEEK)

FIT_LO, FIT_HI, DR = 0.45, 1.45, 0.05
grid_fit = np.round(np.arange(FIT_LO, FIT_HI + 1e-9, DR), 4)

# ---------------------------------------------------------------- (b) tolerance
E = np.load(WEEK / "pmf_results/pmf_m21E.npz")
C = np.load(WEEK / "pmf_results/pmf_m21C.npz")
wE = np.interp(grid_fit, E["r"], E["w_jac"]); sE = np.interp(grid_fit, E["r"], E["err"])
wC = np.interp(grid_fit, C["r"], C["w_jac"]); sC = np.interp(grid_fit, C["r"], C["err"])
dEC = np.abs(wE - wC)
print("=== (b) what actually sets the per-point tolerance s(r) ===")
print(f"{'r (nm)':>7} {'w_2.1E':>8} {'w_2.1C':>8} {'|E-C|':>7} {'boot err':>9} {'floor':>6} "
      f"{'-> s(r)':>8} {'which wins':>12}")
for i, r in enumerate(grid_fit):
    cand = {"|E-C|": dEC[i], "bootstrap": sE[i], "1 kJ floor": 1.0}
    who = max(cand, key=cand.get)
    print(f"{r:7.2f} {wE[i]:8.2f} {wC[i]:8.2f} {dEC[i]:7.2f} {sE[i]:9.2f} {1.0:6.1f} "
          f"{max(cand.values()):8.2f} {who:>12}")
print(f"\n  |E-C|  : mean {dEC.mean():.2f}  max {dEC.max():.2f} kJ/mol")
print(f"  boot   : mean {sE.mean():.2f}  max {sE.max():.2f} kJ/mol")
n_ec = sum(1 for i in range(len(grid_fit)) if dEC[i] > max(sE[i], 1.0))
print(f"  points where |E-C| is the binding constraint: {n_ec} / {len(grid_fit)}")

# ------------------------------------------------------- (a) identifiability
names, R, Ee, centres = load_all_windows()
R = R[:, DISCARD_FRAMES:]; Ee = Ee[:, DISCARD_FRAMES:, :]
gridf = np.round(np.arange(0.35, 2.1501, 0.025), 4)
sel = np.array([int(np.argmin(np.abs(gridf - r))) for r in grid_fit])

def w_of(dlog):
    w, *_ = profile_for(dlog, R, Ee, centres, gridf)
    return w[sel]

h = 0.02   # 2 % in log-scale, well inside the safe reweighting range
J = np.empty((len(grid_fit), 4))
for g in range(4):
    d = np.zeros(4); d[g] = h
    J[:, g] = (w_of(d) - w_of(-d)) / (2 * h)

s_r = np.array([max(dEC[i], sE[i], 1.0) for i in range(len(grid_fit))])
Jn = J / s_r[:, None]                         # residual units, not kJ/mol
U, S, Vt = np.linalg.svd(Jn, full_matrices=False)

print("\n=== (a) how many parameters can a single dimer PMF support? ===")
print("\n  dw(r)/dlog s_g  in kJ/mol per unit log-scale (a +10% step is dlog=0.095):")
print(f"  {'r (nm)':>7} " + " ".join(f"{g[:14]:>16s}" for g in GROUPS))
for i, r in enumerate(grid_fit):
    print(f"  {r:7.2f} " + " ".join(f"{J[i,g]:16.2f}" for g in range(4)))

print("\n  singular values of the tolerance-scaled sensitivity matrix:")
for i, s in enumerate(S):
    print(f"    sigma_{i+1} = {s:8.2f}   (ratio to sigma_1 = {s/S[0]:.3f})")
print(f"    condition number = {S[0]/S[-1]:.1f}")
print("\n  right singular vectors (which combinations of groups the data sees):")
print(f"  {'':>10} " + " ".join(f"{g[:14]:>16s}" for g in GROUPS))
for i in range(4):
    print(f"    mode {i+1}  " + " ".join(f"{Vt[i,g]:16.3f}" for g in range(4)))

corr = np.corrcoef(J.T)
print("\n  correlation between the four sensitivity profiles (1.0 = indistinguishable):")
print(f"  {'':>18} " + " ".join(f"{g[:14]:>16s}" for g in GROUPS))
for i, g in enumerate(GROUPS):
    print(f"  {g:>18s} " + " ".join(f"{corr[i,j]:16.2f}" for j in range(4)))

json.dump(dict(grid=grid_fit.tolist(), J=J.tolist(), s_r=s_r.tolist(),
               singular=S.tolist(), Vt=Vt.tolist(), corr=corr.tolist(),
               wE=wE.tolist(), wC=wC.tolist(), errE=sE.tolist(), dEC=dEC.tolist()),
          open("preflight_identifiability.json", "w"), indent=2)
print("\nwrote preflight_identifiability.json")
