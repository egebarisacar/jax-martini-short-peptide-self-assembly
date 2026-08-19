#!/usr/bin/env python3
"""The dimer PMF turns out to constrain ~ONE combination of the four epsilon
groups (see preflight_identifiability.py).  Question: does the intermolecular
CONTACT COMPOSITION -- measured on the very same frames, at zero extra
simulation cost -- constrain a DIFFERENT combination?

Contact definition follows the campaign (RESULTS.md Task D-matched): any
intermolecular bead pair within 0.65 nm, classified SC-SC / SC-BB / BB-BB.
The observable is f(SC-BB) = n_SCBB / n_total, which the campaign measured as
0.193 (Martini 2.1-E) vs 0.146 (Martini 3) at matched aggregate architecture.
"""
import json, sys
from pathlib import Path
import numpy as np
import MDAnalysis as mda
from MDAnalysis.lib.distances import capped_distance
sys.path.insert(0, ".")
from preflight_pmf_sensitivity import (WEEK, DISCARD_FRAMES, GROUPS, KT,
                                       load_all_windows, weights_for)

CUT_ANG = 6.5      # 0.65 nm
CACHE = Path("preflight_contacts.npz")
BOUND_MAX = 0.90   # only windows whose centre is inside the bound region


def build():
    wroot = WEEK / "windows_martini3/windows"
    names, centres, N = [], [], []
    for wdir in sorted(p for p in wroot.glob("w*p*") if p.is_dir()):
        c = float(wdir.name[1:].replace("p", "."))
        gro, xtc = wdir / "umb.gro", wdir / "umb.xtc"
        if not (gro.exists() and xtc.exists()):
            continue
        u = mda.Universe(str(gro), str(xtc))
        pep = u.select_atoms("name BB or name SC1 or name SC2 or name SC3").indices
        A, B = pep[:8], pep[8:]
        isbb = np.array([True, False, False, False] * 2)
        rows = []
        for ts in u.trajectory:
            box = ts.dimensions.astype(float)
            P = u.atoms.positions.astype(float)
            pr, _ = capped_distance(P[A], P[B], max_cutoff=CUT_ANG, box=box,
                                    return_distances=True)
            if len(pr) == 0:
                rows.append([0, 0, 0]); continue
            ia, ib = isbb[pr[:, 0]], isbb[pr[:, 1]]
            rows.append([int(np.sum(~ia & ~ib)),                 # SC-SC
                         int(np.sum(ia ^ ib)),                   # SC-BB
                         int(np.sum(ia & ib))])                  # BB-BB
        names.append(wdir.name); centres.append(c); N.append(np.asarray(rows))
        print(f"  {wdir.name}: {len(rows)} frames", flush=True)
    N = np.stack(N)
    np.savez_compressed(CACHE, names=np.array(names), centres=np.array(centres), N=N)
    return names, np.array(centres), N


if CACHE.exists():
    z = np.load(CACHE, allow_pickle=True)
    names, centres, N = list(z["names"]), z["centres"], z["N"]
else:
    names, centres, N = build()

_, R, E, cen2 = load_all_windows()
R = R[:, DISCARD_FRAMES:]; E = E[:, DISCARD_FRAMES:, :]; N = N[:, DISCARD_FRAMES:, :]
bound = centres <= BOUND_MAX
print(f"\nusing {bound.sum()} bound windows (centre <= {BOUND_MAX} nm), "
      f"{N.shape[1]} frames each")

def f_scbb(dlog):
    """Reweighted intermolecular SC-BB contact fraction, pooled over bound windows,
    weighted by how many contacts each frame has (so empty frames drop out)."""
    num = den = 0.0
    for k in np.where(bound)[0]:
        w = weights_for(dlog, E[k])
        tot = N[k].sum(axis=1).astype(float)
        num += float(w @ N[k][:, 1])
        den += float(w @ tot)
    return num / den

base = f_scbb(np.zeros(4))
print(f"\nstock Martini 3, reweighted f(SC-BB) in the bound windows: {base:.4f}")
print(f"  campaign reference (restrained 80-mer): Martini 3 0.1461  vs  2.1-E 0.1926")

h = 0.02
Jc = np.empty(4)
for g in range(4):
    d = np.zeros(4); d[g] = h
    dm = np.zeros(4); dm[g] = -h
    Jc[g] = (f_scbb(d) - f_scbb(dm)) / (2 * h)

print("\n=== sensitivity of f(SC-BB) to each group  (per unit log-scale) ===")
for g, name in enumerate(GROUPS):
    print(f"  {name:<20s} {Jc[g]:+9.4f}   "
          f"(a +10% step changes f by {Jc[g]*0.0953:+.4f})")

# combine with the PMF sensitivity and re-do the conditioning
ident = json.load(open("preflight_identifiability.json"))
Jp = np.array(ident["J"]); s_r = np.array(ident["s_r"])
Jp_n = Jp / s_r[:, None]
tol_f = 0.005                        # tolerance on the contact fraction
Jc_n = (Jc / tol_f)[None, :]

for label, M in (("PMF only", Jp_n), ("PMF + contact fraction", np.vstack([Jp_n, Jc_n]))):
    S = np.linalg.svd(M, compute_uv=False)
    print(f"\n  {label}:  singular values "
          + "  ".join(f"{s:8.2f}" for s in S)
          + f"   | condition number {S[0]/S[-1]:8.1f}")

Sp = np.linalg.svd(Jp_n, compute_uv=False)
Sc = np.linalg.svd(np.vstack([Jp_n, Jc_n]), compute_uv=False)
print(f"\n  smallest singular value: {Sp[-1]:.2f}  ->  {Sc[-1]:.2f}   "
      f"({Sc[-1]/Sp[-1]:.1f}x better)")
print(f"  2nd smallest           : {Sp[-2]:.2f}  ->  {Sc[-2]:.2f}   "
      f"({Sc[-2]/Sp[-2]:.1f}x better)")

json.dump(dict(f_base=base, J_contacts=Jc.tolist(),
               S_pmf=Sp.tolist(), S_both=Sc.tolist()),
          open("preflight_contacts.json", "w"), indent=2)
print("\nwrote preflight_contacts.json")
