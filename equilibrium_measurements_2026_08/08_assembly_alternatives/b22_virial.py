#!/usr/bin/env python3
"""
b22_virial.py -- osmotic second virial coefficient from the dimer PMF.

Why this exists
---------------
The supervisor's task was "free energy profile of FF sphere assembly ... bias the
Rg or SASA". GROMACS cannot bias either: `gmx pull` supports only geometric
coordinates (distance, direction, angle, dihedral) and AWH runs on pull
coordinates, so biasing a radius of gyration or a solvent-accessible surface area
needs PLUMED, which is not installed here. This script is one of the routes to
the same physics that ARE available.

B22 is the exact second-order term in the osmotic pressure expansion,

    Pi / (kT c) = 1 + B22 c + ...

so it is a real thermodynamic measure of net attraction between two molecules --
not a proxy. For an orientation-averaged pair potential of mean force w(r),

    B22 = -2 pi Int_0^inf [ exp(-w(r)/kT) - 1 ] r^2 dr.

Sign convention used here: B22 < 0 means net attraction, B22 > 0 net repulsion.
B22 is reported in nm^3 per molecule and also divided by the hard-sphere value
B2_HS = (2 pi / 3) d^3, which removes the trivial size contribution and leaves a
dimensionless "stickiness".

Limitation, stated because it matters: B22 is a strictly two-body quantity. It
cannot distinguish an ordered tube from an amorphous collapsed cluster, and it
will not by itself predict assembly. It is the cheapest rigorous number on the
path, not the destination.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

KB = 0.008314462618


def b22_from_pmf(r, w, kT, r_core):
    """Integrate the Mayer function. Below the sampled range the pair is treated
    as a hard core (exp(-beta w) = 0), which contributes +2 pi r_core^3 / 3."""
    f = np.exp(-w / kT) - 1.0
    tail = -2.0 * np.pi * np.trapezoid(f * r**2, r)
    core = (2.0 * np.pi / 3.0) * r_core**3
    return core + tail, core, tail


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--mbar-dir", default="../06_atomistic_replication/mbar_results")
    p.add_argument("--ffs", default="m21E,m21C,m3")
    p.add_argument("--temp", type=float, default=300.0)
    p.add_argument("--r-lo", type=float, default=0.48, help="lowest trustworthy bin (nm)")
    p.add_argument("--r-hi", type=float, default=1.52, help="highest trustworthy bin (nm)")
    p.add_argument("--n-boot", type=int, default=200)
    p.add_argument("--seed", type=int, default=20260804)
    p.add_argument("--out", default="b22.json")
    a = p.parse_args()

    kT = KB * a.temp
    rng = np.random.default_rng(a.seed)
    out = {"temperature_K": a.temp, "kT_kJ_per_mol": kT,
           "integration_range_nm": [a.r_lo, a.r_hi],
           "note": ("w(r) below r_lo is treated as a hard core; above r_hi it is zero "
                    "by construction (that is the reference plateau)."),
           "force_fields": {}}

    for ff in a.ffs.split(","):
        z = np.load(Path(a.mbar_dir) / f"mbar_{ff}.npz")
        ok = z["ok"].astype(bool) & (z["r"] >= a.r_lo) & (z["r"] <= a.r_hi)
        r, w, e = z["r"][ok], z["w"][ok], z["err"][ok]
        r_core = float(r[0])

        val, core, tail = b22_from_pmf(r, w, kT, r_core)
        # Propagate the PMF uncertainty by resampling w(r) within its error band.
        boots = [b22_from_pmf(r, w + rng.normal(0, 1, len(w)) * e, kT, r_core)[0]
                 for _ in range(a.n_boot)]
        sd = float(np.std(boots, ddof=1))

        b2_hs = (2.0 * np.pi / 3.0) * r_core**3
        out["force_fields"][ff] = {
            "B22_nm3": float(val), "B22_err_nm3": sd,
            "hard_core_contribution_nm3": float(core),
            "attractive_contribution_nm3": float(tail),
            "B2_hard_sphere_nm3": float(b2_hs),
            "B22_over_B2HS": float(val / b2_hs),
            "B22_over_B2HS_err": float(sd / b2_hs),
            "r_core_nm": r_core,
            "attractive": bool(val < 0.0),
        }
        print(f"[b22] {ff}: B22 = {val:+.3f} +/- {sd:.3f} nm^3   "
              f"(hard core {core:+.3f}, attraction {tail:+.3f})   "
              f"B22/B2_HS = {val / b2_hs:+.3f}   -> "
              f"{'net ATTRACTION' if val < 0 else 'net repulsion'}")

    Path(a.out).write_text(json.dumps(out, indent=2) + "\n")
    print(f"[b22] wrote {a.out}")


if __name__ == "__main__":
    main()
