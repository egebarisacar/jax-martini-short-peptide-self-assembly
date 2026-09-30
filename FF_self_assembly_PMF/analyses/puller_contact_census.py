#!/usr/bin/env python3
"""What the detaching monomer is actually touching, in any shape's window.

Written 2026-09-11 when the user asked, of the torus arm: does the monomer touch the
79-mer's inner face, as it does in the vesicle and the two discs? The honest way to
answer is to measure the same thing in every shape rather than argue from geometry,
so this script is shape-agnostic. It reports, for one window frame:

  * the PLAIN centre-to-centre distance, which is what `dim = Y Y Y` restrains;
  * the nearest 79-mer bead to any puller bead -- the number that decides "touching";
  * contact counts at 0.47 nm (the Martini bead contact distance) and wider;
  * the nearest water bead, and how many waters solvate the puller.

⚑ It deliberately does NOT try to classify "inner face" in a shape-specific way. A
restrained aggregate's inner surface is well defined only once you commit to a
geometry, and committing to the wrong one is exactly how the torus windows went wrong
twice. The nearest-bead and contact numbers need no such commitment.

Reads .gro, never .tpr: this GROMACS build writes a tpx MDAnalysis cannot parse.
"""
import argparse
import pathlib

import numpy as np

N_PULL_BEADS = 8
CONTACT_NM = 0.47


def read_gro(path):
    lines = pathlib.Path(path).read_text().splitlines()
    n = int(lines[1])
    names, xyz = [], np.empty((n, 3))
    for i in range(n):
        L = lines[2 + i]
        names.append(L[10:15].strip())
        xyz[i] = (float(L[20:28]), float(L[28:36]), float(L[36:44]))
    return np.array(names), xyz, np.array([float(v) for v in lines[2 + n].split()[:3]])


def unwrap_to(ref, xyz, box):
    return ref + (xyz - ref) - box * np.round((xyz - ref) / box)


def census(path, n_mol=80):
    names, xyz, box = read_gro(path)
    n_pep = n_mol * 8
    pull, agg = xyz[:N_PULL_BEADS], xyz[N_PULL_BEADS:n_pep]
    water = xyz[n_pep:][np.isin(names[n_pep:], ("W", "WF", "WP"))]

    agg_u = unwrap_to(agg[0], agg, box)
    agg_u = unwrap_to(agg_u.mean(axis=0), agg_u, box)
    centre = agg_u.mean(axis=0)
    pull_u = unwrap_to(centre, pull, box)
    water_u = unwrap_to(centre, water, box)

    d_agg = np.linalg.norm(agg_u[None, :, :] - pull_u[:, None, :], axis=2)
    d_wat = np.linalg.norm(water_u[None, :, :] - pull_u[:, None, :], axis=2)
    plain = float(np.linalg.norm(pull_u.mean(axis=0) - centre))

    # INTERNAL water, defined without committing to a shape: a water bead that sits
    # closer to the aggregate's centre than the aggregate's own innermost bead does.
    # That is the vesicle's lumen, the two discs' channel and the torus's hole alike,
    # and it needs no lumen radius, slab normal or symmetry axis to be chosen.
    r_agg = np.linalg.norm(agg_u - centre, axis=1)
    r_wat = np.linalg.norm(water_u - centre, axis=1)
    inner = water_u[r_wat < r_agg.min()]
    if len(inner):
        d_in = np.linalg.norm(inner[None, :, :] - pull_u[:, None, :], axis=2)
        near_in, n_in = float(d_in.min()), int((d_in.min(axis=0) <= 0.80).sum())
    else:
        near_in, n_in = float("inf"), 0

    return dict(
        plain=plain,
        nearest_agg=float(d_agg.min()),
        n_contact=int((d_agg <= CONTACT_NM).sum()),
        n_060=int((d_agg <= 0.60).sum()),
        n_080=int((d_agg <= 0.80).sum()),
        n_mol_contact=int(len({j // 8 for j in np.where(d_agg.min(axis=0) <= CONTACT_NM)[0]})),
        nearest_wat=float(d_wat.min()),
        n_wat_080=int((d_wat.min(axis=0) <= 0.80).sum()),
        n_internal=len(inner),
        nearest_internal=near_in,
        n_internal_080=n_in,
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("frames", nargs="+", type=pathlib.Path)
    ap.add_argument("--label", default="")
    ap.add_argument("--n-mol", type=int, default=80)
    ap.add_argument("--header", action="store_true")
    args = ap.parse_args()

    if args.header:
        print(f"{'window':<26} {'frame':<10} {'|r| c-c':>8} {'nearest':>8} "
              f"{'contacts':>9} {'molec':>6} {'nearW':>7} {'nIN':>5} {'->IN':>7} {'IN<0.8':>7}")
        print("-" * 104)

    for f in args.frames:
        c = census(f, args.n_mol)
        touching = "TOUCHING" if c["n_contact"] else "no contact"
        ni = "  inf" if c["nearest_internal"] == float("inf") else f"{c['nearest_internal']:7.3f}"
        print(f"{args.label:<26} {f.stem:<12} {c['plain']:8.3f} {c['nearest_agg']:8.3f} "
              f"{c['n_contact']:9d} {c['n_mol_contact']:6d} {c['nearest_wat']:7.3f} "
              f"{c['n_internal']:5d} {ni} {c['n_internal_080']:7d}   {touching}")


if __name__ == "__main__":
    main()
