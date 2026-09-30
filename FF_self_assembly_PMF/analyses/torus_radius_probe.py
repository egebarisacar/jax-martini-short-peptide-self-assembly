#!/usr/bin/env python3
"""What a puller pinned to the torus's ring plane would touch, as a function of radius.

Asked on 2026-09-11: would a window at 1.60 or 1.50 nm put the monomer in contact with
the inner face and with the hole water, or does the hole have to be narrowed instead?

Rather than guess, this walks a probe point around the ring at h = 0 -- where a second
pull coordinate would pin the puller -- and measures, at each cylindrical radius, the
real 3-D distance to the nearest 79-mer bead and to the nearest HOLE water bead. Hole
water means a water bead whose own cylindrical radius is inside the measured inner face,
so it is the water threaded through the donut, not bulk.

A real monomer is not a point: its eight beads reach about 0.23 nm from its centre,
measured on this window's own frames (bead radii spanned 1.501-1.958 nm about a centre
at 1.696 nm). So the nearest-bead distance a real puller would report is roughly the
probe distance minus that reach, and the script prints both.
"""
import argparse
import pathlib

import numpy as np

N_PULL_BEADS = 8
CONTACT_NM = 0.47
PULLER_REACH_NM = 0.23      # measured half-extent of the 8-bead molecule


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


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("gro", type=pathlib.Path)
    ap.add_argument("--n-mol", type=int, default=80)
    ap.add_argument("--radii", default="1.20,1.30,1.40,1.50,1.60,1.70,1.80,2.00")
    ap.add_argument("--n-azimuth", type=int, default=72)
    args = ap.parse_args()

    names, xyz, box = read_gro(args.gro)
    n_pep = args.n_mol * 8
    agg = xyz[N_PULL_BEADS:n_pep]
    water = xyz[n_pep:][np.isin(names[n_pep:], ("W", "WF", "WP"))]

    agg_u = unwrap_to(agg[0], agg, box)
    agg_u = unwrap_to(agg_u.mean(axis=0), agg_u, box)
    centre = agg_u.mean(axis=0)
    evals, evecs = np.linalg.eigh(np.cov((agg_u - centre).T))
    axis = evecs[:, 0] / np.linalg.norm(evecs[:, 0])
    e1 = evecs[:, 1] / np.linalg.norm(evecs[:, 1])
    e2 = np.cross(axis, e1)

    water_u = unwrap_to(centre, water, box)
    d_agg = agg_u - centre
    h_agg = d_agg @ axis
    rho_agg = np.linalg.norm(d_agg - np.outer(h_agg, axis), axis=1)
    rho_in, rho_out = rho_agg.min(), rho_agg.max()

    d_w = water_u - centre
    h_w = d_w @ axis
    rho_w = np.linalg.norm(d_w - np.outer(h_w, axis), axis=1)
    hole = water_u[rho_w < rho_in]

    print(f"file            {args.gro}")
    print(f"inner face      {rho_in:.3f} nm      outer face {rho_out:.3f} nm")
    print(f"hole water      {len(hole)} beads with rho < {rho_in:.3f} nm")
    print(f"probe ring      h = 0, {args.n_azimuth} azimuths, puller reach {PULLER_REACH_NM} nm")
    print()
    print(f"{'rho':>6}  {'what is there':<16} {'->79mer':>9} {'->hole W':>9}   "
          f"{'puller-79mer':>12} {'puller-holeW':>12}")
    print("-" * 78)
    for rho in (float(v) for v in args.radii.split(",")):
        th = np.linspace(0, 2 * np.pi, args.n_azimuth, endpoint=False)
        pts = centre + rho * (np.cos(th)[:, None] * e1 + np.sin(th)[:, None] * e2)
        da = np.linalg.norm(agg_u[None, :, :] - pts[:, None, :], axis=2).min(axis=1)
        dh = (np.linalg.norm(hole[None, :, :] - pts[:, None, :], axis=2).min(axis=1)
              if len(hole) else np.full(len(pts), np.inf))
        where = ("hole water" if rho < rho_in else
                 "dough" if rho <= rho_out else "outside")
        pa, ph = da.mean() - PULLER_REACH_NM, dh.mean() - PULLER_REACH_NM
        mark_a = "TOUCH" if pa <= CONTACT_NM else "     "
        mark_h = "TOUCH" if ph <= CONTACT_NM else "     "
        print(f"{rho:6.2f}  {where:<16} {da.mean():9.3f} {dh.mean():9.3f}   "
              f"{pa:9.3f} {mark_a} {ph:8.3f} {mark_h}")
    print()
    print(f"'->79mer' and '->hole W' are point-probe distances averaged over azimuth;")
    print(f"the 'puller-' columns subtract the {PULLER_REACH_NM} nm reach of a real 8-bead molecule.")
    print(f"TOUCH is flagged at the {CONTACT_NM} nm Martini contact distance.")


if __name__ == "__main__":
    main()
