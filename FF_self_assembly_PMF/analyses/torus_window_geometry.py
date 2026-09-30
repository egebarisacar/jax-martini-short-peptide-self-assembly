#!/usr/bin/env python3
"""Where the puller actually sits in the torus window, and how much water the hole holds.

Three questions asked on 2026-09-11 about the k = 125, r0 = 1.70 nm torus window:
  1. how many water beads are in the hole?
  2. does the puller touch the 79-mer's INNER face?
  3. is the window axis a ring-plane radius running outside -> outer face -> dough
     -> inner face?

The pull coordinate is `pull-coord1-dim = Y N Y`, which drops the symmetry-axis
component, so the coordinate is the CYLINDRICAL RADIUS about the torus's own
symmetry axis. A window centre is therefore not a point but a cylinder of that
radius, and this script reports where that cylinder falls relative to the dough.

Geometry is measured, never assumed:
  * the symmetry axis is the SMALLEST-variance principal axis of the 79-mer, which
    for a ring is the axis perpendicular to the ring plane;
  * every position is unwrapped against the 79-mer CENTRE, not against one atom,
    because the object is wider than half the box in no direction here but the
    centre-referenced form is the one that stays correct if it ever is.

Reads a .gro, never a .tpr: this GROMACS build writes a tpx MDAnalysis cannot parse,
and a .gro needs no topology reader at all.
"""
import argparse
import pathlib

import numpy as np

N_PULL_BEADS = 8
CONTACT_NM = 0.47      # Martini 3 bead contact distance, the convention used throughout


def read_gro(path):
    """Positions in nm, bead names, and the box vector. Fixed-format columns."""
    lines = pathlib.Path(path).read_text().splitlines()
    n = int(lines[1])
    names, xyz = [], np.empty((n, 3))
    for i in range(n):
        L = lines[2 + i]
        names.append(L[10:15].strip())
        xyz[i] = (float(L[20:28]), float(L[28:36]), float(L[36:44]))
    box = np.array([float(v) for v in lines[2 + n].split()[:3]])
    return np.array(names), xyz, box


def unwrap_to(ref, xyz, box):
    """Minimum-image every position against a single reference POINT."""
    return ref + (xyz - ref) - box * np.round((xyz - ref) / box)


def cylindrical(xyz, centre, axis):
    d = xyz - centre
    h = d @ axis
    rho = np.linalg.norm(d - np.outer(h, axis), axis=1)
    return rho, h


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("gro", type=pathlib.Path)
    ap.add_argument("--n-mol", type=int, default=80)
    ap.add_argument("--r0", type=float, default=1.70, help="the window centre, nm")
    ap.add_argument("--grid", default="1.70,4.60", help="design-D grid lo,hi in nm")
    args = ap.parse_args()

    names, xyz, box = read_gro(args.gro)
    n_pep = args.n_mol * 8
    if len(xyz) < n_pep:
        raise SystemExit(f"{args.gro} holds {len(xyz)} beads, fewer than {n_pep} peptide beads")

    pull = xyz[:N_PULL_BEADS]
    agg = xyz[N_PULL_BEADS:n_pep]
    water = xyz[n_pep:][np.isin(names[n_pep:], ("W", "WF", "WP"))]

    # Centre and axis from the 79-mer alone, unwrapped against its own first bead and
    # then re-referenced to the resulting centre so the centre itself is trustworthy.
    agg_u = unwrap_to(agg[0], agg, box)
    agg_u = unwrap_to(agg_u.mean(axis=0), agg_u, box)
    centre = agg_u.mean(axis=0)
    evals, evecs = np.linalg.eigh(np.cov((agg_u - centre).T))
    axis = evecs[:, 0]                      # smallest variance = the symmetry axis
    axis /= np.linalg.norm(axis)

    rho_agg, h_agg = cylindrical(agg_u, centre, axis)
    rho_in, rho_out = rho_agg.min(), rho_agg.max()
    half_thick = np.abs(h_agg).max()
    ring_mid = 0.5 * (rho_in + rho_out)

    pull_u = unwrap_to(centre, pull, box)
    rho_pull, h_pull = cylindrical(pull_u, centre, axis)
    rho_pull_c, _ = cylindrical(pull_u.mean(axis=0)[None, :], centre, axis)
    rho_pull_c = float(rho_pull_c[0])

    water_u = unwrap_to(centre, water, box)
    rho_w, h_w = cylindrical(water_u, centre, axis)

    # Nearest 79-mer bead to the puller, and separately to the puller's innermost bead.
    d = np.linalg.norm(agg_u[None, :, :] - pull_u[:, None, :], axis=2)
    nearest = d.min()
    inner_beads = agg_u[rho_agg <= rho_in + 0.30]        # the inner face, a 3 A shell
    d_inner = np.linalg.norm(inner_beads[None, :, :] - pull_u[:, None, :], axis=2).min()

    print(f"file                         {args.gro}")
    print(f"box                          {box[0]:.2f} x {box[1]:.2f} x {box[2]:.2f} nm")
    print(f"symmetry axis (measured)     [{axis[0]:+.3f} {axis[1]:+.3f} {axis[2]:+.3f}]")
    print(f"principal variances          {evals[0]:.3f}  {evals[1]:.3f}  {evals[2]:.3f} nm^2")
    print()
    print("--- the 79-mer torus, cylindrical radius about that axis ---")
    print(f"inner face   rho_in          {rho_in:.3f} nm")
    print(f"ring centreline              {ring_mid:.3f} nm")
    print(f"outer face   rho_out         {rho_out:.3f} nm")
    print(f"dough thickness rho_out-rho_in {rho_out - rho_in:.3f} nm")
    print(f"axial half-thickness         {half_thick:.3f} nm")
    print()
    print("--- 1. water in the hole ---")
    for hcut in (0.5, 1.0, 1.5, half_thick):
        sel = (rho_w < rho_in) & (np.abs(h_w) < hcut)
        print(f"rho < {rho_in:.3f} nm and |axial| < {hcut:.2f} nm :  {int(sel.sum()):5d} water beads"
              f"   = {int(sel.sum())*4:5d} real water molecules")
    sel_all = rho_w < rho_in
    print(f"rho < {rho_in:.3f} nm, any axial position    :  {int(sel_all.sum()):5d} water beads"
          f"   (the through-hole column, open at both ends)")
    print()
    print("--- 2. the puller at r0 = %.2f nm ---" % args.r0)
    print(f"puller centre rho            {rho_pull_c:.3f} nm   (target {args.r0:.2f})")
    print(f"puller beads rho span        {rho_pull.min():.3f} - {rho_pull.max():.3f} nm")
    print(f"puller axial |h| span        {np.abs(h_pull).min():.3f} - {np.abs(h_pull).max():.3f} nm")
    print(f"nearest 79-mer bead          {nearest:.3f} nm   "
          f"({'TOUCHING' if nearest <= CONTACT_NM else 'not touching'} at {CONTACT_NM} nm)")
    print(f"nearest INNER-FACE bead      {d_inner:.3f} nm   "
          f"({'TOUCHING' if d_inner <= CONTACT_NM else 'not touching'})")
    # ⚑ Radius alone does NOT say the puller is in the dough. A cylinder of radius rho
    # meets the tube only over a band of axial heights; outside that band the SAME rho is
    # satisfied in bulk water above or below the hole. The honest test is the distance to
    # the ring CENTRELINE CIRCLE, which is what "inside the tube" actually means.
    r_tube = 0.5 * (rho_out - rho_in)
    h_pull_c = float((pull_u.mean(axis=0) - centre) @ axis)
    d_tube = float(np.hypot(rho_pull_c - ring_mid, h_pull_c))
    in_band = rho_in <= rho_pull_c <= rho_out
    inside = d_tube <= r_tube
    print(f"radius in the dough's band?  {'yes' if in_band else 'no'}"
          f"   ({rho_pull_c:.3f} vs {rho_in:.3f}-{rho_out:.3f} nm)")
    print(f"axial |h| of puller centre   {abs(h_pull_c):.3f} nm   "
          f"(the dough reaches |h| = {half_thick:.3f} nm)")
    print(f"distance to ring centreline  {d_tube:.3f} nm   vs tube radius {r_tube:.3f} nm")
    print(f"IS THE PULLER IN THE DOUGH?  {'YES' if inside else 'NO'}")
    if inside:
        print(f"  depth past the inner face  {rho_pull_c - rho_in:+.3f} nm")
    else:
        print(f"  ⚑ it is {d_tube - r_tube:.3f} nm OUTSIDE the dough surface, and it satisfies")
        print(f"    the umbrella by sitting on the same cylinder ABOVE/BELOW the ring.")
    # how wide is the axial band in which this rho really does cut the dough?
    off = r_tube**2 - (rho_pull_c - ring_mid)**2
    if off > 0:
        print(f"  at rho = {rho_pull_c:.3f} nm the cylinder meets the dough only for "
              f"|h| <= {np.sqrt(off):.3f} nm")
    print()
    lo, hi = (float(v) for v in args.grid.split(","))
    print(f"--- 3. what the {lo:.2f}-{hi:.2f} nm grid crosses ---")
    for label, rho in (("bulk water, outside", hi),
                       ("outer face", rho_out),
                       ("ring centreline", ring_mid),
                       ("this window", args.r0),
                       ("inner face", rho_in),
                       ("hole centre", 0.0)):
        mark = "  <-- grid stops here" if abs(rho - lo) < 1e-9 else ""
        inb = "in grid" if lo - 1e-9 <= rho <= hi + 1e-9 else "OUTSIDE GRID"
        print(f"  {label:<22} rho = {rho:5.3f} nm   [{inb}]{mark}")
    if lo > rho_in:
        print(f"\n  ⚑ the grid's inner end {lo:.2f} nm stops {lo - rho_in:.3f} nm SHORT of the "
              f"inner face at {rho_in:.3f} nm,\n    so no window reaches the inner face or the hole.")


if __name__ == "__main__":
    main()
