#!/usr/bin/env python3
"""k_scan_slab_cavity.py -- criteria 1 and 2 for September Campaign 1's TWO-DISC arm.

⚑⚑ WHY analyses/aggregate_architecture.py IS NOT USED FOR THIS SHAPE.
That tool builds a CYLINDRICAL radial profile about the aggregate's own principal axis,
which is the right frame for a tube and works for a vesicle too, because a spherical shell
has no preferred axis and a cylindrical cut through it still resolves the wall. The
two-disc stack is different: its principal axis IS the stacking axis (design D builds it
5.80 nm tall and 4.18 nm wide), so a cylindrical radial profile averages over z and mixes
disc material with channel water at every radius. The cavity here is a SLAB, not a sphere,
and it has to be measured along z.

WHAT THIS MEASURES
------------------
  CRITERION 1  water density inside the designed channel, as a fraction of bulk.
               The channel is the slab |z| < gap/2 and lateral radius < disc radius,
               both taken from the build, not guessed.
  CRITERION 2  the leaflet structure, as a profile along the stacking axis. Two stacked
               bilayer discs should show FOUR backbone maxima -- the outer face and the
               channel face of each disc -- with the ring density inside each disc.

⚑ THE PULLED MOLECULE IS EXCLUDED from the axis and the profiles: it is the bias
mechanism, not part of the restrained structure. Bulk water density is measured in the
same box, far from the aggregate, so it needs no external constant.

⭐ A CHECK THE CODE CANNOT FAKE. The build's own arithmetic says the channel is
pi * 2.092^2 * 2.60 = 35.74 nm^3 and holds 216.7 water beads at bulk density. This script
prints the bead count it actually finds in that same volume, so the two can be compared.

Usage:
    k_scan_slab_cavity.py --scan-root PMF_prework/window_restrain_4_shapes/bidisc \
                          --gap-nm 2.60 --disc-radius-nm 2.092
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

BEADS_PER_MOL = 8
N_PULLER_MOL = 1


def principal_axis(pos):
    """Longest-variance axis of the restrained aggregate. For a two-disc stack this is
    the stacking axis, because the object is taller than it is wide."""
    rel = pos - pos.mean(axis=0)
    w, v = np.linalg.eigh(rel.T @ rel / len(rel))
    return pos.mean(axis=0), v[:, int(np.argmax(w))]


def unwrap(points, ref, box):
    """Minimum image relative to a reference point, per frame's own box."""
    d = points - ref
    return ref + (d - box * np.round(d / box))


def measure(wdir, gap_a, disc_r_a, last_frames):
    import MDAnalysis as mda

    wdir = Path(wdir)
    u = mda.Universe(str(wdir / "md.gro"), str(wdir / "md.xtc"))
    pep = u.select_atoms("resname PHE")
    wat = u.select_atoms("resname W")
    n_mol = len(pep) // BEADS_PER_MOL
    keep = np.array([m * BEADS_PER_MOL + b for m in range(N_PULLER_MOL, n_mol)
                     for b in range(BEADS_PER_MOL)], dtype=int)
    bb_local = [0, 4]
    bb_keep = np.array([m * BEADS_PER_MOL + b for m in range(N_PULLER_MOL, n_mol)
                        for b in bb_local], dtype=int)
    ring_keep = np.array([m * BEADS_PER_MOL + b for m in range(N_PULLER_MOL, n_mol)
                          for b in (2, 3, 6, 7)], dtype=int)

    half_gap, edges = gap_a / 2.0, np.arange(-32.0, 32.01, 2.0)
    zc = 0.5 * (edges[:-1] + edges[1:])
    frames = list(u.trajectory)[-last_frames:]
    occ, bb_prof, ring_prof, counts, bulks = [], [], [], [], []

    for ts in frames:
        box = ts.dimensions[:3]
        agg = unwrap(pep.positions[keep], pep.positions[keep][0], box)
        centre, axis = principal_axis(agg)

        def cyl(p):
            d = unwrap(p, centre, box) - centre
            z = d @ axis
            lat = np.linalg.norm(d - np.outer(z, axis), axis=1)
            return z, lat

        wz, wlat = cyl(wat.positions)
        # ⚑ BULK REFERENCE, and the first version of this was WRONG. It counted water
        # with cylindrical radius > 45 A -- a selection with NO limit along the axis --
        # against the volume of a cylinder only 64 A tall, so the reference volume was
        # ~26 % too large, the bulk density ~26 % too low, and the channel came out
        # DENSER THAN BULK at every k, which is what gave it away.
        # The fix is a region whose volume is exact: everything outside a sphere of
        # radius R about the aggregate centre. R = 35 A comfortably contains the object
        # (it reaches about 30 A) and is far below the 70 A half-box, so the sphere
        # neither clips the aggregate nor wraps onto itself.
        d_all = unwrap(wat.positions, centre, box) - centre
        r_all = np.linalg.norm(d_all, axis=1)
        R_EXCL = 35.0
        bulk_n = int((r_all > R_EXCL).sum())
        bulk_vol = box[0] * box[1] * box[2] - (4.0 / 3.0) * np.pi * R_EXCL ** 3
        bulk = bulk_n / bulk_vol if bulk_vol > 0 else np.nan
        bulks.append(float(bulk))

        in_channel = (np.abs(wz) < half_gap) & (wlat < disc_r_a)
        n_ch = int(in_channel.sum())
        vol = np.pi * disc_r_a ** 2 * gap_a
        occ.append(float((n_ch / vol) / bulk))
        counts.append(n_ch)

        bz, blat = cyl(pep.positions[bb_keep])
        rz, rlat = cyl(pep.positions[ring_keep])
        bb_prof.append(np.histogram(bz[blat < disc_r_a], bins=edges)[0])
        ring_prof.append(np.histogram(rz[rlat < disc_r_a], bins=edges)[0])

    bbp = np.mean(bb_prof, axis=0)
    rgp = np.mean(ring_prof, axis=0)
    pk = [i for i in range(1, len(bbp) - 1)
          if bbp[i] >= bbp[i - 1] and bbp[i] > bbp[i + 1] and bbp[i] > 0.25 * bbp.max()]
    return {"window": wdir.name, "n_frames": len(frames),
            "bulk_beads_per_nm3": float(np.mean(bulks)) * 1000.0,
            "bulk_nm3_per_bead": 1.0 / (float(np.mean(bulks)) * 1000.0),
            "channel_water_over_bulk": float(np.mean(occ)),
            "channel_water_beads": float(np.mean(counts)),
            "z_A": [float(v) for v in zc],
            "bb_profile": [float(v) for v in bbp],
            "ring_profile": [float(v) for v in rgp],
            "backbone_maxima_z_A": [float(zc[i]) for i in pk],
            "n_backbone_maxima": len(pk)}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--scan-root", required=True)
    p.add_argument("--gap-nm", type=float, required=True)
    p.add_argument("--disc-radius-nm", type=float, required=True)
    p.add_argument("--last-frames", type=int, default=100)
    p.add_argument("--json", default="")
    a = p.parse_args()

    gap_a, disc_a = a.gap_nm * 10.0, a.disc_radius_nm * 10.0
    designed = np.pi * disc_a ** 2 * gap_a / 1000.0 / 0.165
    print(f"channel slab: |z| < {gap_a/2:.1f} A, lateral < {disc_a:.1f} A, "
          f"volume {np.pi*disc_a**2*gap_a/1000:.2f} nm^3")
    print(f"the BUILD's own arithmetic says that volume holds {designed:.1f} water beads "
          f"at bulk density -- compare the counts below\n")
    hdr = (f"{'k':>5} {'window':>7} {'water/bulk':>11} {'beads found':>12} "
           f"{'nm3/bead':>9} {'bb maxima':>10} {'maxima at z (A)':>28}")
    print(hdr); print("-" * len(hdr))

    root, results = Path(a.scan_root), []
    for kdir in sorted((d for d in root.iterdir()
                        if d.is_dir() and re.fullmatch(r"k\d+", d.name)),
                       key=lambda d: int(d.name[1:])):
        for wdir in sorted(d for d in kdir.iterdir()
                           if d.is_dir() and re.fullmatch(r"r\d+p\d+", d.name)):
            r = measure(wdir, gap_a, disc_a, a.last_frames)
            r["k_kJ_per_mol_nm2"] = int(kdir.name[1:])
            results.append(r)
            zs = ", ".join(f"{v:+.0f}" for v in r["backbone_maxima_z_A"])
            print(f"{r['k_kJ_per_mol_nm2']:>5} {r['window']:>7} "
                  f"{r['channel_water_over_bulk']:>11.3f} {r['channel_water_beads']:>12.1f} "
                  f"{r['bulk_nm3_per_bead']:>9.4f} "
                  f"{r['n_backbone_maxima']:>10} {zs:>28}")
    if a.json:
        Path(a.json).write_text(json.dumps(results, indent=1))
        print(f"\nwrote {a.json}")


if __name__ == "__main__":
    main()
