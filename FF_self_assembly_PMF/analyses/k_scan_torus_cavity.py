#!/usr/bin/env python3
"""k_scan_torus_cavity.py -- criteria 1 and 2 for the SOLID TORUS arm.

⚑⚑ WHY NEITHER EXISTING TOOL FITS THIS SHAPE.
`aggregate_architecture.py` and `k_scan_slab_cavity.py` both take the aggregate's
LONGEST-variance axis as their reference. For a doughnut that is wrong twice over: the two
long axes lie IN the ring plane and are degenerate with each other, while the axis that
actually matters -- the doughnut's symmetry axis, the one the hole runs along -- is the
SHORTEST. Measured on the built seed the extents are [8.435, 1.522, 8.431] nm, so a
longest-axis convention picks one of the two 8.4 nm directions and measures across the ring
instead of through the hole. This file takes the smallest-variance axis instead.

WHAT IT MEASURES
  criterion 1  water in the CENTRAL HOLE as a fraction of bulk. The hole is the cylinder of
               radius R - a about the symmetry axis, of height 2a -- both read from the
               build, not guessed. ⚑ It is a THROUGH-channel, open to bulk at both ends, so
               a value near 1.0 is expected and a value near 0 would mean the ring had
               closed or collapsed.
  criterion 2  the profile against RING RADIUS, the distance from the symmetry axis. A
               peptide rope with its backbone out should show backbone maxima at the inner
               and outer faces of the dough with the ring beads between them -- the same
               signature the vesicle shows across its wall, in a different coordinate.
"""
from __future__ import annotations
import argparse, json
from pathlib import Path
import numpy as np

BPM, N_PULLER = 8, 1


def symmetry_axis(pos):
    """The doughnut's symmetry axis is the direction of SMALLEST variance, not largest."""
    rel = pos - pos.mean(axis=0)
    w, v = np.linalg.eigh(rel.T @ rel / len(rel))
    return pos.mean(axis=0), v[:, int(np.argmin(w))]


def unwrap(p, ref, box):
    d = p - ref
    return ref + (d - box * np.round(d / box))


def measure(wdir, R_nm, a_nm, last_frames=50, r_excl_A=50.0):
    import MDAnalysis as mda
    wdir = Path(wdir)
    u = mda.Universe(str(wdir / "md.gro"), str(wdir / "md.xtc"))
    pep = u.select_atoms("resname PHE"); wat = u.select_atoms("resname W")
    n_mol = len(pep) // BPM
    keep = np.array([m*BPM+b for m in range(N_PULLER, n_mol) for b in range(BPM)])
    bb = np.array([m*BPM+b for m in range(N_PULLER, n_mol) for b in (0, 4)])
    rg = np.array([m*BPM+b for m in range(N_PULLER, n_mol) for b in (2, 3, 6, 7)])
    hole_r, half_h = (R_nm - a_nm) * 10.0, a_nm * 10.0
    edges = np.arange(0.0, 60.01, 2.0); rc = 0.5*(edges[:-1]+edges[1:])
    occ, cnt, bkg, bbp, rgp = [], [], [], [], []
    # ⚑⚑ UNWRAP ABOUT THE CENTRE, NEVER ABOUT ONE ATOM. This object is 8.44 nm across in a
    # 14 nm box -- WIDER THAN HALF THE BOX. Two beads on opposite sides of the ring are
    # 8.44 nm apart, so a minimum-image correction taken relative to one of them folds the
    # far half of the ring onto the wrong side (8.435 - 14.0 = -5.565 nm) and destroys the
    # profile. Every bead is within 4.5 nm of the CENTRE, which is inside the 7 nm half-box,
    # so the centre is a valid reference. It is taken from eq.gro -- the structure the
    # position restraints hold the aggregate to, and which is not wrapped by construction.
    ref = mda.Universe(str(wdir / "eq.gro"))
    c0 = ref.select_atoms("resname PHE").positions[keep].mean(axis=0)
    for ts in list(u.trajectory)[-last_frames:]:
        box = ts.dimensions[:3]
        agg = unwrap(pep.positions[keep], c0, box)
        c, ax = symmetry_axis(agg)

        def cyl(p):
            d = unwrap(p, c, box) - c
            h = d @ ax
            return np.linalg.norm(d - np.outer(h, ax), axis=1), h, np.linalg.norm(d, axis=1)
        # (water and peptide are both within half a box of the aggregate centre, so this
        #  per-point correction about c IS valid; only an atom-0 reference was not)

        wr, wh, wd = cyl(wat.positions)
        bulk_n = int((wd > r_excl_A).sum())
        bulk_v = box[0]*box[1]*box[2] - (4.0/3.0)*np.pi*r_excl_A**3
        bulk = bulk_n/bulk_v
        inside = (wr < hole_r) & (np.abs(wh) < half_h)
        n = int(inside.sum()); vol = np.pi*hole_r**2*(2*half_h)
        occ.append(float((n/vol)/bulk)); cnt.append(n); bkg.append(float(bulk)*1000.0)
        br, bh, _ = cyl(pep.positions[bb]); rr, rh, _ = cyl(pep.positions[rg])
        bbp.append(np.histogram(br, bins=edges)[0])
        rgp.append(np.histogram(rr, bins=edges)[0])
    # ⚑ DIVIDE BY THE SHELL VOLUME. A cylindrical shell at radius r has volume proportional
    # to r, so raw counts rise with r even at uniform density and every peak drifts outward.
    shell = 2.0 * np.pi * rc * (edges[1] - edges[0])
    bbm, rgm = np.mean(bbp, axis=0) / shell, np.mean(rgp, axis=0) / shell
    # ⚑ PROMINENCE-GUARDED, for the same reason the vesicle profile needed it: a local
    # maximum one bin wide and a hundredth of the peak high is noise, not a leaflet face.
    # A peak must clear the deepest trough between it and the profile maximum by 20 % of
    # that maximum.
    imax = int(np.argmax(bbm)); pk = []
    for i in range(1, len(bbm)-1):
        if not (bbm[i] >= bbm[i-1] and bbm[i] > bbm[i+1] and bbm[i] > 0.30*bbm.max()):
            continue
        lo, hi = (i, imax) if i < imax else (imax, i)
        if i == imax or (bbm[i] - bbm[lo:hi+1].min()) > 0.20*bbm.max():
            pk.append(i)
    return {"window": wdir.name, "n_frames": last_frames,
            "hole_water_over_bulk": float(np.mean(occ)),
            "hole_water_beads": float(np.mean(cnt)),
            "bulk_beads_per_nm3": float(np.mean(bkg)),
            "ring_radius_A": [float(v) for v in rc],
            "bb_profile": [float(v) for v in bbm], "ring_profile": [float(v) for v in rgm],
            "bb_maxima_A": [float(rc[i]) for i in pk],
            "ring_max_A": float(rc[int(np.argmax(rgm))])}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--window-dir", required=True)
    p.add_argument("--ring-R-nm", type=float, required=True)
    p.add_argument("--rope-a-nm", type=float, required=True)
    p.add_argument("--last-frames", type=int, default=50)
    p.add_argument("--json", default="")
    a = p.parse_args()
    r = measure(a.window_dir, a.ring_R_nm, a.rope_a_nm, a.last_frames)
    hr = (a.ring_R_nm - a.rope_a_nm)
    print(f"hole: cylinder radius {hr:.3f} nm, height {2*a.rope_a_nm:.3f} nm about the SYMMETRY axis")
    print(f"  criterion 1  hole water / bulk : {r['hole_water_over_bulk']:.3f}")
    print(f"               beads in the hole : {r['hole_water_beads']:.1f}")
    print(f"               bulk measured     : {1.0/r['bulk_beads_per_nm3']:.4f} nm^3/bead")
    print(f"  criterion 2  backbone maxima   : {', '.join(f'{v:.1f}' for v in r['bb_maxima_A'])} A")
    print(f"               ring maximum      : {r['ring_max_A']:.1f} A")
    print(f"               design says       : dough faces at {10*hr:.1f} and "
          f"{10*(a.ring_R_nm+a.rope_a_nm):.1f} A, core at {10*a.ring_R_nm:.1f} A")
    if a.json:
        Path(a.json).write_text(json.dumps(r, indent=1)); print(f"\nwrote {a.json}")


if __name__ == "__main__":
    main()
