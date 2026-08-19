#!/usr/bin/env python3
"""Intermolecular side-chain <-> backbone contact share, measured on the protocol-P* runs.

This is the second observable the new fork will use (plan_FF_PMF.md section 3.4).
Its TARGET value has to come from Martini 2.1-E measured on the same system and the same
protocol as the prediction -- the campaign's 0.1926 was measured on a restrained 80-mer,
which has far less edge than a dimer and is not comparable in absolute value.

Contact definition follows the campaign: any intermolecular bead pair within 0.65 nm,
classified SC-SC / SC-BB / BB-BB.  Only windows whose centre lies in the bound region
(<= 0.90 nm) are pooled.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import MDAnalysis as mda
from MDAnalysis.lib.distances import capped_distance

HERE = Path(__file__).resolve().parent
PSTAR = HERE / "pstar"
CUT_ANG = 6.5
BOUND_MAX = 0.90
EQ_PS = 2000.0


def one(ffdir: Path):
    tot = np.zeros(3, dtype=np.int64)
    nframes = 0
    nwin = 0
    for w in sorted(p for p in (ffdir / "windows").glob("w*p*") if p.is_dir()):
        c = float(w.name[1:].replace("p", "."))
        if c > BOUND_MAX:
            continue
        gro, xtc = w / "umb.gro", w / "umb.xtc"
        if not (gro.exists() and xtc.exists()):
            continue
        u = mda.Universe(str(gro), str(xtc))
        pep = u.select_atoms("name BB or name SC1 or name SC2 or name SC3").indices
        A, B = pep[:8], pep[8:]
        isbb = np.array([True, False, False, False] * 2)
        nwin += 1
        for ts in u.trajectory:
            if ts.time < EQ_PS:
                continue
            box = ts.dimensions.astype(float)
            P = u.atoms.positions.astype(float)
            pr, _ = capped_distance(P[A], P[B], max_cutoff=CUT_ANG, box=box,
                                    return_distances=True)
            nframes += 1
            if len(pr) == 0:
                continue
            ia, ib = isbb[pr[:, 0]], isbb[pr[:, 1]]
            tot += np.array([np.sum(~ia & ~ib), np.sum(ia ^ ib), np.sum(ia & ib)])
    n = tot.sum()
    if n == 0:
        return None
    return dict(n_windows=nwin, n_frames=nframes, n_contacts=int(n),
                f_SCSC=float(tot[0] / n), f_SCBB=float(tot[1] / n), f_BBBB=float(tot[2] / n),
                contacts_per_frame=float(n / max(nframes, 1)))


def main():
    out = {}
    print(f"{'force field':<10s} {'windows':>8s} {'frames':>7s} {'contacts':>9s} "
          f"{'f(SC-SC)':>9s} {'f(SC-BB)':>9s} {'f(BB-BB)':>9s}")
    for lbl in ("m21E", "routeA", "stock"):
        d = PSTAR / lbl
        if not d.is_dir():
            continue
        r = one(d)
        if r is None:
            print(f"{lbl:<10s}  no data yet")
            continue
        out[lbl] = r
        print(f"{lbl:<10s} {r['n_windows']:8d} {r['n_frames']:7d} {r['n_contacts']:9d} "
              f"{r['f_SCSC']:9.4f} {r['f_SCBB']:9.4f} {r['f_BBBB']:9.4f}")
    if out:
        (PSTAR / "contact_share.json").write_text(json.dumps(out, indent=2))
        print(f"\nwrote {PSTAR/'contact_share.json'}")
        if "m21E" in out and "stock" in out:
            print(f"\nTARGET for the fork's contact term: f(SC-BB) = {out['m21E']['f_SCBB']:.4f} "
                  f"(Martini 2.1-E), against {out['stock']['f_SCBB']:.4f} at stock Martini 3.")


if __name__ == "__main__":
    main()
