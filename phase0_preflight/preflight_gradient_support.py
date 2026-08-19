#!/usr/bin/env python3
"""
preflight_gradient_support.py

Question: if we optimise Martini 3 against a dimer PMF, do the trainable LJ-epsilon
groups actually MOVE the observable?

DiffTRe's sensitivity of any observable O to a group scale s_g is

    d<O>/d log s_g  =  -beta * s_g * Cov(O, E_g)

so the dimensionless health check is |corr(O, E_g)| over the reference frames.
The 2026-08-04 campaign measured this for the morphology axes of the AP_TFI fork
and found |corr| <= 0.37 for every axis against every group, while SASA scored
0.51-0.91 (RESULTS.md T0.1).  Here O = r, the umbrella coordinate, and the frames
are the *already existing* Martini 3 umbrella windows of 03_dimer_free_energy.

No new simulation.  Reads only files already on disk.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import MDAnalysis as mda
from MDAnalysis.lib.distances import capped_distance

REPO = Path("/ds/students/go34rit_ege_baris_acar/Thesis/jax-martini")
sys.path.insert(0, str(REPO))
from FF_self_assembly import utils  # noqa: E402

WIN_ROOT = REPO / "equilibrium_measurements_2026_08/03_dimer_free_energy/windows_martini3/windows"
ITP = REPO / "FF_self_assembly/data/params/m3/martini_v3.0.0.itp"

CUTOFF_NM = 1.1
MOL_A = np.arange(0, 8)
MOL_B = np.arange(8, 16)
# FF_cg.itp (Martini 3): BB=Q5, SC1=SC4, SC2=TC5, SC3=TC5
PEP_TYPES = ["Q5", "SC4", "TC5", "TC5"] * 4   # 2 residues x 2 molecules = 16 beads
AROM_LOCAL = np.array([1, 2, 3, 5, 6, 7])   # SC1,SC2,SC3 of both residues, per molecule
BB_LOCAL = np.array([0, 4])                 # BB of both residues, per molecule

GROUPS = ["aromatic_aromatic", "aromatic_backbone", "aromatic_water", "backbone_water"]


def shifted_lj_sum(idx_l, idx_r, dist_ang, types, sig, eps):
    """Same functional form as FF_self_assembly/opt_wet_m3.py::sum_group_pair_energy."""
    if len(idx_l) == 0:
        return 0.0
    tl, tr = types[idx_l], types[idx_r]
    s = sig[tl, tr]
    e = eps[tl, tr]
    r = dist_ang / 10.0
    x6 = (s / r) ** 6
    x12 = x6 ** 2
    shift = 4.0 * e * ((s / CUTOFF_NM) ** 12 - (s / CUTOFF_NM) ** 6)
    return float((4.0 * e * (x12 - x6) - shift).sum())


def make_whole(pos, box_len):
    """Unwrap the 8 beads of one molecule against bead 0 (orthorhombic box)."""
    ref = pos[0]
    d = pos - ref
    d -= box_len * np.round(d / box_len)
    return ref + d


def analyse_window(wdir: Path, eps, sig):
    gro, xtc = wdir / "umb.gro", wdir / "umb.xtc"
    if not (gro.exists() and xtc.exists()):
        return None
    u = mda.Universe(str(gro), str(xtc))
    pep = u.select_atoms("name BB or name SC1 or name SC2 or name SC3")
    wat = u.select_atoms("name W")
    pep_ix, wat_ix = pep.indices, wat.indices

    types = np.zeros(u.atoms.n_atoms, dtype=np.int32)
    for k, gi in enumerate(pep_ix):
        types[gi] = utils.bead_type_to_idx[PEP_TYPES[k]]
    types[wat_ix] = utils.bead_type_to_idx["W"]

    arom_ix = pep_ix[np.concatenate([AROM_LOCAL, AROM_LOCAL + 8])]
    bb_ix = pep_ix[np.concatenate([BB_LOCAL, BB_LOCAL + 8])]
    molid = np.zeros(u.atoms.n_atoms, dtype=np.int32)
    molid[pep_ix[8:]] = 1

    rs, E = [], {g: [] for g in GROUPS}
    cut_ang = 10.0 * CUTOFF_NM
    for ts in u.trajectory:
        box = ts.dimensions.astype(float)
        L = box[0]
        P = u.atoms.positions.astype(float)

        a = make_whole(P[pep_ix[MOL_A]], L).mean(axis=0)
        b = make_whole(P[pep_ix[MOL_B]], L).mean(axis=0)
        d = b - a
        d -= L * np.round(d / L)
        rs.append(float(np.linalg.norm(d)) / 10.0)   # nm

        # peptide-peptide groups, intermolecular pairs only
        for gname, left, right in (("aromatic_aromatic", arom_ix, arom_ix),
                                   ("aromatic_backbone", arom_ix, bb_ix)):
            pairs, dd = capped_distance(P[left], P[right], max_cutoff=cut_ang,
                                        box=box, return_distances=True)
            if len(pairs) == 0:
                E[gname].append(0.0)
                continue
            li, ri = left[pairs[:, 0]], right[pairs[:, 1]]
            keep = molid[li] != molid[ri]
            if gname == "aromatic_aromatic":
                keep &= li < ri            # each unordered pair once
            E[gname].append(shifted_lj_sum(li[keep], ri[keep], dd[keep], types, sig, eps))

        # peptide-water groups
        for gname, left in (("aromatic_water", arom_ix), ("backbone_water", bb_ix)):
            pairs, dd = capped_distance(P[left], P[wat_ix], max_cutoff=cut_ang,
                                        box=box, return_distances=True)
            if len(pairs) == 0:
                E[gname].append(0.0)
                continue
            E[gname].append(shifted_lj_sum(left[pairs[:, 0]], wat_ix[pairs[:, 1]],
                                           dd, types, sig, eps))

    r = np.asarray(rs)
    out = {"window": wdir.name, "n_frames": len(r),
           "r_mean": float(r.mean()), "r_std": float(r.std(ddof=1))}
    for g in GROUPS:
        e = np.asarray(E[g])
        out[f"E_{g}_mean"] = float(e.mean())
        out[f"E_{g}_std"] = float(e.std(ddof=1))
        out[f"corr_{g}"] = (float(np.corrcoef(r, e)[0, 1])
                            if e.std() > 1e-12 and r.std() > 1e-12 else float("nan"))
    return out


def main():
    eps, sig = utils.read_lj_params(ITP)
    rows = []
    for wdir in sorted(WIN_ROOT.glob("w*p*")):
        if not wdir.is_dir():
            continue
        res = analyse_window(wdir, eps, sig)
        if res is None:
            continue
        rows.append(res)
        print(f"{res['window']:7s} n={res['n_frames']:4d} <r>={res['r_mean']:.3f} "
              f"sd={res['r_std']:.3f} | " +
              " ".join(f"{g.split('_')[0][:4]}-{g.split('_')[1][:4]}={res['corr_'+g]:+.2f}"
                       for g in GROUPS), flush=True)
    out = Path(__file__).with_name("preflight_gradient_support.json")
    out.write_text(json.dumps(rows, indent=2))
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
