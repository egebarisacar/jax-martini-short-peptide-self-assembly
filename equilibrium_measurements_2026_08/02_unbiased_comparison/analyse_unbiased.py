#!/usr/bin/env python3
"""
analyse_unbiased.py -- Task D: Martini 2.1 vs Martini 3 on the existing unbiased
1200-FF trajectories.

Three measurements, on the tail window of each trajectory:

  D2  bond-length distributions (BB-BB and BB-SC1).  Framed as VALIDATION: the
      .itp equilibrium values differ by at most 5 %, so this confirms the runs
      are what they claim to be rather than producing a new result.

  D3  radial distribution functions of the side-chain centres and of the backbone
      beads.  Reproduces, on our own data, the observation that Martini 2.1 and
      S-only sets peak near 0.60 nm while T-bead-containing sets peak lower.

  D4  intermolecular CONTACT-TYPE COMPOSITION -- the SC<->SC, SC<->BB and BB<->BB
      fractions of all intermolecular bead contacts inside a common cutoff.  This
      is the one strength-sensitive observable of the three, and it maps directly
      onto the optimizer's parameter groups, including the aromatic<->backbone
      group that currently has no mask.

A single fixed cutoff is used for D4 across all systems so the fractions are
comparable; the RDF-derived first minimum is reported alongside it as a check.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import MDAnalysis as mda
from scipy.spatial import cKDTree

BEADS_PER_MOL = 8
BB_LOCAL = [0, 4]
SC1_LOCAL = [1, 5]
SC_LOCAL = [1, 2, 3, 5, 6, 7]


def minimum_image(d, box):
    return d - box * np.round(d / box)


def rdf_intermolecular(pos, mol_of, box, r_max=2.0, n_bins=200):
    """INTERMOLECULAR-only RDF for one site type, orthorhombic PBC.

    Pairs belonging to the same molecule are removed before histogramming.  This
    is essential here: the two backbone beads of one FF are a 0.35 nm bond and
    the two side-chain centres are ~0.6 nm apart, so an all-pairs RDF puts a
    large intramolecular peak right on top of the intermolecular packing peaks
    the comparison is about.

    positions in Angstrom; returns bin centres in nm.
    """
    edges = np.linspace(0.0, r_max * 10.0, n_bins + 1)
    tree = cKDTree(pos % box, boxsize=box)
    pairs = np.asarray(list(tree.query_pairs(edges[-1])), dtype=int)
    centres = 0.5 * (edges[1:] + edges[:-1]) / 10.0
    if len(pairs) == 0:
        return centres, np.full(n_bins, np.nan)
    keep = mol_of[pairs[:, 0]] != mol_of[pairs[:, 1]]
    pairs = pairs[keep]
    if len(pairs) == 0:
        return centres, np.full(n_bins, np.nan)
    d = np.linalg.norm(minimum_image(pos[pairs[:, 0]] - pos[pairs[:, 1]], box), axis=1)
    counts, _ = np.histogram(d, bins=edges)
    shell = 4.0 / 3.0 * np.pi * (edges[1:] ** 3 - edges[:-1] ** 3)
    volume = float(np.prod(box))
    n = len(pos)
    # query_pairs returns each unordered pair once, so the ideal-gas reference
    # is N*(N-1)/2 pairs spread over the box volume.
    norm = (n * (n - 1) / 2.0 / volume) * shell
    g = counts / np.where(norm > 0, norm, np.nan)
    return centres, g


def first_peak_and_min(r, g, r_lo=0.3, r_hi=1.4):
    m = (r >= r_lo) & (r <= r_hi)
    rr, gg = r[m], g[m]
    if len(rr) == 0 or np.all(np.isnan(gg)):
        return float("nan"), float("nan")
    ipk = int(np.nanargmax(gg))
    r_peak = float(rr[ipk])
    after = gg[ipk:]
    if len(after) < 3:
        return r_peak, float("nan")
    imin = int(np.nanargmin(after))
    return r_peak, float(rr[ipk + imin])


def analyse(label, topology, trajectory, n_tail, stride, cutoff_nm, out_dir, r_max):
    u = mda.Universe(topology, trajectory)
    pep = u.select_atoms("name BB or name SC1 or name SC2 or name SC3")
    n_mol = pep.n_atoms // BEADS_PER_MOL
    frames = list(range(len(u.trajectory)))[-n_tail:][::stride]
    print(f"[D] {label}: {n_mol} molecules, {len(u.trajectory)} frames, "
          f"analysing {len(frames)} frames from the tail", flush=True)

    mol_index = np.repeat(np.arange(n_mol), BEADS_PER_MOL)
    local_index = np.tile(np.arange(BEADS_PER_MOL), n_mol)
    is_bb = np.isin(local_index, BB_LOCAL)
    is_sc = np.isin(local_index, SC_LOCAL)

    bb_bb_len, bb_sc1_len = [], []
    rdf_sc_acc, rdf_bb_acc, r_axis = None, None, None
    n_ss = n_sb = n_bbc = 0

    cutoff_A = cutoff_nm * 10.0
    for fi in frames:
        u.trajectory[fi]
        box = u.dimensions[:3].astype(float)
        pos = pep.positions.astype(float)
        p = pos.reshape(n_mol, BEADS_PER_MOL, 3)

        # --- D2 bond lengths (intramolecular, minimum image) ---
        bb_bb_len.append(np.linalg.norm(minimum_image(p[:, 4] - p[:, 0], box), axis=1))
        bb_sc1_len.append(np.linalg.norm(minimum_image(p[:, 1] - p[:, 0], box), axis=1))
        bb_sc1_len.append(np.linalg.norm(minimum_image(p[:, 5] - p[:, 4], box), axis=1))

        # --- D3 RDFs (intermolecular only) ---
        # Two sites per molecule for each type (one per PHE residue), so the
        # molecule label for the stacked array is [0..n-1, 0..n-1].
        sc_centres = np.concatenate([p[:, 1:4].mean(axis=1), p[:, 5:8].mean(axis=1)])
        bb_pos = np.concatenate([p[:, 0], p[:, 4]])
        site_mol = np.concatenate([np.arange(n_mol), np.arange(n_mol)])
        r_axis, g_sc = rdf_intermolecular(sc_centres, site_mol, box, r_max=r_max)
        _, g_bb = rdf_intermolecular(bb_pos, site_mol, box, r_max=r_max)
        rdf_sc_acc = g_sc if rdf_sc_acc is None else rdf_sc_acc + g_sc
        rdf_bb_acc = g_bb if rdf_bb_acc is None else rdf_bb_acc + g_bb

        # --- D4 intermolecular contact-type composition ---
        tree = cKDTree(pos % box, boxsize=box)
        pairs = np.asarray(list(tree.query_pairs(cutoff_A)), dtype=int)
        if len(pairs):
            inter = mol_index[pairs[:, 0]] != mol_index[pairs[:, 1]]
            pi, pj = pairs[inter, 0], pairs[inter, 1]
            a_sc, b_sc = is_sc[pi], is_sc[pj]
            a_bb, b_bb = is_bb[pi], is_bb[pj]
            n_ss += int(np.sum(a_sc & b_sc))
            n_bbc += int(np.sum(a_bb & b_bb))
            n_sb += int(np.sum((a_sc & b_bb) | (a_bb & b_sc)))

    rdf_sc_acc /= len(frames)
    rdf_bb_acc /= len(frames)
    bb_bb_len = np.concatenate(bb_bb_len) / 10.0
    bb_sc1_len = np.concatenate(bb_sc1_len) / 10.0
    total = n_ss + n_sb + n_bbc

    sc_peak, sc_min = first_peak_and_min(r_axis, rdf_sc_acc)
    bb_peak, bb_min = first_peak_and_min(r_axis, rdf_bb_acc)

    res = {
        "label": label,
        "n_molecules": int(n_mol),
        "n_frames_analysed": len(frames),
        "contact_cutoff_nm": cutoff_nm,
        "bond_BB_BB_nm": {"mean": float(bb_bb_len.mean()), "std": float(bb_bb_len.std()),
                          "median": float(np.median(bb_bb_len))},
        "bond_BB_SC1_nm": {"mean": float(bb_sc1_len.mean()), "std": float(bb_sc1_len.std()),
                           "median": float(np.median(bb_sc1_len))},
        "rdf_sidechain_first_peak_nm": sc_peak,
        "rdf_sidechain_first_min_nm": sc_min,
        "rdf_backbone_first_peak_nm": bb_peak,
        "rdf_backbone_first_min_nm": bb_min,
        "contacts": {
            "SC_SC": n_ss, "SC_BB": n_sb, "BB_BB": n_bbc, "total": total,
            "f_SC_SC": n_ss / total if total else float("nan"),
            "f_SC_BB": n_sb / total if total else float("nan"),
            "f_BB_BB": n_bbc / total if total else float("nan"),
            "contacts_per_molecule": total / (n_mol * len(frames)),
        },
    }
    np.savez_compressed(Path(out_dir) / f"D_{label}.npz",
                        r=r_axis, g_sc=rdf_sc_acc, g_bb=rdf_bb_acc,
                        bond_bb_bb=bb_bb_len, bond_bb_sc1=bb_sc1_len)
    return res


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--systems", required=True,
                   help="JSON list of {label, topology, trajectory}")
    p.add_argument("--n-tail", type=int, default=100, help="frames from the end")
    p.add_argument("--stride", type=int, default=5)
    p.add_argument("--cutoff-nm", type=float, default=0.65)
    p.add_argument("--r-max", type=float, default=2.0)
    p.add_argument("--out-dir", default=".")
    p.add_argument("--out-json", default="D_summary.json",
                   help="summary filename inside --out-dir; set it per system set so two "
                        "different runs cannot overwrite each other")
    a = p.parse_args()

    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    systems = json.loads(Path(a.systems).read_text())
    results = []
    for s in systems:
        results.append(analyse(s["label"], s["topology"], s["trajectory"],
                               a.n_tail, a.stride, a.cutoff_nm, out, a.r_max))
        print(json.dumps(results[-1], indent=2), flush=True)
    (out / a.out_json).write_text(json.dumps(results, indent=2) + "\n")
    print(f"[D] wrote {out / a.out_json}", flush=True)


if __name__ == "__main__":
    main()
