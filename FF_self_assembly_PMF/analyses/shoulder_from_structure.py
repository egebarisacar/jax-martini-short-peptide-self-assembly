#!/usr/bin/env python3
"""Locate the dimer PMF's shoulder from an ASSEMBLED simulation, not from umbrella sampling.

METHOD. Build the molecule-centre-of-mass radial distribution function g(r), minimum-image
corrected, then take w(r) = -kT ln g(r). Find the first minimum of w (the well) and, after
it, the first LOCAL MINIMUM OF THE SLOPE above a depth floor (the shoulder) -- the same
definition analyses/shoulder_reachability.py uses on the trained curves.

⚠ THIS IS NOT THE TWO-BODY PMF, and the difference matters. In a condensed aggregate
-kT ln g(r) is the MANY-BODY pair correlation: it carries packing shells from all the
neighbours, not just the pair. It answers "where does the second coordination feature sit
in a real aggregate", which is a different question from the umbrella-sampling dimer
shoulder. Never quote the two as the same number.

⚠ Only frames from the second half of the trajectory are used, so the aggregate has formed.

Usage: shoulder_from_structure.py --topology G --trajectory X --label L [--out-dir D]
                                  [--n-frames 20] [--rmax 25] [--bin 0.25] [--temp 303]
"""
import argparse, json, sys
from pathlib import Path
import numpy as np
import MDAnalysis as mda

R_KJ = 0.0083144621          # kJ/(mol K), the same constant opt_wet_m3.get_kt uses
SEL = "name BB or name SC1 or name SC2 or name SC3"


def com_rdf(u, sel, n_frames, rmax, binw):
    pep = u.select_atoms(sel)
    nb = len(pep)
    if nb % 8:
        raise SystemExit(f"{nb} peptide beads is not a multiple of 8")
    nmol = nb // 8
    edges = np.arange(0.0, rmax + binw, binw)
    hist = np.zeros(len(edges) - 1)
    nt = len(u.trajectory)
    frames = range(max(nt // 2, nt - n_frames), nt)
    used = 0
    vol = 0.0
    for i in frames:
        ts = u.trajectory[i]
        box = ts.dimensions[:3].astype(float)
        pos = pep.positions.astype(float).reshape(nmol, 8, 3)
        # minimum-image reconstruction per molecule before averaging, or a molecule split
        # across a boundary lands its centre in the middle of the box
        a = pos[:, 0, :]
        rel = pos - a[:, None, :]
        rel -= box * np.round(rel / box)
        com = a + rel.mean(axis=1)
        d = com[:, None, :] - com[None, :, :]
        d -= box * np.round(d / box)
        r = np.linalg.norm(d, axis=2)
        iu = np.triu_indices(nmol, k=1)
        hist += np.histogram(r[iu], bins=edges)[0]
        vol += float(np.prod(box))
        used += 1
    if used == 0:
        raise SystemExit("no frames used")
    vol /= used
    centres = 0.5 * (edges[1:] + edges[:-1])
    shell = 4.0 / 3.0 * np.pi * (edges[1:] ** 3 - edges[:-1] ** 3)
    ideal = used * (nmol * (nmol - 1) / 2.0) * shell / vol
    with np.errstate(divide="ignore", invalid="ignore"):
        g = np.where(ideal > 0, hist / ideal, 0.0)
    return centres, g, nmol, used


def features(r, w, floor_frac=0.10):
    finite = np.isfinite(w)
    r, w = r[finite], w[finite]
    if len(w) < 8:
        return None
    plateau = w[-5:].mean()
    iw = int(np.argmin(w))
    depth = plateau - w[iw]
    if depth <= 0.05:
        return None
    slope = np.gradient(w, r)
    floor = floor_frac * depth
    for j in range(iw + 2, len(r) - 2):
        if plateau - w[j] < floor:
            break
        if slope[j] < slope[j - 1] and slope[j] < slope[j + 1] and slope[j] >= 0:
            return dict(well_depth=depth, well_r=r[iw],
                        shoulder_depth=plateau - w[j], shoulder_r=r[j],
                        ratio=(plateau - w[j]) / depth)
    return dict(well_depth=depth, well_r=r[iw], shoulder_depth=None,
                shoulder_r=None, ratio=None)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--topology", required=True)
    ap.add_argument("--trajectory", required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--n-frames", type=int, default=20)
    ap.add_argument("--rmax", type=float, default=25.0)
    ap.add_argument("--bin", type=float, default=0.25)
    ap.add_argument("--temp", type=float, default=303.0)
    cli = ap.parse_args(argv)

    kT = R_KJ * cli.temp
    u = mda.Universe(cli.topology, cli.trajectory)
    r, g, nmol, used = com_rdf(u, SEL, cli.n_frames, cli.rmax, cli.bin)
    with np.errstate(divide="ignore", invalid="ignore"):
        w = np.where(g > 0, -kT * np.log(g), np.nan)
    f = features(r, w)
    out = {"label": cli.label, "n_molecules": nmol, "n_frames_used": used,
           "kT_kJ": kT, "topology": cli.topology, "trajectory": cli.trajectory,
           "caveat": "many-body -kT ln g(r) from an assembled system, NOT the two-body "
                     "umbrella-sampling dimer PMF"}
    out.update({k: (None if v is None else float(v)) for k, v in (f or {}).items()})
    if cli.out_dir:
        d = Path(cli.out_dir); d.mkdir(parents=True, exist_ok=True)
        (d / "shoulder_from_structure.json").write_text(json.dumps(out, indent=2) + "\n")
        np.savetxt(d / "com_rdf.csv", np.column_stack([r, g, w]),
                   delimiter=",", header="r_A,g_r,w_kJ_per_mol", comments="")
    if f and f["shoulder_r"] is not None:
        print(f"  {cli.label:26s} n={nmol:5d}  well {f['well_depth']:5.2f} kJ/mol @ "
              f"{f['well_r']:5.2f} A   shoulder {f['shoulder_depth']:5.2f} @ "
              f"{f['shoulder_r']:5.2f} A   ratio {f['ratio']:.3f}")
    elif f:
        print(f"  {cli.label:26s} n={nmol:5d}  well {f['well_depth']:5.2f} kJ/mol @ "
              f"{f['well_r']:5.2f} A   NO SHOULDER RESOLVED")
    else:
        print(f"  {cli.label:26s} n={nmol:5d}  no usable well")
    return 0


if __name__ == "__main__":
    sys.exit(main())
