#!/usr/bin/env python3
"""How many molecules make up one length of a tube-shaped aggregate.

WHY. The 80-molecule detachment target was chosen before anyone measured how many
molecules a real tube-forming run actually puts in a comparable piece of tube. This gives
a number to replace 80 with, taken from force fields that do build tubes.

METHOD. Largest cluster under the minimum-image convention (reusing pbc_aware_shape's own
clustering, so the definition matches everything else here), its principal axis from the
gyration tensor, then molecules per nanometre of axial length.

REMOVED 2026-09-01: a "molecules per 1.9 nm bilayer repeat" derived count used to live here,
multiplying molecules_per_nm by a single global BILAYER_REPEAT_NM = 1.9 constant. That 1.9 nm
was the axial-layering repeat measured on exactly two systems (`phase23`/`phase24`, the two
plain-gradient-descent 9-parameter runs, important.md Q104.8) -- both flagged in the SAME
entry as a flat-stacked-bilayer FAILURE MODE, not a real tube-former. Every other system
tested with that same method, including the Martini 2.1-E reference, showed no stable axial
repeat at all (5-7 A scatter between frames). So the constant was carrying a failure mode's
own geometry into a target-sizing number for the systems that are supposed to be exemplars.
molecules_per_nm has no such dependency -- it needs no repeat length, just the cluster and its
axis -- so it is kept as the sizing number.

⚠ ONLY MEANINGFUL FOR AN ELONGATED AGGREGATE. For a sphere or a shapeless blob the axis is
arbitrary and "per nanometre of length" means nothing. The asphericity is reported beside
every number so a reader can discard rows where it is low.

Usage: tube_cross_section.py --topology G --trajectory X --label L [--out-dir D] [--n-frames 10]
"""
import argparse, json, sys
from pathlib import Path
import numpy as np
import MDAnalysis as mda

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))
from pbc_aware_shape import clusters_pbc, unwrap_and_rank, shape_anisotropy  # noqa: E402

SEL = "name BB or name SC1 or name SC2 or name SC3"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--topology", required=True)
    ap.add_argument("--trajectory", required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--n-frames", type=int, default=10)
    cli = ap.parse_args(argv)

    u = mda.Universe(cli.topology, cli.trajectory)
    pep = u.select_atoms(SEL)
    nmol_total = len(pep) // 8
    per_nm, lengths, asph, frac = [], [], [], []
    n = len(u.trajectory)
    for i in range(max(0, n - cli.n_frames), n):
        ts = u.trajectory[i]
        box = ts.dimensions[:3].astype(float)
        pos = pep.positions.astype(float)
        members, _, pairs = clusters_pbc(pos, ts.dimensions)
        unwrapped, _ = unwrap_and_rank(pos, members, pairs, box)
        a, ratio, _ = shape_anisotropy(unwrapped)
        centred = unwrapped - unwrapped.mean(axis=0)
        w, v = np.linalg.eigh(np.cov(centred.T))
        axis = v[:, int(np.argmax(w))]
        proj = centred @ axis
        # 5th-95th percentile length, so a single stray bead cannot set the extent
        lo, hi = np.percentile(proj, [5, 95])
        length_nm = (hi - lo) / 10.0
        n_in_cluster = len(members) / 8.0
        if length_nm <= 0:
            continue
        per_nm.append(n_in_cluster / length_nm)
        lengths.append(length_nm)
        asph.append(a)
        frac.append(len(members) / len(pep))

    if not per_nm:
        raise SystemExit("no usable frames")
    pn = float(np.mean(per_nm)); pn_sd = float(np.std(per_nm))
    out = {"label": cli.label, "n_molecules_total": nmol_total,
           "largest_cluster_fraction": float(np.mean(frac)),
           "asphericity_pbc": float(np.mean(asph)),
           "aggregate_length_nm": float(np.mean(lengths)),
           "molecules_per_nm": pn, "molecules_per_nm_sd": pn_sd,
           "n_frames": len(per_nm),
           "caveat": "only meaningful for an elongated aggregate; check asphericity_pbc"}
    if cli.out_dir:
        d = Path(cli.out_dir); d.mkdir(parents=True, exist_ok=True)
        (d / "tube_cross_section.json").write_text(json.dumps(out, indent=2) + "\n")
    print(f"  {cli.label:26s} N={nmol_total:5d}  asph {out['asphericity_pbc']:+.3f}  "
          f"len {out['aggregate_length_nm']:6.1f} nm  "
          f"{pn:6.1f} +- {pn_sd:.1f} molecules/nm")
    return 0


if __name__ == "__main__":
    sys.exit(main())
