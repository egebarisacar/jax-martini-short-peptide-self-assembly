#!/usr/bin/env python3
"""Ring-ring stacking geometry between phenyl rings of different molecules.

WHAT A PHENYL RING IS HERE. Martini 3 maps each phenylalanine side chain to three
beads -- SC1 (type SC4, bonded to the backbone) plus SC2 and SC3 (both TC5) -- held in a
rigid triangle by constraints of 0.34, 0.34 and 0.29 nm. Those three points define a
plane, so a ring has a well-defined centroid and normal even though the model has no
atoms.

WHAT IS MEASURED, per pair of rings on DIFFERENT molecules:
  * centroid-centroid distance;
  * the angle between the two ring normals, folded into 0-90 degrees because a plane's
    normal has no preferred sign.
Pairs closer than --cutoff are classified by that angle:
  PARALLEL (< 30 deg)   face-to-face or offset stacks
  TILTED   (30-60 deg)
  T-SHAPED (> 60 deg)   edge-to-face

⚠ WHAT THIS CANNOT TELL YOU. In an all-atom model the parallel/T-shaped balance is set by
the aromatic quadrupole: the pi cloud is negative on the faces and positive at the edges,
which is why real benzene prefers T-shaped or offset-parallel over face-to-face. Martini 3
has NO quadrupole -- the three ring beads are uncharged and non-directional (verified in
FF_cg.itp: SC1/SC2/SC3 all carry 0.0). So any angle distribution this script reports is
PACKING, driven by shape and by the Lennard-Jones terms the optimizer trains. It is not
evidence of pi-pi electrostatics, and a match to an all-atom distribution would be a
coincidence of packing, not the same physics. Report it as geometry, never as pi-stacking
energetics.

Usage:
  ring_stacking.py --topology md.gro --trajectory md.xtc --out-dir DIR [--label L]
                   [--cutoff 7.0] [--last-n 10]
"""
import argparse, csv, json, sys
from pathlib import Path
import numpy as np
import MDAnalysis as mda
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({
    "font.size": 9, "axes.titlesize": 9.5, "axes.labelsize": 9, "legend.fontsize": 8,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "axes.spines.top": False,
    "axes.spines.right": False, "figure.dpi": 200, "savefig.bbox": "tight",
    "axes.grid": True, "grid.alpha": 0.25, "grid.linewidth": 0.5,
})


def ring_frames(u, ring_atoms, box):
    """Centroid and unit normal of every ring in the current frame.

    Minimum-image reconstruction: a ring split across a periodic boundary would
    otherwise get a centroid in the middle of the box and a meaningless normal. Each
    ring's second and third beads are unwrapped onto its first before averaging.
    """
    p = ring_atoms.positions.astype(float).reshape(-1, 3, 3)   # (n_rings, 3 beads, xyz)
    a = p[:, 0, :]
    rel = p - a[:, None, :]
    rel -= box * np.round(rel / box)
    whole = a[:, None, :] + rel
    cent = whole.mean(axis=1)
    n = np.cross(whole[:, 1, :] - whole[:, 0, :], whole[:, 2, :] - whole[:, 0, :])
    n /= np.linalg.norm(n, axis=1, keepdims=True)
    return cent, n


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--topology", required=True)
    ap.add_argument("--trajectory", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--label", default="")
    ap.add_argument("--cutoff", type=float, default=7.0,
                    help="centroid separation counted as a ring-ring contact, in Angstrom "
                         "(default 7.0, the first minimum of the outer-ring g(r) rounded up)")
    ap.add_argument("--last-n", type=int, default=10)
    cli = ap.parse_args(argv)

    u = mda.Universe(cli.topology, cli.trajectory)
    rings = u.select_atoms("name SC1 or name SC2 or name SC3")
    if len(rings) % 3:
        raise SystemExit(f"{len(rings)} ring beads is not a multiple of 3")
    n_rings = len(rings) // 3
    # ring -> molecule. Two residues per molecule, one ring each.
    mol_of_ring = np.asarray(rings.resindices).reshape(-1, 3)[:, 0] // 2

    dists, angles = [], []
    n = len(u.trajectory)
    for i in range(max(0, n - cli.last_n), n):
        ts = u.trajectory[i]
        box = ts.dimensions[:3].astype(float)
        cent, nor = ring_frames(u, rings, box)
        d = cent[:, None, :] - cent[None, :, :]
        d -= box * np.round(d / box)
        r = np.linalg.norm(d, axis=2)
        iu = np.triu_indices(n_rings, k=1)
        close = (r[iu] < cli.cutoff) & (mol_of_ring[iu[0]] != mol_of_ring[iu[1]])
        if not close.any():
            continue
        a, b = iu[0][close], iu[1][close]
        cosang = np.abs(np.einsum("ij,ij->i", nor[a], nor[b])).clip(0, 1)
        dists.append(r[iu][close])
        angles.append(np.degrees(np.arccos(cosang)))
    if not dists:
        raise SystemExit("no inter-molecular ring pairs within the cut-off")
    dists = np.concatenate(dists); angles = np.concatenate(angles)

    par = int((angles < 30).sum()); tilt = int(((angles >= 30) & (angles <= 60)).sum())
    tee = int((angles > 60).sum()); tot = len(angles)
    out = Path(cli.out_dir); out.mkdir(parents=True, exist_ok=True)
    summary = {
        "label": cli.label, "cutoff_A": cli.cutoff, "last_n_frames": cli.last_n,
        "n_ring_pairs": tot, "mean_centroid_distance_A": float(dists.mean()),
        "mean_angle_deg": float(angles.mean()),
        "parallel_lt30_frac": par / tot, "tilted_30_60_frac": tilt / tot,
        "tshaped_gt60_frac": tee / tot,
        "isotropic_reference": {"parallel_lt30": 0.134, "tilted_30_60": 0.366,
                                "tshaped_gt60": 0.500,
                                "note": "fractions for randomly oriented planes, where the "
                                        "angle between normals has density sin(theta): "
                                        "1-cos30, cos30-cos60, cos60-cos90"},
        "caveat": "Martini 3 ring beads are uncharged and non-directional, so this is "
                  "packing geometry, not pi-pi electrostatics",
    }
    (out / "ring_stacking.json").write_text(json.dumps(summary, indent=2) + "\n")

    fig, axes = plt.subplots(1, 2, figsize=(10.0, 3.5))
    axes[0].hist(dists, bins=40, color="#1B6CA8")
    axes[0].set_xlabel("ring centroid separation (Å)"); axes[0].set_ylabel("pairs")
    axes[0].set_title("How close the rings sit")
    th = np.linspace(0, 90, 200)
    axes[1].hist(angles, bins=45, density=True, color="#C1443C", label="measured")
    # Two randomly oriented planes give an angle-between-normals density of sin(theta)
    # (a solid-angle effect, not a preference). Normalised over 0-90 deg it is exactly
    # sin(theta), and converting the horizontal axis from radians to degrees divides the
    # density by 180/pi. Anything ABOVE this line is a real orientational preference.
    axes[1].plot(th, np.sin(np.radians(th)) * np.pi / 180.0,
                 color="0.35", lw=1.3, ls="--", label="random orientation, sin θ")
    axes[1].set_xlabel("angle between ring normals (°)"); axes[1].set_ylabel("density")
    axes[1].set_title("Parallel (0°) ... T-shaped (90°)")
    axes[1].legend(frameon=False)
    fig.suptitle(cli.label or Path(cli.out_dir).name, fontsize=10)
    fig.savefig(out / "ring_stacking.png"); plt.close(fig)

    lbl = cli.label or Path(cli.out_dir).name
    print(f"  {lbl}: {tot} inter-molecular ring pairs < {cli.cutoff} A | "
          f"parallel {100*par/tot:5.1f}%  tilted {100*tilt/tot:5.1f}%  T-shaped {100*tee/tot:5.1f}%  "
          f"| mean {dists.mean():.2f} A, {angles.mean():.1f} deg")
    return 0


if __name__ == "__main__":
    sys.exit(main())
