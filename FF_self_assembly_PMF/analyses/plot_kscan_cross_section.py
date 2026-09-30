#!/usr/bin/env python3
"""plot_kscan_cross_section.py -- the SAME central cross-section that
september1_80mer_target_shapes_v6.png draws for the design, taken from a finished
restraint-screen window instead.

⚑ WHY THIS EXISTS. v6 draws a 0.9 nm CENTRAL SLICE. A PyMOL screenshot of the same
window draws the OUTSIDE SURFACE of a closed object. Those two pictures cannot be
compared by eye: from outside, a hollow shell and a solid ball look identical, because
in both cases all you see is the outermost layer. This renders the simulated structure
the way the design figure renders the design, so the two are actually comparable.

Same conventions as v6: beads at their own van der Waals radii, coloured by bead
position (BB green, SC1 orange, SC2 pink, SC3 brown), water pale blue.
"""
import argparse
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

COL = {"BB": "#00d000", "SC1": "#ff8000", "SC2": "#ffa6d9", "SC3": "#a65229"}
RAD = {"BB": 2.35, "SC1": 2.05, "SC2": 1.70, "SC3": 1.70}   # Angstrom, sigma/2
BPM = 8


def read_gro(path):
    lines = Path(path).read_text().splitlines()
    n = int(lines[1])
    names, resn, xyz = [], [], []
    for l in lines[2:2 + n]:
        resn.append(l[5:10].strip()); names.append(l[10:15].strip())
        xyz.append([float(l[20:28]), float(l[28:36]), float(l[36:44])])
    box = [float(v) for v in lines[2 + n].split()[:3]]
    return np.array(names), np.array(resn), np.array(xyz) * 10.0, np.array(box) * 10.0


def unwrap_to(pos, ref, box):
    d = pos - ref
    return ref + (d - box * np.round(d / box))


def panel(ax, names, resn, xyz, box, title, slab, show_water):
    pep = resn == "PHE"
    p = xyz[pep]
    p = unwrap_to(p, p[0], box)
    c = p.mean(axis=0)
    # view down the axis of LEAST variance, so the slice cuts the object open
    rel = p - c
    w, v = np.linalg.eigh(rel.T @ rel / len(rel))
    e = v[:, np.argsort(w)]                       # thinnest first
    view, ax1, ax2 = e[:, 0], e[:, 1], e[:, 2]

    if show_water:
        wat = xyz[resn == "W"]
        wat = c + ((wat - c) - box * np.round((wat - c) / box))
        wz = (wat - c) @ view
        sel = np.abs(wz) < slab / 2
        ax.scatter(((wat[sel] - c) @ ax1), ((wat[sel] - c) @ ax2),
                   s=(2.35 * 2) ** 2 * 0.75, c="#cfe3f5", edgecolors="none", zorder=1)

    z = rel @ view
    keep = np.abs(z) < slab / 2
    order = np.argsort(z[keep])
    xs, ys = (rel[keep] @ ax1)[order], (rel[keep] @ ax2)[order]
    nm = names[pep][keep][order]
    for pos in ("SC2", "SC3", "SC1", "BB"):
        m = nm == pos
        ax.scatter(xs[m], ys[m], s=(RAD[pos] * 2) ** 2 * 1.6, c=COL[pos],
                   edgecolors="none", zorder=2 if pos != "BB" else 3, label=pos)
    ax.set_aspect("equal"); ax.set_title(title, fontsize=10)
    ax.set_xlim(-32, 32); ax.set_ylim(-32, 32); ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_color("#999999")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seed-gro", required=True)
    p.add_argument("--window-gro", required=True)
    p.add_argument("--slab", type=float, default=9.0, help="slice thickness, A (v6 uses 9)")
    p.add_argument("--label", default="")
    p.add_argument("--out", required=True)
    a = p.parse_args()

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 5.0))
    n, r, x, b = read_gro(a.seed_gro)
    panel(axes[0], n, r, x, b, "DESIGN, as built\n(the seed v6 draws)", a.slab, False)
    n, r, x, b = read_gro(a.window_gro)
    panel(axes[1], n, r, x, b, f"SIMULATED, {a.label}\npeptide only", a.slab, False)
    panel(axes[2], n, r, x, b, f"SIMULATED, {a.label}\npeptide + water", a.slab, True)
    axes[0].legend(loc="upper right", fontsize=7, framealpha=0.9, markerscale=0.5)
    fig.suptitle(f"Central cross-section, {a.slab/10:.1f} nm thick, same scale — "
                 "the view v6 draws, taken from the simulation", fontsize=11)
    fig.tight_layout(rect=[0, 0.02, 1, 0.94])
    fig.savefig(a.out, dpi=150)
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
