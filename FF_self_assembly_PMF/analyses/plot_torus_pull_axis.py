#!/usr/bin/env python3
"""plot_torus_pull_axis.py -- the window coordinate the torus simulations ACTUALLY used,
next to the one the user asked for. Written 2026-09-07 so the two can be compared directly.

LEFT   what ran: r is a plain 3-D centre-to-centre distance to the other 79 molecules, and
       a ring's centre of mass sits in the middle of its EMPTY HOLE. One value of r is
       therefore a SPHERE, and the same r is satisfied in the dough, in the hole water, and
       directly above or below the ring. The white markers are MEASURED: the mean position
       of the pulled molecule over the last 20 frames of each of the nine windows.
RIGHT  what was asked for: the ring-plane radius, the distance from the doughnut's own
       symmetry axis. A constant value of that is a CYLINDER, so the molecule comes in from
       bulk, meets the outer dough face, crosses the dough and stops at the inner face.
"""
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
from pathlib import Path

SEED = ("/ds/students/go34rit_ege_baris_acar/Thesis/jax-martini/PMF_prework/"
        "target_structures/hand_built_shapes/torus/seed_torus80.gro")
OUT = ("/ds/students/go34rit_ege_baris_acar/Thesis/jax-martini/FF_self_assembly_PMF/"
       "output/all_simulations_figures/torus_pull_axis_current_vs_asked.png")
COL = {"BB": "#00d000", "SC1": "#ff8000", "SC2": "#ffa6d9", "SC3": "#a65229"}
RAD = {"BB": .235, "SC1": .205, "SC2": .170, "SC3": .170}
R_RING, A_ROPE = 3.483, 0.800
HOLE, OUTER = R_RING - A_ROPE, R_RING + A_ROPE

# MEASURED mean position of the pulled molecule, last 20 frames of each running window.
# (rho, |h|) in nm, from the check run on 2026-09-07.
MEAS = [("k=25  r0=1.80", 1.44, 1.05, 0), ("k=50  r0=1.80", 1.69, 0.63, 0),
        ("k=100 r0=1.80", 1.29, 1.31, 0), ("k=25  r0=3.60", 3.55, 0.17, 23),
        ("k=50  r0=3.60", 0.90, 3.49, 0), ("k=100 r0=3.60", 3.58, 0.60, 16),
        ("k=25  r0=5.40", 4.69, 2.69, 0), ("k=50  r0=5.40", 5.29, 0.82, 0),
        ("k=100 r0=5.40", 5.31, 0.72, 0)]


def read(path):
    L = Path(path).read_text().splitlines(); n = int(L[1])
    nm, xyz = [], []
    for l in L[2:2+n]:
        nm.append(l[10:15].strip())
        xyz.append([float(l[20:28]), float(l[28:36]), float(l[36:44])])
    x = np.array(xyz); return np.array(nm), x - x.mean(axis=0)


def beads(ax, nm, xyz, h_i, v_i, slab_i, slab=0.45):
    keep = np.abs(xyz[:, slab_i]) < slab
    for pos in ("SC2", "SC3", "SC1", "BB"):
        m = keep & (nm == pos)
        ax.scatter(xyz[m, h_i], xyz[m, v_i], s=(RAD[pos]*2)**2*230, c=COL[pos],
                   edgecolors="none", zorder=2)


def frame(ax, title, xl, yl):
    ax.set_aspect("equal"); ax.set_xlim(-6.3, 6.3); ax.set_ylim(-6.3, 6.3)
    ax.set_title(title, fontsize=12, fontweight="bold", pad=8)
    ax.set_xlabel(xl, fontsize=9); ax.set_ylabel(yl, fontsize=9)
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values(): s.set_color("#999999")


nm, xyz = read(SEED)
fig, axes = plt.subplots(2, 2, figsize=(13.0, 13.4))

# ---------- row 1: face on, looking down the symmetry axis -------------------------
for j, lab in enumerate(("WHAT RAN", "WHAT WAS ASKED FOR")):
    ax = axes[0, j]
    beads(ax, nm, xyz, 0, 2, 1)
    frame(ax, f"{lab}\nface on, looking down the doughnut's axis", "x (nm)", "z (nm)")
    if j == 0:
        for r in (1.80, 3.60, 5.40):
            ax.add_patch(Circle((0, 0), r, fc="none", ec="#c0392b", lw=1.8, ls=(0, (5, 3)), zorder=5))
        ax.text(0, -5.95, "r = 1.80 / 3.60 / 5.40 nm\nfrom the ring's centre of mass",
                ha="center", fontsize=9, color="#c0392b",
                bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#c0392b"))
    else:
        for r in (HOLE, R_RING, OUTER):
            ax.add_patch(Circle((0, 0), r, fc="none", ec="#1a5276", lw=1.8, ls=(0, (5, 3)), zorder=5))
        ax.annotate("", xy=(HOLE, 0), xytext=(5.9, 0),
                    arrowprops=dict(arrowstyle="-|>", mutation_scale=20, lw=3.0, color="#1a5276"), zorder=6)
        ax.text(0, -5.95, "ring radius, 5.50 → 2.70 nm\nfrom the symmetry axis",
                ha="center", fontsize=9, color="#1a5276",
                bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#1a5276"))

# ---------- row 2: edge on -- THIS is where the two differ -------------------------
for j, lab in enumerate(("WHAT RAN", "WHAT WAS ASKED FOR")):
    ax = axes[1, j]
    beads(ax, nm, xyz, 0, 1, 2)
    frame(ax, "edge on: the doughnut seen from the side\n(its axis is vertical)", "x (nm)", "y = the axis (nm)")
    if j == 0:
        for r in (1.80, 3.60, 5.40):
            ax.add_patch(Circle((0, 0), r, fc="none", ec="#c0392b", lw=1.8, ls=(0, (5, 3)), zorder=5))
        for lbl, rho, h, npep in MEAS:
            for s in (+1, -1):
                ax.plot(rho, s*h, "o", ms=9, mfc="white",
                        mec=("#1a5276" if npep else "#c0392b"), mew=2.0, zorder=7)
        ax.text(0, -5.95, "a fixed r is a SPHERE:\nthe same r is dough, hole water, or above the ring",
                ha="center", fontsize=9, color="#c0392b",
                bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#c0392b"))
    else:
        for r in (HOLE, R_RING, OUTER):
            for s in (+1, -1):
                ax.plot([s*r, s*r], [-6.1, 6.1], color="#1a5276", lw=1.8, ls=(0, (5, 3)), zorder=5)
        ax.annotate("", xy=(HOLE, 0), xytext=(5.9, 0),
                    arrowprops=dict(arrowstyle="-|>", mutation_scale=20, lw=3.0, color="#1a5276"), zorder=6)
        ax.text(0, -5.95, "a fixed ring radius is a CYLINDER:\nit always crosses the dough",
                ha="center", fontsize=9, color="#1a5276",
                bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#1a5276"))

fig.text(0.5, 0.975, "The torus window coordinate: what the nine stopped simulations used, "
         "and what was asked for", ha="center", va="top", fontsize=15, fontweight="bold")
fig.text(0.5, 0.948,
         "Dough is solid peptide between ring radius 2.68 and 4.28 nm.\n"
         "Circles on the left are loci of constant r; lines on the right are loci of constant "
         "ring radius.\n"
         "Open markers, bottom left, are MEASURED — the mean position of the pulled molecule "
         "over the last 20 frames of each window.\n"
         "Blue = it touched peptide (2 of 9).   Red = zero peptide contacts (7 of 9).",
         ha="center", va="top", fontsize=10, color="#444444", linespacing=1.6)
fig.tight_layout(rect=[0.01, 0.01, 0.99, 0.905])
fig.savefig(OUT, dpi=150, facecolor="white")
print("wrote", OUT)
