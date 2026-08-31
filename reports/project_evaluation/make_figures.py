#!/usr/bin/env python3
"""Figures for reports/project_evaluation.pdf.

Every number plotted here was recomputed directly from the trajectories on disk
by the scripts described in the report's own appendix; nothing is copied from a
previous analysis.  Run from the repository root or from this directory.
"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "figures")
os.makedirs(OUT, exist_ok=True)

TUBE, BLOB, WARN, GREY = "#1B6CA8", "#C1443C", "#E08A1E", "#666666"
plt.rcParams.update({"font.size": 9, "axes.grid": True, "grid.alpha": 0.25,
                     "axes.spines.top": False, "axes.spines.right": False})

# ---------------------------------------------------------------- Figure 1
# Asphericity of the largest aggregate against time, measured both ways, for the
# rebuilt Martini 2.1-E 800-molecule panel run.
t = np.array([0, 50, 100, 150, 200, 250, 300, 350, 400, 450, 500, 550, 600, 650,
              700, 750, 800, 850, 900, 950, 1000, 1050, 1100, 1150, 1200])
nopbc = np.array([0.571, 0.363, -0.453, -0.651, -0.291, -0.713, -0.608, 0.220, 0.400,
                  0.487, 0.513, 0.442, 0.462, 0.154, 0.143, 0.444, 0.742, 0.618,
                  0.552, 0.660, 0.626, 0.472, 0.368, 0.099, -0.091])
pbc = np.array([0.571, 0.288, -0.617, -0.646, -0.567, -0.851, -0.710, 0.636, 0.652,
                0.654, 0.648, 0.628, 0.619, 0.587, 0.667, 0.626, 0.613, 0.607,
                0.628, 0.585, 0.625, 0.640, 0.646, 0.673, 0.607])

fig, ax = plt.subplots(figsize=(7.2, 3.5))
ax.axhspan(0.5, 1.05, color=TUBE, alpha=0.05)
ax.axhline(0.5, color=GREY, ls="--", lw=1.1)
ax.text(1265, 0.72, "tube\nthreshold\n0.5", fontsize=7.2, color=GREY, ha="left", va="center")
ax.axvspan(1238.8, 1250, color=WARN, alpha=0.35, lw=0)
ax.plot(t, nopbc, "-o", ms=3.4, lw=1.5, color=BLOB,
        label="as the descriptor suite computes it (no periodic images)")
ax.plot(t, pbc, "-o", ms=3.4, lw=1.9, color=TUBE,
        label="same frames, periodic images handled")
ax.annotate("the 11.2 ns the reported\nvalue is averaged over",
            xy=(1244, -0.30), xytext=(940, -0.75), fontsize=7.5, color=WARN,
            ha="center", arrowprops=dict(arrowstyle="->", color=WARN, lw=1.1))
ax.set_xlabel("simulation time t (ns)")
ax.set_ylabel("asphericity of the largest aggregate\n(+1 = rod, 0 = disc, −1 = sphere)")
ax.plot(1250, 0.462, "*", ms=13, color="#111111", zorder=5)
ax.annotate("0.462: the value the panel\ntable reports for this run",
            xy=(1250, 0.462), xytext=(940, 0.10), fontsize=7.4, color="#111111", ha="center",
            arrowprops=dict(arrowstyle="->", color="#111111", lw=1.0))
ax.set_xlim(-20, 1330); ax.set_ylim(-1.02, 1.02)
ax.legend(loc="lower left", fontsize=7.8, framealpha=0.9)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig1_asphericity_vs_time.png"), dpi=200)
plt.close(fig)

# ---------------------------------------------------------------- Figure 2
# Every system scored both ways.
rows = [
    # label, no-PBC, PBC-aware, percolating?, dissolved?
    ("phase6",            0.747,  0.528, True,  False),
    ("phase6b",          -0.208, -0.332, False, False),
    ("phase6c",          -0.628, -0.728, False, False),
    ("phase8b",           0.429,  0.369, False, False),
    ("phase9",            0.011, -0.285, False, False),
    ("phase9b",          -0.162, -0.033, False, False),
    ("phase13a",          0.823,  0.482, True,  False),
    ("phase13b",         -0.330, -0.829, False, False),
    ("phase13c",         -0.480, -0.583, False, False),
    ("phase13d",          0.532,  0.062, False, False),
    ("phase13e",          0.164, -0.320, False, False),
    ("phase13f",         -0.733, -0.732, False, False),
    ("stock M3",          0.464,  0.354, False, True),
    ("SC4/SC4-Q4",       -0.120, -0.575, False, False),
    ("SC3/SC3-Q3",       -0.165, -0.273, False, False),
    ("SC4/SC5-Q4",       -0.022, -0.305, False, False),
    ("M2.1-E 800",        0.462,  0.603, False, False),
    ("M2.1-E 800 pre-agg",0.674,  0.736, True,  False),
    ("M2.1-C 800 pre-agg",0.218, -0.176, False, False),
    ("M2.1-E 1200 ref",   0.683,  0.872, False, False),
    ("M2.1-C 1200 ref",   0.050, -0.022, False, False),
]
offsets = {
    "phase6": (8, 4), "phase6b": (-8, -14), "phase6c": (8, -12), "phase8b": (8, 6),
    "phase9": (8, -12), "phase9b": (-10, 8), "phase13a": (8, -10), "phase13b": (8, 4),
    "phase13c": (8, -3), "phase13d": (8, -3), "phase13e": (8, -3), "phase13f": (-10, 8),
    "stock M3": (-14, -16), "SC4/SC4-Q4": (8, -3), "SC3/SC3-Q3": (-10, 9),
    "SC4/SC5-Q4": (8, 5), "M2.1-E 800": (-13, 9), "M2.1-E 800 pre-agg": (8, -3),
    "M2.1-C 800 pre-agg": (8, -3), "M2.1-E 1200 ref": (-16, 8), "M2.1-C 1200 ref": (8, 4),
}
fig, ax = plt.subplots(figsize=(7.2, 5.8))
ax.axhline(0.5, color=GREY, ls="--", lw=1.0)
ax.axvline(0.5, color=GREY, ls="--", lw=1.0)
ax.plot([-1, 1], [-1, 1], color=GREY, lw=0.8, alpha=0.5)
ax.add_patch(plt.Rectangle((0.5, -1.15), 0.62, 1.65, color=BLOB, alpha=0.07, lw=0))
ax.add_patch(plt.Rectangle((-1.15, 0.5), 1.65, 0.62, color=TUBE, alpha=0.07, lw=0))
for lab, a, b, perc, diss in rows:
    if diss:
        c, m, fc = GREY, "s", "white"
    elif perc:
        c, m, fc = WARN, "o", "white"
    else:
        c, m, fc = (TUBE, "o", TUBE) if b > 0.5 else (BLOB, "o", BLOB)
    ax.plot(a, b, m, ms=7, mfc=fc, mec=c, mew=1.6)
    ax.annotate(lab, (a, b), textcoords="offset points", xytext=offsets.get(lab, (8, -3)),
                fontsize=6.8, color="#333333",
                ha="right" if offsets.get(lab, (8, 0))[0] < 0 else "left")
ax.text(0.80, -1.05, "verdict flips\npass to fail", fontsize=7.5, color=BLOB, ha="center")
ax.text(-0.80, 0.98, "verdict flips\nfail to pass", fontsize=7.5, color=TUBE, ha="center", va="top")
ax.set_xlabel("asphericity as the descriptor suite reports it (no periodic images)")
ax.set_ylabel("asphericity of the same frames, periodic images handled")
ax.set_xlim(-1.15, 1.15); ax.set_ylim(-1.15, 1.15)
h = [plt.Line2D([], [], ls="", marker="o", mfc=TUBE, mec=TUBE, ms=7, label="finite aggregate, passes once corrected"),
     plt.Line2D([], [], ls="", marker="o", mfc=BLOB, mec=BLOB, ms=7, label="finite aggregate, fails once corrected"),
     plt.Line2D([], [], ls="", marker="o", mfc="white", mec=WARN, mew=1.6, ms=7, label="aggregate wraps the box, so no shape is defined"),
     plt.Line2D([], [], ls="", marker="s", mfc="white", mec=GREY, mew=1.6, ms=7, label="does not aggregate: shape of a 4 % fragment")]
ax.legend(handles=h, loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=1, fontsize=7.4, framealpha=0.95)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig2_verdict_flips.png"), dpi=200, bbox_inches="tight")
plt.close(fig)

# ---------------------------------------------------------------- Figure 3
# angular_uniformity under rigid rotations of the very same coordinates.
systems = ["Martini 2.1-E 1200,\nreference tube", "phase13a,\n800 molecules", "phase13f,\n800 molecules"]
stored  = [0.2001, 0.6816, 0.0014]
rot_lo  = [0.0223, 0.2512, 0.0011]
rot_hi  = [0.3275, 0.5210, 0.1653]
invar   = [0.0255, 0.2832, 0.0012]
x = np.arange(len(systems))
fig, ax = plt.subplots(figsize=(7.2, 3.4))
ax.axhline(0.04, color=GREY, ls="--", lw=1.1)
ax.text(-0.45, 0.058, "pass threshold, angular uniformity > 0.04", fontsize=7.5, color=GREY)
for i in range(len(systems)):
    ax.vlines(x[i] - 0.16, rot_lo[i], rot_hi[i], color=BLOB, lw=7, alpha=0.35)
    ax.plot(x[i] - 0.16, stored[i], "o", ms=8, color=BLOB, zorder=3)
    ax.plot(x[i] + 0.16, invar[i], "D", ms=8, color=TUBE, zorder=3)
ax.set_xticks(x); ax.set_xticklabels(systems, fontsize=8)
ax.set_ylabel("angular uniformity\n(azimuthal entropy deficit)")
ax.set_ylim(-0.03, 0.80)
h = [plt.Line2D([], [], ls="", marker="o", color=BLOB, ms=8, label="formula in tfi_analysis.py: value as stored"),
     plt.Line2D([], [], marker="", color=BLOB, lw=7, alpha=0.35, label="same formula, same coordinates, after six random rigid rotations"),
     plt.Line2D([], [], ls="", marker="D", color=TUBE, ms=8, label="azimuth taken in the plane perpendicular to the principal axis (rotation-invariant)")]
ax.legend(handles=h, loc="upper center", bbox_to_anchor=(0.5, -0.20), fontsize=7.2, framealpha=0.92)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig3_angular_uniformity_rotation.png"), dpi=200, bbox_inches="tight")
plt.close(fig)

print("wrote:", sorted(os.listdir(OUT)))
