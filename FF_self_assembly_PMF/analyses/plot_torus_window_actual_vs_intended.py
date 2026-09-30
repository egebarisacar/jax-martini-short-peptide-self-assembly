#!/usr/bin/env python3
"""The torus window's puller satisfies its umbrella while sitting outside the dough.

Asked on 2026-09-11 whether the r0 = 1.70 nm window has the puller entering the dough
along a ring-plane radius. It does not, and this draws why.

`pull-coord1-dim = Y N Y` drops the symmetry-axis component, so the coordinate is the
cylindrical radius rho about the torus axis. That was the right fix for the earlier
fault, where a plain centre-to-centre distance had a SPHERE for its locus and was
satisfied in the hole water. But a radius alone still has a CYLINDER for its locus,
and a cylinder of radius 1.70 nm meets the dough only over a narrow band of axial
heights. Everywhere else on that cylinder is bulk water above or below the ring, and
that is where the puller actually went.

Everything plotted is measured off the window's own frames by torus_window_geometry.py;
nothing here is assumed.
"""
import argparse
import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle

REPO = pathlib.Path(__file__).resolve().parents[2]
OUT = REPO / "FF_self_assembly_PMF/output/all_simulations_figures/torus_window_actual_vs_intended.png"

# Measured by torus_window_geometry.py on the window's own three frames.
RING_MID, R_TUBE = 2.305, 1.144
RHO_IN, RHO_OUT = 1.161, 3.449
R0, GRID_LO, GRID_HI = 1.70, 1.70, 4.60
FRAMES = [("seeded frame", 1.713, 3.550, 2.473, "#f4a261"),
          ("after 5 ns eq", 1.696, 4.428, 3.180, "#e76f51"),
          ("last md frame", 1.650, 5.302, 4.022, "#a00000")]


def draw_torus(ax):
    """The tube cross-section in the (rho, h) half-plane, plus the hole."""
    ax.add_patch(Circle((RING_MID, 0.0), R_TUBE, facecolor="#cdb4a0",
                        edgecolor="#8c564b", lw=1.8, zorder=2))
    ax.axvspan(0, RHO_IN, color="#dbeaf7", zorder=0)
    ax.text(RHO_IN / 2, -5.2, "hole\n(water)", ha="center", va="bottom",
            fontsize=8.5, color="#2b7bb9")
    ax.text(RING_MID, 0.0, "dough", ha="center", va="center", fontsize=9.5,
            color="#5b3a2a", fontweight="bold", zorder=3)
    for x, lab in ((RHO_IN, "inner face"), (RHO_OUT, "outer face")):
        ax.axvline(x, color="#8c564b", lw=0.9, ls=":", zorder=1)
        ax.text(x, 5.9, f"{lab}\n{x:.2f} nm", fontsize=8, color="#8c564b",
                ha="center", va="top")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=pathlib.Path, default=OUT)
    args = ap.parse_args()

    # The axial band in which the rho = R0 cylinder really does cut the dough.
    off2 = R_TUBE**2 - (R0 - RING_MID)**2
    if off2 <= 0:
        raise SystemExit(f"rho = {R0} nm never meets the dough; the figure's premise is wrong")
    h_band = np.sqrt(off2)

    fig, axes = plt.subplots(1, 2, figsize=(13.4, 6.0), sharey=True, sharex=True)

    # ---- what actually happened
    ax = axes[0]
    draw_torus(ax)
    ax.axvline(R0, color="#a00000", lw=2.0, zorder=4)
    ax.text(R0 + 0.12, -2.6, f"the umbrella's locus:\nthe WHOLE cylinder\n$\\rho$ = {R0:.2f} nm",
            fontsize=9, color="#a00000", fontweight="bold", va="top")
    ax.plot([R0, R0], [-h_band, h_band], color="#14713a", lw=6.0, solid_capstyle="butt",
            zorder=5, label=f"the only part in the dough:  |h| ≤ {h_band:.2f} nm")
    for (label, rho, h, near, colour), dy in zip(FRAMES, (-0.55, 0.0, 0.55)):
        ax.plot([rho], [h], marker="X", ms=13, mfc=colour, mec="white", mew=1.5, zorder=6)
        ax.annotate(f"{label}:  |h| = {h:.2f},  gap {near:.2f} nm",
                    xy=(rho, h), xytext=(2.55, h + dy), fontsize=8.6, color=colour,
                    va="center", fontweight="bold",
                    arrowprops=dict(arrowstyle="->", color=colour, lw=1.1))
    ax.set_title("WHAT RAN: the puller drifts up the cylinder", fontsize=12, color="#a00000")
    ax.legend(loc="lower right", fontsize=8.6)

    # ---- what was intended
    ax = axes[1]
    draw_torus(ax)
    ax.annotate("", xy=(RHO_IN - 0.25, 0.0), xytext=(GRID_HI, 0.0),
                arrowprops=dict(arrowstyle="-|>", color="#14713a", lw=3.0,
                                mutation_scale=22), zorder=6)
    for x in np.arange(GRID_LO, GRID_HI + 0.001, 0.10):
        ax.plot([x], [0.0], marker="|", ms=11, color="#14713a", mew=1.6, zorder=7)
    ax.plot([], [], color="#14713a", lw=3.0, label="a ring-plane radius, h pinned at 0")
    ax.plot([GRID_LO], [0.0], marker="o", ms=11, mfc="#a00000", mec="white", mew=1.5, zorder=8)
    ax.annotate(f"grid stops at {GRID_LO:.2f} nm,\n"
                f"{GRID_LO - RHO_IN:.2f} nm short of the inner face",
                xy=(GRID_LO, 0.0), xytext=(0.30, -3.4), fontsize=8.8, color="#a00000",
                fontweight="bold",
                arrowprops=dict(arrowstyle="->", color="#a00000", lw=1.2))
    ax.text(GRID_HI, 0.55, "bulk water\nstart here", fontsize=8.5, color="#14713a",
            ha="center", va="bottom", fontweight="bold")
    ax.set_title("WHAT WAS ASKED: outside → outer face → dough → inner face",
                 fontsize=12, color="#14713a")
    ax.legend(loc="lower right", fontsize=8.6)

    for ax in axes:
        ax.set_xlim(0, 6.0)
        ax.set_ylim(-6.0, 6.0)
        ax.set_xlabel("cylindrical radius $\\rho$ about the torus axis  (nm)")
        ax.grid(alpha=0.2, lw=0.6)
        ax.set_aspect("equal")
    axes[0].set_ylabel("position along the symmetry axis  $h$  (nm)")

    fig.suptitle("The ring-radius coordinate is satisfied without the puller ever "
                 "reaching the dough", fontsize=13.5)
    fig.text(0.5, 0.015,
             f"Cross-section of the solid torus in the (ρ, h) half-plane, measured on the window's "
             f"own frames: ring centreline {RING_MID:.2f} nm, tube radius {R_TUBE:.2f} nm, faces at "
             f"{RHO_IN:.2f} and {RHO_OUT:.2f} nm. `pull-coord1-dim = Y N Y` restrains ρ only, so its "
             f"locus is the entire vertical line at left — the puller is free to slide in h. "
             f"Measured: ρ stays within 0.05 nm of its 1.70 nm target in all three frames while |h| "
             f"grows 3.55 → 4.43 → 5.30 nm and the nearest 79-mer bead recedes 2.47 → 3.18 → "
             f"4.02 nm, against a 0.47 nm contact distance. ⚑ Zero peptide contacts throughout — the "
             f"same class of fault as the Y Y Y windows, one dimension down.",
             ha="center", va="bottom", fontsize=7.9, wrap=True)

    fig.tight_layout(rect=(0, 0.085, 1, 0.935))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=175)
    print(f"rho={R0} nm cuts the dough only for |h| <= {h_band:.3f} nm")
    for label, rho, h, near, _ in FRAMES:
        print(f"  {label.splitlines()[0]:<22} rho={rho:.3f}  |h|={h:.3f}  nearest={near:.3f} nm")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
