#!/usr/bin/env python3
"""Does the detaching monomer touch the aggregate in each shape's innermost window?

Asked on 2026-09-11: the monomer in the r0 = 1.70 nm window should touch the inner
surface, as it does in the vesicle and the two discs -- is that what actually happens
in every shape? Measured with puller_contact_census.py on three frames of each
finished window, plus the current 80-molecule training target as the reference for
what a working innermost window looks like.

Contact convention is 0.47 nm, the Martini bead contact distance used throughout this
project.
"""
import argparse
import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO = pathlib.Path(__file__).resolve().parents[2]
OUT = REPO / "FF_self_assembly_PMF/output/all_simulations_figures/innermost_window_contacts.png"
CONTACT_NM = 0.47

# label, dim, r0, [(nearest nm, contacts) per frame], colour
ROWS = [
    ("training 80-mer\nw2p70  (reference)", "Y Y Y", 2.70,
     [(0.375, 11), (0.312, 8), (0.428, 2)], "#4c78a8"),
    ("sphere\nk125 r1p7", "Y Y Y", 1.70,
     [(0.330, 20), (0.328, 29), (0.341, 25)], "#8c564b"),
    ("vesicle\nk125 r1p7", "Y Y Y", 1.70,
     [(0.341, 25), (0.338, 25), (0.358, 12)], "#2b7bb9"),
    ("two discs\nk125 r1p7", "Y Y Y", 1.70,
     [(0.414, 3), (0.795, 0), (0.795, 0)], "#d95f02"),
    ("torus\nk125 r1p7", "Y N Y", 1.70,
     [(3.180, 0), (4.022, 0), (4.022, 0)], "#a00000"),
]
# the training row's three frames are w2p70/w2p80/w3p00, not a time series
FRAME_NOTE = ["w2p70, w2p80, w3p00", "0, 25, 50 ns", "0, 25, 50 ns", "0, 25, 50 ns",
              "0 ns, then stopped"]


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=pathlib.Path, default=OUT)
    args = ap.parse_args()

    labels = [r[0] for r in ROWS]
    y = np.arange(len(ROWS))[::-1]

    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.4), sharey=True)

    ax = axes[0]
    ax.axvspan(0, CONTACT_NM, color="#d9f0d9", zorder=0)
    ax.axvline(CONTACT_NM, color="#14713a", lw=1.4, ls="--", zorder=2)
    ax.text(CONTACT_NM + 0.06, y[0] + 0.42, f"contact, {CONTACT_NM} nm",
            color="#14713a", fontsize=9, fontweight="bold", va="center")
    for row, yy in zip(ROWS, y):
        vals = [f[0] for f in row[3]]
        ax.plot(vals, [yy] * 3, "o", ms=9, mfc=row[4], mec="white", mew=1.3, zorder=4)
        ax.plot([min(vals), max(vals)], [yy, yy], color=row[4], lw=2.4, zorder=3)
        if min(vals) > CONTACT_NM:
            ax.text(max(vals) + 0.12, yy, "never touches", color=row[4], fontsize=9,
                    va="center", fontweight="bold")
    ax.set_xscale("log")
    ax.set_xlim(0.25, 8.0)
    ax.set_xlabel("nearest 79-mer bead to any puller bead  (nm, log scale)")
    ax.set_title("How close the monomer gets", fontsize=12)

    ax = axes[1]
    for row, yy in zip(ROWS, y):
        vals = [f[1] for f in row[3]]
        ax.plot(vals, [yy] * 3, "o", ms=9, mfc=row[4], mec="white", mew=1.3, zorder=4)
        ax.plot([min(vals), max(vals)], [yy, yy], color=row[4], lw=2.4, zorder=3)
        ax.text(max(vals) + 0.9, yy, f"{min(vals)}–{max(vals)}", color=row[4],
                fontsize=9, va="center", fontweight="bold")
    ax.axvline(0, color="#a00000", lw=1.2, ls="--")
    ax.set_xlim(-1.5, 34)
    ax.set_xlabel(f"bead pairs within {CONTACT_NM} nm")
    ax.set_title("How much of it is in contact", fontsize=12)

    for ax in axes:
        ax.set_yticks(y)
        ax.set_yticklabels(labels, fontsize=9.5)
        ax.grid(axis="x", alpha=0.22, lw=0.6)
        ax.set_ylim(-0.6, len(ROWS) - 0.4)

    for row, yy, note in zip(ROWS, y, FRAME_NOTE):
        axes[1].text(33.5, yy - 0.30, f"{row[1]},  frames: {note}", fontsize=7.4,
                     color="0.35", ha="right", va="center")

    fig.suptitle("Only the sphere and the vesicle keep the monomer in contact at their "
                 "innermost window", fontsize=13.2)
    fig.text(0.5, 0.015,
             "Three frames per window, measured by analyses/puller_contact_census.py on the "
             "windows' own trajectories; the training row is three window START frames, not a time "
             "series. Contact distance 0.47 nm. ⚑ The torus never touches: its ring-radius "
             "coordinate leaves the axial position free and the puller sits 3.2-4.0 nm above the "
             "ring. ⚑ The two discs start in contact and lose it, the puller settling 0.795 nm off "
             "the disc faces in the channel water, so its innermost window measures a solvated "
             "molecule in a slit rather than a bound one.",
             ha="center", va="bottom", fontsize=7.9, wrap=True)

    fig.tight_layout(rect=(0, 0.10, 1, 0.93))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=175)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
