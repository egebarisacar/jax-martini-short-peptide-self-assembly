#!/usr/bin/env python3
"""Tube cross-section: how many molecules make up one portion of an aggregate.

One panel: molecules per nm of aggregate axis -- the raw linear density -- over every
system, sorted by elongation.

REMOVED 2026-09-01: a second panel used to show "molecules per 1.9 nm bilayer repeat",
multiplying this same density by a single global 1.9 nm constant borrowed from
important.md Q104.8's axial-layering measurement. That 1.9 nm repeat was measured on
exactly two systems, both flagged in the SAME entry as a flat-stacked-bilayer failure
mode (the two plain-gradient-descent 9-parameter runs), not on any real tube-former --
every other system tested that way, including the Martini 2.1-E reference, showed no
stable axial repeat at all. See analyses/tube_cross_section.py's own docstring for the
full account. molecules_per_nm carries no such dependency, so it is the only panel kept.

⚑ ONLY THE ELONGATED SYSTEMS CARRY MEANING. "Molecules per nm of axis" needs an axis.
Systems below the project's own tube criterion (periodic-image-aware asphericity > 0.5)
are blobs; their principal axis is arbitrary and the number is noise. They are drawn in
grey rather than dropped, so the exclusion is visible instead of silent.

Reads output/all_simulations_figures/tube_cross_section_table.csv, written by
tube_cross_section.py. Writes the .png beside it.
"""
import csv, sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

plt.rcParams.update({"font.size":9,"axes.titlesize":9.5,"axes.labelsize":9,"legend.fontsize":8,
 "xtick.labelsize":8,"ytick.labelsize":7.8,"axes.spines.top":False,"axes.spines.right":False,
 "figure.dpi":200,"savefig.bbox":"tight","axes.grid":True,"grid.alpha":0.25,"grid.linewidth":0.5})

FORK = Path(__file__).resolve().parent.parent
OUT = FORK / "output/all_simulations_figures"
# The current training target, for reference. 80 molecules in the 80-mer target occupy a
# slab equivalent to 42 molecules per nm (important.md Q111.6).
TARGET_PER_NM, TARGET_LABEL = 42.0, "current 80-mer target"
ELONG_CRIT = 0.5   # the project's own tube criterion, PBC-aware asphericity


def main():
    src = OUT / "tube_cross_section_table.csv"
    if not src.exists():
        print(f"  missing {src}; run analyses/tube_cross_section.py first"); return 1
    rows = list(csv.DictReader(open(src)))
    rows.sort(key=lambda r: -float(r["asphericity_pbc"]))
    lab = [r["label"] for r in rows]
    asp = np.array([float(r["asphericity_pbc"]) for r in rows])
    per_nm = np.array([float(r["molecules_per_nm"]) for r in rows])
    sd = np.array([float(r["molecules_per_nm_sd"]) for r in rows])
    good = asp > ELONG_CRIT
    col = ["#C1443C" if g else "0.72" for g in good]

    fig, ax = plt.subplots(1, 1, figsize=(6.5, 0.34*len(rows)+2.1))
    y = np.arange(len(rows))
    ax.barh(y, per_nm, xerr=sd, color=col, height=0.66,
            error_kw=dict(ecolor="0.35", lw=0.8, capsize=2))
    ax.axvline(TARGET_PER_NM, color="#1B6CA8", ls="--", lw=1.4)
    ax.set_xlabel("molecules per nm of aggregate axis")
    ax.set_title("Linear density along the axis", fontsize=9.5)
    g = per_nm[good]
    if len(g):
        ax.axvspan(g.min(), g.max(), color="#C1443C", alpha=0.07, zorder=0)
        ax.annotate(f"{TARGET_LABEL}\n{TARGET_PER_NM:.0f}", xy=(TARGET_PER_NM, len(rows)-0.4),
                    xytext=(4, 0), textcoords="offset points", color="#1B6CA8",
                    fontsize=7.6, va="top", ha="left")
    ax.set_yticks(y)
    ax.set_yticklabels([f"{l}   [asph {a:+.2f}]" for l, a in zip(lab, asp)], fontsize=7.4)
    ax.invert_yaxis()

    fig.legend(handles=[Patch(color="#C1443C", label=f"elongated, asphericity > {ELONG_CRIT} (n={good.sum()})"),
                        Patch(color="0.72", label=f"blob: axis is arbitrary, number is noise (n={(~good).sum()})")],
               frameon=False, loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.06))
    fig.suptitle("How many diphenylalanine molecules make one portion of a tube\n"
                 f"elongated systems span {g.min():.0f}–{g.max():.0f} per nm "
                 f"(median {np.median(g):.0f}); the current target is {TARGET_PER_NM:.0f}, below the floor",
                 fontsize=10)
    dest = OUT / "tube_cross_section_table.png"
    fig.savefig(dest); plt.close(fig)
    print(f"  {len(rows)} systems, {good.sum()} elongated")
    print(f"    per nm : {g.min():.1f} - {g.max():.1f}  median {np.median(g):.1f}   target {TARGET_PER_NM:.0f}")
    print(f"  wrote {dest}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
