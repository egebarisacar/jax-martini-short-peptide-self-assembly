#!/usr/bin/env python3
"""Tube cross-section: how many molecules make up one portion of an aggregate.

Two panels over the same systems, sorted by elongation:

  LEFT   molecules per nm of aggregate axis -- the raw linear density.
  RIGHT  molecules per 1.9 nm bilayer repeat -- the same number multiplied by the
         compositional repeat measured in the axial-layering analysis. This is the panel
         to read when choosing a training-target size, because a target has to contain a
         whole repeat to represent the wall at all.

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
# The current training target, for reference on both panels. 80 molecules in the 80-mer
# target occupy a slab equivalent to 42 molecules per nm (important.md Q111.6).
TARGET_PER_NM, TARGET_PER_REPEAT, TARGET_LABEL = 42.0, 80.0, "current 80-mer target"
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
    per_rep = np.array([float(r["molecules_per_1.9nm_repeat"]) for r in rows])
    good = asp > ELONG_CRIT
    col = ["#C1443C" if g else "0.72" for g in good]

    fig, axes = plt.subplots(1, 2, figsize=(11.6, 0.34*len(rows)+2.1), sharey=True)
    y = np.arange(len(rows))
    for ax, val, err, tgt, xlabel, title in (
            (axes[0], per_nm, sd, TARGET_PER_NM, "molecules per nm of aggregate axis",
             "Linear density along the axis"),
            (axes[1], per_rep, sd*1.9, TARGET_PER_REPEAT, "molecules per 1.9 nm bilayer repeat",
             "Molecules in one bilayer repeat")):
        ax.barh(y, val, xerr=err, color=col, height=0.66,
                error_kw=dict(ecolor="0.35", lw=0.8, capsize=2))
        ax.axvline(tgt, color="#1B6CA8", ls="--", lw=1.4)
        ax.set_xlabel(xlabel); ax.set_title(title, fontsize=9.5)
        g = val[good]
        if len(g):
            ax.axvspan(g.min(), g.max(), color="#C1443C", alpha=0.07, zorder=0)
            ax.annotate(f"{TARGET_LABEL}\n{tgt:.0f}", xy=(tgt, len(rows)-0.4),
                        xytext=(4, 0), textcoords="offset points", color="#1B6CA8",
                        fontsize=7.6, va="top", ha="left")
    axes[0].set_yticks(y)
    axes[0].set_yticklabels([f"{l}   [asph {a:+.2f}]" for l, a in zip(lab, asp)], fontsize=7.4)
    axes[0].invert_yaxis()

    g = per_rep[good]
    fig.legend(handles=[Patch(color="#C1443C", label=f"elongated, asphericity > {ELONG_CRIT} (n={good.sum()})"),
                        Patch(color="0.72", label=f"blob: axis is arbitrary, number is noise (n={(~good).sum()})")],
               frameon=False, loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.055))
    fig.suptitle("How many diphenylalanine molecules make one portion of a tube\n"
                 f"elongated systems span {per_nm[good].min():.0f}–{per_nm[good].max():.0f} per nm "
                 f"= {g.min():.0f}–{g.max():.0f} per 1.9 nm repeat (median {np.median(g):.0f}); "
                 f"the current target is {TARGET_PER_REPEAT:.0f}, below the floor",
                 fontsize=10)
    dest = OUT / "tube_cross_section_table.png"
    fig.savefig(dest); plt.close(fig)
    print(f"  {len(rows)} systems, {good.sum()} elongated")
    print(f"    per nm     : {per_nm[good].min():.1f} - {per_nm[good].max():.1f}  median {np.median(per_nm[good]):.1f}")
    print(f"    per 1.9 nm : {g.min():.0f} - {g.max():.0f}  median {np.median(g):.0f}   target {TARGET_PER_REPEAT:.0f}")
    print(f"  wrote {dest}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
