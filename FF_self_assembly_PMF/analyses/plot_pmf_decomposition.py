#!/usr/bin/env python3
"""Plot the dimer PMF decomposition written by decompose_dimer_pmf.sh.

Two separate figures, named after their own content (2026-09-30). One: the two
peptides with each other, split into Lennard-Jones and Coulomb. The other: each
peptide with water, same split. The question the first one exists to answer is
which of its two curves carries the attraction.

⚠ These are INTERACTION ENERGIES, not free energies. They carry no entropy term and
cannot be summed to give w(r). Anderson et al.'s equation 1 decomposes the free
energy; this decomposes the energy, which is the cheaper question and the one that
identifies the channel.
"""
import re
import sys, csv
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def _slug(title):
    """'peptide with peptide' -> 'peptide_with_peptide'. Used to name the two
    split-out files after their own (no-longer-rendered) subplot title."""
    return re.sub(r"[^a-z0-9]+", "_", title.lower()).strip("_")

plt.rcParams.update({
    "font.size": 9, "axes.titlesize": 9.5, "axes.labelsize": 9, "legend.fontsize": 8,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "axes.spines.top": False,
    "axes.spines.right": False, "figure.dpi": 200, "savefig.bbox": "tight",
    "axes.grid": True, "grid.alpha": 0.25, "grid.linewidth": 0.5,
})

PAIR_TTL = {"dimer": "peptide with peptide",
            "80mer": "pulled molecule with the 79-molecule aggregate"}
SOLV_TTL = {"dimer": "peptide with water",
            "80mer": "pulled molecule and aggregate, each with water"}
# Where the verdict is read. The dimer PMF minimum is 6.0 A; the 80-mer window grid
# runs 2.80-4.90 nm and its well sits near 30 A (important.md Q47).
DEFAULT_MIN_A = {"dimer": "6.0", "80mer": "30.0"}

def main(out_dir, system="dimer"):
    """system="dimer" (default, unchanged) or "80mer", which only changes the wording
    and the separation at which the verdict is read. The CSV columns are identical:
    for the 80-mer, A is the pulled molecule and B is the 79-molecule aggregate."""
    out = Path(out_dir)
    rows = list(csv.DictReader(open(out / "decomposition.csv")))
    if not rows:
        print("  no rows to plot"); return
    rows.sort(key=lambda d: float(d["r_nm"]))
    r = np.array([float(d["r_nm"]) for d in rows]) * 10.0      # nm -> Angstrom
    g = lambda k: np.array([float(d[k]) for d in rows])

    lj_ab, co_ab = g("LJ_AB"), g("Coul_AB")
    lj_sv = g("LJ_A_solv") + g("LJ_B_solv")
    co_sv = g("Coul_A_solv") + g("Coul_B_solv")

    # Reference each channel to its own far-field value, so the vertical axis is
    # "change on bringing the two molecules together" rather than an absolute energy.
    far = r >= r.max() - 2.0
    ref = lambda a: a - a[far].mean()

    # Two separate single-panel figures (2026-09-30, at the user's request), one per
    # channel, each named after its own subplot's former title -- no plot in this
    # project carries a top title any more, so the filename is what now carries that
    # identity. Same data and same per-channel arithmetic as the combined figure this
    # replaces.
    for a, b, la, lb, ttl in [
        (ref(lj_ab), ref(co_ab), "Lennard-Jones", "Coulomb", PAIR_TTL[system]),
        (ref(lj_sv), ref(co_sv), "Lennard-Jones", "Coulomb", SOLV_TTL[system]),
    ]:
        fig, ax = plt.subplots(figsize=(5.6, 3.6))
        ax.axhline(0, color="0.6", lw=0.8)
        ax.plot(r, a, "o-", ms=3, lw=1.5, color="#C1443C", label=la)
        ax.plot(r, b, "s-", ms=3, lw=1.5, color="#1B6CA8", label=lb)
        ax.plot(r, a + b, "-", lw=1.2, color="0.35", label="sum")
        ax.set_xlabel("centre-of-mass separation (Å)")
        ax.set_ylabel("interaction energy relative to\nlargest separation (kJ/mol)")
        ax.legend(frameon=False)
        fig.savefig(out / f"{_slug(ttl)}.png")
        plt.close(fig)

    # The one-line verdict, printed and stored.
    #
    # Reported at the PMF MINIMUM (6.0 A for this target), not at the minimum of the
    # energy sum. The energy sum keeps falling all the way into the repulsive wall at
    # 3 A, where the two molecules are compressed on top of each other -- that point
    # is not a state the system occupies and reporting it would be meaningless.
    PMF_MIN_A = float(__import__("os").environ.get("PMF_MIN_A", DEFAULT_MIN_A[system]))
    i = int(np.argmin(np.abs(r - PMF_MIN_A)))
    verdict = (
        f"At the PMF minimum (r = {r[i]:.1f} A): "
        f"Lennard-Jones {ref(lj_ab)[i]:+.2f} kJ/mol, Coulomb {ref(co_ab)[i]:+.2f} kJ/mol. "
        f"The attraction is {'COULOMB' if abs(ref(co_ab)[i]) > abs(ref(lj_ab)[i]) else 'LENNARD-JONES'}-dominated, "
        f"ratio {abs(ref(lj_ab)[i])/max(abs(ref(co_ab)[i]),1e-9):.1f}:1."
    )
    (out / "verdict.txt").write_text(verdict + "\n")
    print("  " + verdict)
    print(f"  wrote {out / (_slug(PAIR_TTL[system]) + '.png')} and {out / (_slug(SOLV_TTL[system]) + '.png')}")

if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else "dimer")
