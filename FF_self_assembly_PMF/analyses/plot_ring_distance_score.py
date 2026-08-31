#!/usr/bin/env python3
"""Ring-packing distance across every finished test, grouped by ring bead size.

WHAT IT MEASURES. The mean centre-to-centre distance between phenyl rings on different
molecules splits the 30 measured systems into two bands with no overlap. The split is
explained by the SIZE CLASS of the ring beads, and by nothing else:

    rings SC4/TC5/TC5, two Tiny beads   sigma(TC5,TC5) = 0.340 nm   5.68-5.73 A   n=17
    rings all S-size (SC4, SC3, SC5)    sigma(SC4,SC4) = 0.410 nm   6.04-6.07 A   n=13
                                        sigma(SC4,SC4) = 0.430 nm in Martini 2.1

⚑⚑ IT DOES NOT SCORE TRAINING. An earlier version of this figure called the same split
"trained versus untrained", which was WRONG. In this project's data the two groupings are
perfectly confounded: epsilon training never changes a bead type, so every trained set
carries stock Martini 3's SC4/TC5/TC5 rings, and every all-S-size system happens to be
untrained. The case that separates them is `run1_stock_SC4TC5-Q5` -- UNTRAINED stock
Martini 3, which sits at 5.73 A inside the "trained" band. The 0.31 A gap is the 17-21 %
smaller Tiny bead, not the fitted epsilons.

WHAT IT IS STILL GOOD FOR. It reads out the ring bead size assignment from a trajectory.
That is a real design variable -- the three published Martini 3 bead swaps change exactly
it -- so the figure ranks bead-size choices. It cannot rank epsilon sets.

⚠ It is a distance, not an energy, and it is PACKING rather than pi-stacking: Martini 3's
ring beads are uncharged and non-directional, so there is no aromatic quadrupole.
⚠ It does NOT predict architecture -- the parallel fraction's correlation with core water
is +0.022 over 19 systems.

Writes the cross-run figure to output/all_simulations_figures/, and a copy of the same
This is the ONE place the cross-run figure lives. Individual runs keep only their own
ring_stacking.json and ring_stacking.png.
"""
import json, glob, os, re, sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({"font.size":9,"axes.titlesize":9.5,"axes.labelsize":9,"legend.fontsize":8,
 "xtick.labelsize":8,"ytick.labelsize":7.6,"axes.spines.top":False,"axes.spines.right":False,
 "figure.dpi":200,"savefig.bbox":"tight","axes.grid":True,"grid.alpha":0.25,"grid.linewidth":0.5})

FORK = Path(__file__).resolve().parent.parent
RING_ATOMS = ("SC1", "SC2", "SC3")


def ring_beads(run: Path):
    """The three ring bead TYPES this system used, read from its own topology.

    Returned as a tuple, e.g. ("SC4","TC5","TC5"). None when no topology is on disk,
    which is the case for the externally-supplied runs; those are handled by name.
    """
    for cand in (run / "inputs" / "FF_cg.itp", run.parent / "inputs" / "FF_cg.itp",
                 run / "FF_cg.itp", run.parent / "FF_cg.itp"):
        if not cand.exists():
            continue
        m = re.search(r"\[ *atoms *\](.*?)\[ *bonds *\]", cand.read_text(), re.S)
        if not m:
            continue
        b = [l.split()[1] for l in m.group(1).splitlines()
             if len(l.split()) >= 5 and l.split()[4] in RING_ATOMS]
        if len(b) >= 3:
            return tuple(b[:3])
    return None


def has_tiny(run: Path, name: str):
    """True when the rings carry a Tiny (T-prefix) bead.

    Every externally-supplied row is Martini 2.1, whose FF sidechain is three SC4 beads,
    so a missing topology plus an M2.1 label is an all-S-size system.
    """
    b = ring_beads(run)
    if b is not None:
        return any(t.startswith("T") for t in b), "/".join(b)
    if name.startswith("M2.1-"):
        return False, "SC4/SC4/SC4"
    return None, "?"


def collect():
    """Every ring_stacking.json under output/, from two places.

    The per-run ones live at <run>/analysis/ring_stacking/. The externally-supplied
    EvalMARTINI3 runs are measured into output/all_simulations_figures/external_ring_stacking/
    and carry their molecule count in the label, because the same force field appears at
    1200 and 1600 molecules and at two durations and they must be told apart.
    """
    rows, seen = [], set()
    for f in glob.glob(str(FORK / "output/**/ring_stacking.json"), recursive=True):
        d = json.loads(Path(f).read_text())
        p = Path(f)
        if "external_ring_stacking" in f:
            name = d.get("label") or p.parent.name
            run = p.parent
        else:
            run = Path(f.split("/analysis/")[0])
            name = run.name
            if name == "test":
                name = run.parent.name
            # this project's own held-out tests are all 800 molecules; say so, so the
            # external rows' molecule counts are not the only ones labelled
            name = f"{name}  [800FF]"
        if name in seen:
            continue
        seen.add(name)
        tiny, beads = has_tiny(run, name)
        rows.append((name, d["mean_centroid_distance_A"], d["parallel_lt30_frac"], run,
                     tiny, beads))
    return sorted(rows, key=lambda r: r[1])


def main():
    rows = collect()
    if not rows:
        print("  no ring_stacking.json found"); return 1
    names = [r[0] for r in rows]; dist = np.array([r[1] for r in rows])
    tiny = [r[4] for r in rows]
    col = ["#C1443C" if t is True else ("#1B6CA8" if t is False else "0.62") for t in tiny]

    fig, ax = plt.subplots(figsize=(7.8, 0.30 * len(rows) + 1.7))
    y = np.arange(len(rows))
    ax.barh(y, dist, color=col, height=0.66)
    ax.set_yticks(y)
    ax.set_yticklabels([f"{n}   [{b}]" for n, _, _, _, _, b in rows], fontsize=7.0)
    ax.set_xlim(5.4, 6.2)
    ax.set_xlabel("mean inter-molecular ring centroid separation (Å)")

    T = dist[[t is True for t in tiny]]
    S = dist[[t is False for t in tiny]]
    subtitle = ""
    if len(T) and len(S):
        ax.axvline(0.5 * (T.max() + S.min()), color="0.35", ls="--", lw=1.2)
        subtitle = (f"two Tiny ring beads ≤ {T.max():.2f} Å   |   all-S-size rings ≥ {S.min():.2f} Å"
                    f"   |   gap {S.min()-T.max():.2f} Å, no overlap")
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color="#C1443C", label="rings SC4/TC5/TC5  (σ$_{TC5,TC5}$ = 0.340 nm)"),
                       Patch(color="#1B6CA8", label="rings all S-size  (σ = 0.410–0.430 nm)")],
              frameon=False, loc="lower right")
    ax.set_title("Ring packing distance is set by ring BEAD SIZE, not by ε training\n" + subtitle,
                 fontsize=9.5)

    # ONE canonical copy, in the cross-run figure folder. Each run keeps only its OWN
    # statistics (ring_stacking.json and its own ring_stacking.png); a cross-run comparison
    # does not belong inside a single run's analysis folder, where it goes stale the moment
    # another run finishes. 31 scattered duplicates were deleted 2026-08-28.
    out = FORK / "output/all_simulations_figures"; out.mkdir(parents=True, exist_ok=True)
    dest = out / "ring_distance_score.png"
    fig.savefig(dest); plt.close(fig)

    print(f"  {len(rows)} systems")
    if len(T) and len(S):
        print(f"    two Tiny ring beads  {T.min():.2f} - {T.max():.2f} A  (n={len(T)})")
        print(f"    all-S-size rings     {S.min():.2f} - {S.max():.2f} A  (n={len(S)})")
        print(f"    gap                  {S.min()-T.max():+.2f} A  -> {'NO OVERLAP' if S.min()>T.max() else 'OVERLAP'}")
        # the point that refutes the earlier 'trained vs untrained' reading
        for n, dv, _, _, t, b in rows:
            if t is True and n.startswith("run1_stock"):
                print(f"    ⚑ UNTRAINED stock Martini 3 sits at {dv:.2f} A, inside the Tiny band")
    print(f"  wrote {dest}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
