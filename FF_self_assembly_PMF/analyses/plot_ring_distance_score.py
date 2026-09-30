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

import nb_params_table_all_runs as drv

FORK = Path(__file__).resolve().parent.parent
PANEL = FORK / "output" / "sixff_panel_800mol"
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


def read_one(run_dir):
    """(mean ring centroid separation in A, parallel fraction) for one simulation."""
    f = run_dir / "analysis" / "ring_stacking" / "ring_stacking.json"
    if not f.exists():
        return None
    d = json.loads(f.read_text())
    return d["mean_centroid_distance_A"], d["parallel_lt30_frac"]


def collect():
    """One row per SYSTEM: trainings, the six-force-field panel, and the external runs.

    ⚑⚑ FIXED 2026-09-07, and the previous version was WRONG, not merely stale. It
    globbed output/**/ring_stacking.json and took the containing directory's name as
    the system name, mapping only the literal "test" back to its training. Once the
    seeded replicates existed, `test_seed1`, `test_seed2`, `test_seed3` and `test2`
    became system names in their own right, and because the loop skipped any name it
    had already seen, the figure kept exactly ONE arbitrary run for each of them --
    four rows labelled by a seed rather than by a force field, and every other run's
    replicates dropped in silence. The 2026-09-06 figure carries those four rows.

    A training is now one row: the mean over its three SEEDED held-out tests, with
    their spread. `test/` is excluded, as in every other cross-run figure, because
    its gen_seed is -1 and cannot be reproduced (drv.SEED_TESTS).
    """
    rows = []
    for run in drv.discover_runs()[0]:
        vals = [v for v in (read_one(t) for t in drv.seed_test_dirs(run)) if v is not None]
        if not vals:
            continue
        dist, dist_sd, n = drv.mean_sd([v[0] for v in vals])
        par, _, _ = drv.mean_sd([v[1] for v in vals])
        tiny, beads = has_tiny(run / drv.SEED_TESTS[0], run.name)
        rows.append((f"{run.name}  [800FF]", dist, par, run, tiny, beads, dist_sd, n))

    for d in sorted(PANEL.iterdir()):
        v = read_one(d) if d.is_dir() else None
        if v is None:
            continue
        tiny, beads = has_tiny(d, d.name)
        rows.append((f"{d.name}  [800FF]", v[0], v[1], d, tiny, beads, 0.0, 1))

    ext_root = FORK / "output/all_simulations_figures/external_ring_stacking"
    for f in sorted(ext_root.glob("**/ring_stacking.json")):
        d = json.loads(f.read_text())
        name = d.get("label") or f.parent.name
        tiny, beads = has_tiny(f.parent, name)
        rows.append((name, d["mean_centroid_distance_A"], d["parallel_lt30_frac"],
                     f.parent, tiny, beads, 0.0, 1))

    return sorted(rows, key=lambda r: r[1])


def main():
    rows = collect()
    if not rows:
        print("  no ring_stacking.json found"); return 1
    names = [r[0] for r in rows]; dist = np.array([r[1] for r in rows])
    dist_sd = np.array([r[6] for r in rows])
    tiny = [r[4] for r in rows]
    col = ["#C1443C" if t is True else ("#1B6CA8" if t is False else "0.62") for t in tiny]

    fig, ax = plt.subplots(figsize=(7.8, 0.30 * len(rows) + 1.7))
    y = np.arange(len(rows))
    ax.barh(y, dist, color=col, height=0.66, xerr=dist_sd,
            error_kw=dict(ecolor="0.25", capsize=2.0, elinewidth=0.9))
    ax.set_yticks(y)
    ax.set_yticklabels([f"{r[0]}   [{r[5]}]" for r in rows], fontsize=7.4)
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
    ax.set_title("Ring packing distance is set by ring BEAD SIZE, not by ε training\n"
             + subtitle + "\ntrained rows: mean over 3 seeded held-out tests, bar = spread",
                 fontsize=9.5)

    # ONE canonical copy, in the cross-run figure folder. Each run keeps only its OWN
    # statistics (ring_stacking.json and its own ring_stacking.png); a cross-run comparison
    # does not belong inside a single run's analysis folder, where it goes stale the moment
    # another run finishes. 31 scattered duplicates were deleted 2026-08-28.
    out = FORK / "output/all_simulations_figures"; out.mkdir(parents=True, exist_ok=True)
    dest = out / "ring_distance_score.png"
    fig.savefig(dest); plt.close(fig)

    n_sim = sum(r[7] for r in rows)
    print(f"  {len(rows)} systems from {n_sim} simulations "
          f"(trained rows are the mean over 3 seeded held-out tests)")
    if len(T) and len(S):
        print(f"    two Tiny ring beads  {T.min():.2f} - {T.max():.2f} A  (n={len(T)})")
        print(f"    all-S-size rings     {S.min():.2f} - {S.max():.2f} A  (n={len(S)})")
        print(f"    gap                  {S.min()-T.max():+.2f} A  -> {'NO OVERLAP' if S.min()>T.max() else 'OVERLAP'}")
        # the point that refutes the earlier 'trained vs untrained' reading
        for r in rows:
            n, dv, t = r[0], r[1], r[4]
            if t is True and n.startswith("run1_stock"):
                print(f"    ⚑ UNTRAINED stock Martini 3 sits at {dv:.2f} A, inside the Tiny band")
    print(f"  wrote {dest}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
