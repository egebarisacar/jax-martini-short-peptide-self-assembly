#!/usr/bin/env python3
"""Which trained epsilon multipliers correspond to a real Martini 3 bead assignment.

THE QUESTION. The optimizer multiplies each group's Lennard-Jones epsilon by a free
number. But a Martini model is not a free number: it is a choice of bead TYPE, and the
type fixes epsilon. So for each group, ask what multipliers are REACHABLE by changing the
bead assignment, and compare that ladder with what the runs actually trained.

WHERE THE LADDERS COME FROM. Read directly from the shipped martini_v3.0.0.itp, the same
file every simulation uses. Nothing is derived or assumed.

WHAT IT SHOWS. Two groups have ladders with ONE rung across the whole plausible family:
ring-ring self interaction is 2.350 kJ/mol for every Small apolar bead SC1-SC5 and 1.510
for every Tiny bead TC1-TC5. So no bead choice changes them, and a trained value there is
not expressible as a Martini model. Water-water is the same for a different reason: only
one water bead is instantiated in these topologies.

Usage: epsilon_reachability.py [--itp PATH] [--out DIR]
"""
import argparse, json, re, sys, glob, os, ast
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({"font.size":9,"axes.titlesize":9.5,"axes.labelsize":9,"legend.fontsize":8,
 "xtick.labelsize":8,"ytick.labelsize":8,"axes.spines.top":False,"axes.spines.right":False,
 "figure.dpi":200,"savefig.bbox":"tight","axes.grid":True,"grid.alpha":0.25,"grid.linewidth":0.5})

FORK = Path(__file__).resolve().parent.parent
DEFAULT_ITP = FORK.parent / "PMF_prework/unbiased_simulations/coarse_grained_water/martini_v3.0.0.itp"

# The stock diphenylalanine assignment, from FF_cg.itp: inner ring SC4, outer ring TC5,
# both backbone beads Q5, water W.
STOCK = {"S_ring": "SC4", "T_ring": "TC5", "backbone": "Q5", "water": "W"}
# Families a bead could plausibly be swapped to, at fixed bead SIZE (sigma is a size
# class in Martini 3 and is never trained -- 0 changes in 355 746 lines, important.md Q62).
FAMILY = {"S_ring": [f"SC{i}" for i in range(1, 7)],
          "T_ring": [f"TC{i}" for i in range(1, 7)],
          "backbone": [f"Q{i}" for i in range(1, 6)],
          "water": ["W"]}
# (group, left pool, right pool, same_particle_type)
#
# ⚑ same_particle_type matters and getting it wrong inflates the answer. For
# S_ring_S_ring the two partners are the inner ring of molecule A and the inner ring of
# molecule B -- the SAME bead in the same molecule type, so one assignment sets both and
# only the DIAGONAL (a, a) is reachable. Enumerating all (a, b) pairs would count
# SC1-with-SC3, which no single assignment can produce. The first version of this script
# did exactly that and reported five reachable rungs where there are two.
#
# backbone_backbone is different: the N-terminal and C-terminal backbone beads are
# distinct particles carrying +1 and -1, and Martini 3 ships Q5p/Q5n precisely so they can
# differ, so off-diagonal pairings ARE reachable there.
GROUPS = [("S_ring_S_ring", "S_ring", "S_ring", True),
          ("S_ring_T_ring", "S_ring", "T_ring", False),
          ("T_ring_T_ring", "T_ring", "T_ring", True),
          ("S_ring_backbone", "S_ring", "backbone", False),
          ("T_ring_backbone", "T_ring", "backbone", False),
          ("S_ring_water", "S_ring", "water", False),
          ("T_ring_water", "T_ring", "water", False),
          ("backbone_backbone", "backbone", "backbone", False),
          ("water_water", "water", "water", True)]


def read_eps(itp):
    eps = {}
    for line in open(itp):
        f = line.split()
        if len(f) >= 5 and f[2] == "1":
            try:
                eps[(f[0], f[1])] = float(f[4]); eps[(f[1], f[0])] = float(f[4])
            except ValueError:
                pass
    return eps


# ⚑ FIXED 2026-09-07. The glob below used to be output/*/*/log/group_scales.txt,
# which also matched output/prework_and_smoke_test/*: two-iteration smoke tests, an
# estimator check that trained nothing, a Levenberg-Marquardt gate test and a
# one-iteration diagnostic. Ten such directories were being folded into the
# "trained range" of this figure, and they changed its lower edge in 8 of the 13
# groups. The worst case was aromatic_aromatic, published as [1.0000, 1.4354] where
# the trainings-only range is [1.1324, 1.4354]: that 1.0000 belonged to
# phase5-dimer-estimator-check-stockM3, which is stock Martini 3 sitting at exactly
# 1.0 and had trained nothing at all. Only the two training folders are read now,
# which is the same rule nb_params_table_all_runs.discover_runs() applies.
# Discovery lives once, in nb_params_table_all_runs.training_dirs(), because the
# trainings moved one level deeper on 2026-09-11 into a folder per 80-molecule target
# shape and every cross-run generator must agree on where they are. See that function's
# own comment block.
sys.path.insert(0, str(Path(__file__).resolve().parent))
import nb_params_table_all_runs as drv

TRAINING_FAMILIES = drv.TRAINING_FAMILIES


def trained_multipliers():
    out = {}
    files = [str(d / "log" / "group_scales.txt") for d in drv.training_dirs()
             if (d / "log" / "group_scales.txt").exists()]
    if not files:
        raise FileNotFoundError(
            f"no log/group_scales.txt under output/{{{','.join(TRAINING_FAMILIES)}}}/*/")
    for f in files:
        run = Path(f).parent.parent.name
        try:
            blocks = re.findall(r"\{.*?\}", open(f).read(), re.S)
            d = ast.literal_eval(blocks[-1].replace("Array(", "").replace(", dtype=float64)", ""))
        except Exception:
            continue
        for g, v in d.items():
            out.setdefault(g, {"values": [], "runs": []})
            out[g]["values"].append(float(v))
            out[g]["runs"].append(run)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--itp", default=str(DEFAULT_ITP))
    ap.add_argument("--out", default=str(FORK / "output/all_simulations_figures"))
    cli = ap.parse_args(argv)
    eps = read_eps(cli.itp)
    trained = trained_multipliers()
    n_runs = len({r for vs in trained.values() for r in vs["runs"]})
    print(f"trained ranges read from {n_runs} training run(s) under "
          f"output/{{{','.join(TRAINING_FAMILIES)}}}/ -- smoke tests and estimator "
          f"checks are NOT included")

    rows, summary = [], {}
    for gname, la, lb, same in GROUPS:
        base = eps.get((STOCK[la], STOCK[lb]))
        if base is None:
            continue
        if same:
            pairs = [(a, a) for a in FAMILY[la]]
        else:
            pairs = [(a, b) for a in FAMILY[la] for b in FAMILY[lb]]
        reach = sorted({round(eps[(a, b)] / base, 4) for a, b in pairs if (a, b) in eps})
        vals = trained.get(gname, {}).get("values", [])
        runs = trained.get(gname, {}).get("runs", [])
        rows.append((gname, base, reach, vals))
        summary[gname] = {"stock_epsilon_kJ": base, "reachable_multipliers": reach,
                          "n_distinct": len(reach),
                          "n_runs": len(vals),
                          "trained_range": [min(vals), max(vals)] if vals else None,
                          "trained_range_runs": ([runs[vals.index(min(vals))],
                                                  runs[vals.index(max(vals))]]
                                                 if vals else None)}
    Path(cli.out).mkdir(parents=True, exist_ok=True)
    (Path(cli.out) / "epsilon_reachability.json").write_text(json.dumps(summary, indent=2) + "\n")

    fig, ax = plt.subplots(figsize=(8.0, 4.6))
    y = np.arange(len(rows))[::-1]
    for yi, (gname, base, reach, tr) in zip(y, rows):
        frozen = len(reach) <= 2
        ax.plot(reach, [yi] * len(reach), "|", ms=15, mew=2.2,
                color="0.55" if frozen else "#1B6CA8")
        if tr:
            ax.plot(tr, [yi] * len(tr), "o", ms=4.5, alpha=0.75,
                    color="#C1443C", markeredgecolor="white", markeredgewidth=0.4)
        if frozen:
            ax.text(1.42, yi, f"only {len(reach)} rung(s) reachable", fontsize=7.4,
                    color="0.35", va="center")
    ax.axvline(1.0, color="0.3", ls="--", lw=1.0)
    ax.set_yticks(y); ax.set_yticklabels([r[0] for r in rows], fontsize=8)
    ax.set_xlabel("Lennard-Jones ε multiplier relative to the stock diphenylalanine assignment")
    ax.set_xlim(0.6, 2.4)
    from matplotlib.lines import Line2D
    ax.legend(handles=[Line2D([], [], marker="|", ls="", color="#1B6CA8", ms=12, mew=2.2,
                              label="reachable by a bead swap"),
                       Line2D([], [], marker="|", ls="", color="0.55", ms=12, mew=2.2,
                              label="two rungs or fewer: barely movable"),
                       Line2D([], [], marker="o", ls="", color="#C1443C",
                              label="values actually trained")],
              frameon=False, loc="upper right", fontsize=7.5)
    ax.set_title("What a Martini 3 bead assignment can express, against what was trained",
                 fontsize=9.5)
    fig.savefig(Path(cli.out) / "epsilon_reachability.png"); plt.close(fig)

    print(f"  {'group':20s}{'stock ε':>9s}{'rungs':>7s}  reachable multipliers")
    print("  " + "-" * 78)
    for gname, base, reach, tr in rows:
        flag = "   <-- barely movable" if len(reach) <= 2 else ""
        print(f"  {gname:20s}{base:9.3f}{len(reach):7d}  "
              f"{', '.join(f'{v:.3f}' for v in reach)}{flag}")
    print(f"\n  wrote {Path(cli.out)/'epsilon_reachability.png'} and .json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
