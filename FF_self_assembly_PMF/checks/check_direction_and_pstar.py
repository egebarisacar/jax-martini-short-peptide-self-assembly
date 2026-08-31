#!/usr/bin/env python3
"""WHICH WAY does each epsilon multiplier move, and what does the dimer curve
say about the published bead swaps? (important.md Q88, Q95;
reports/parameter_weighting.pdf Sections 14 and 16.)

Two questions, both answered from files already on disk, no new simulation:

  1. THE DIRECTION CENSUS. Across every finished training run, does each group
     end above or below where it started? The answer turns out not to depend on
     the run, the parameter count, the observable set or the update rule, which
     is what makes it a statement about the physics rather than about any one
     campaign.

     ⚑ Two traps this handles that a naive census does not.
     (a) `--freeze-groups` is written in LUMPED names even for a run in the
         SPLIT scheme, so `aromatic_water` in that field means BOTH
         `S_ring_water` and `T_ring_water` were frozen. Reading the field
         literally reports two groups as "did not move" when they were never
         allowed to. The name must ALSO be kept as itself, because a lumped run
         freezes the group under exactly that name and has no children.
     (b) A run with fewer than two logged blocks has no direction at all and is
         excluded rather than counted as flat.

  2. THE BEAD SWAPS ON THE SAME CURVE. The three published sets in this
     project's 800-molecule panel now have dimer potentials of mean force of
     their own, measured under protocol P* by the `pstar-*` runs, three replicas
     each. Stock Martini 3 needs no dedicated run: every training run's OWN
     iteration 0 is a stock-Martini-3 build at that same protocol, so the
     baseline here is the mean over all of them.

Usage:
    python checks/check_direction_and_pstar.py
    python checks/check_direction_and_pstar.py --json out.json
"""
import argparse
import ast
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

FORK = Path(__file__).resolve().parent.parent
OUT = FORK / "output"

# A freeze entry written in lumped names covers these split children.
FREEZE_CHILDREN = {
    "aromatic_aromatic": ["S_ring_S_ring", "S_ring_T_ring", "T_ring_T_ring"],
    "aromatic_backbone": ["S_ring_backbone", "T_ring_backbone"],
    "aromatic_water": ["S_ring_water", "T_ring_water"],
    "backbone_water": ["backbone_water"],
    "backbone_backbone": ["backbone_backbone"],
    "water_water": ["water_water"],
}
PEPTIDE_PEPTIDE = {"aromatic_aromatic", "aromatic_backbone", "backbone_backbone",
                   "S_ring_S_ring", "S_ring_T_ring", "T_ring_T_ring",
                   "S_ring_backbone", "T_ring_backbone"}
PEPTIDE_WATER = {"aromatic_water", "backbone_water", "S_ring_water", "T_ring_water"}

PSTAR_SETS = {
    "SC4/SC4-Q4": ["pstar-sc4sc4q4-rep1", "pstar-sc4sc4q4-rep2", "pstar-sc4sc4q4-rep3"],
    "SC3/SC3-Q3": ["pstar-sc3sc3q3-rep1", "pstar-sc3sc3q3-rep2", "pstar-sc3sc3q3-rep3"],
    "SC4/SC5-Q4": ["pstar-sc4sc5q4-rep1", "pstar-sc4sc5q4-rep2", "pstar-sc4sc5q4-rep3"],
}
# The umbrella protocol a stock-Martini-3 iteration 0 has to match to count as a
# P* build. Written out rather than inherited so a changed default cannot widen
# the baseline silently.
PSTAR_PROTOCOL = {"n_eq_steps_per_sim": "100000", "n_steps_per_sim": "1000000",
                  "sample_every": "1000", "r_min": "0.3", "r_max": "1.8",
                  "window_spacing": "0.05", "umbrella_k": "1000.0"}
STOCK_TARGETS = {"targets/ff_dimer_303K", "targets/phase8"}


def params_of(run):
    path = run / "log" / "params.txt"
    if not path.exists():
        return {}
    out = {}
    for line in path.read_text().splitlines():
        if ": " in line:
            key, value = line.split(": ", 1)
            out[key.strip()] = value.strip()
    return out


def scale_blocks(run):
    """Every `Iteration n:` block of log/group_scales.txt, as a dict. The block
    is a pretty-printed dict spread over several lines, so it is accumulated
    until the closing brace rather than parsed line by line."""
    path = run / "log" / "group_scales.txt"
    if not path.exists():
        return []
    out, buf = [], None
    for line in path.read_text().splitlines():
        if line.startswith("Iteration"):
            buf = ""
            continue
        if buf is None:
            continue
        buf += line
        if buf.strip().endswith("}"):
            out.append(ast.literal_eval(buf.strip()))
            buf = None
    return out


def iteration_zero(run, filename, system="FFdimer"):
    path = run / "log" / filename
    if not path.exists():
        return None
    lines = path.read_text().splitlines()
    for i, line in enumerate(lines):
        if line.strip() != "Iteration 0:":
            continue
        for follow in lines[i + 1:]:
            if follow.startswith("Iteration"):
                break
            if system in follow:
                return float(follow.split()[-1])
    return None


def direction_census():
    tally = defaultdict(lambda: {"up": 0, "down": 0, "flat": 0, "frozen": 0})
    used = []
    for run in sorted(p for p in OUT.iterdir() if p.is_dir()):
        blocks = scale_blocks(run)
        if len(blocks) < 2:
            continue
        cfg = params_of(run)
        frozen = set()
        for name in (x for x in cfg.get("freeze_groups", "").split(",") if x):
            # The name itself AND its split children. Both are needed: a lumped
            # run freezes `aromatic_water` under that very name, a split run
            # freezes the two ring-to-water groups under it. Mapping only to the
            # children reported five lumped runs as "did not move" when the
            # group was frozen -- caught by an unexplained flat in the census.
            frozen.add(name)
            frozen.update(FREEZE_CHILDREN.get(name, []))
        used.append(run.name)
        first, last = blocks[0], blocks[-1]
        for group in sorted(first):
            if group in frozen:
                tally[group]["frozen"] += 1
                continue
            delta = last[group] - first[group]
            key = "up" if delta > 1e-9 else ("down" if delta < -1e-9 else "flat")
            tally[group][key] += 1
    return {g: dict(v) for g, v in sorted(tally.items())}, used


def pstar_table():
    def summarise(dirs):
        got = {}
        for key, fname in (("depth", "pmf_depth.txt"), ("b22", "b22.txt")):
            vals = [iteration_zero(d, fname) for d in dirs]
            vals = [v for v in vals if v is not None]
            if vals:
                arr = np.asarray(vals, dtype=float)
                got[key] = {"mean": float(arr.mean()),
                            "sd": float(arr.std(ddof=1)) if len(arr) > 1 else None,
                            "n": len(arr), "values": [float(v) for v in arr]}
        return got

    out = {}
    for label, names in PSTAR_SETS.items():
        dirs = [OUT / n for n in names if (OUT / n).is_dir()]
        if dirs:
            out[label] = summarise(dirs)

    stock = []
    for run in sorted(p for p in OUT.iterdir() if p.is_dir()):
        cfg = params_of(run)
        if not cfg:
            continue
        if any(v != "1.0" for k, v in cfg.items()
               if k.startswith("initial_") and k.endswith("_scale")):
            continue
        if any(cfg.get(k) != v for k, v in PSTAR_PROTOCOL.items()):
            continue
        if cfg.get("targets_dir") not in STOCK_TARGETS:
            continue
        if iteration_zero(run, "pmf_depth.txt") is None:
            continue
        stock.append(run)
    if stock:
        out["stock Martini 3"] = summarise(stock)
        out["stock Martini 3"]["runs"] = [d.name for d in stock]
    return out


def last_logged(run, filename, system="FFdimer"):
    path = run / "log" / filename
    if not path.exists():
        return None
    lines = [l for l in path.read_text().splitlines() if system in l]
    return float(lines[-1].split()[-1]) if lines else None


def trained_landing_points():
    """Each training run's own LAST logged dimer well depth and B22, so the
    figure can put the bead swaps and the trained sets on one axis. A run counts
    as training only if it moved at least one group; the P* measurement runs and
    the one-iteration diagnostics are excluded by that test alone."""
    out = {}
    for run in sorted(p for p in OUT.iterdir() if p.is_dir()):
        blocks = scale_blocks(run)
        if len(blocks) < 2:
            continue
        if all(abs(blocks[-1][g] - blocks[0][g]) < 1e-9 for g in blocks[0]):
            continue
        depth = last_logged(run, "pmf_depth.txt")
        b22 = last_logged(run, "b22.txt")
        if depth is None:
            continue
        out[run.name] = {"depth": depth, "b22": b22, "iterations": len(blocks)}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", type=Path)
    args = ap.parse_args()

    tally, used = direction_census()
    pstar = pstar_table()
    trained = trained_landing_points()

    print(f"DIRECTION CENSUS over {len(used)} run(s) with at least two logged blocks\n")
    print(f"{'group':22s} {'up':>4s} {'down':>5s} {'flat':>5s} {'frozen':>7s}")
    for group, t in tally.items():
        print(f"{group:22s} {t['up']:4d} {t['down']:5d} {t['flat']:5d} {t['frozen']:7d}")

    def bucket(names):
        return (sum(tally[g]["up"] for g in names if g in tally),
                sum(tally[g]["down"] for g in names if g in tally))
    pp, pw = bucket(PEPTIDE_PEPTIDE), bucket(PEPTIDE_WATER)
    ww = bucket({"water_water"})
    moved = sum(t["up"] + t["down"] for t in tally.values())
    print(f"\npeptide-peptide : up {pp[0]:3d}  down {pp[1]:3d}")
    print(f"peptide-water   : up {pw[0]:3d}  down {pw[1]:3d}")
    print(f"water-water     : up {ww[0]:3d}  down {ww[1]:3d}")
    print(f"moved instances : {moved}   exceptions to the split: "
          f"{pp[1] + pw[0]}")

    print("\nDIMER POTENTIAL OF MEAN FORCE AT PROTOCOL P*")
    print(f"{'force field':20s} {'depth (kJ/mol)':>22s} {'B22 (nm^3)':>22s}")
    for label, got in pstar.items():
        d, b = got.get("depth"), got.get("b22")
        ds = f"{d['mean']:+.3f} +/- {d['sd']:.3f} (n={d['n']})" if d and d["sd"] is not None else "--"
        bs = f"{b['mean']:+.3f} +/- {b['sd']:.3f} (n={b['n']})" if b and b["sd"] is not None else "--"
        print(f"{label:20s} {ds:>22s} {bs:>22s}")

    print(f"\nTRAINED LANDING POINTS ({len(trained)} run(s) that moved at least one group)")
    for name, got in trained.items():
        b = "     --" if got["b22"] is None else f"{got['b22']:+7.3f}"
        print(f"  {name:46s} depth {got['depth']:+7.3f}  B22 {b}")

    if args.json:
        args.json.write_text(json.dumps(
            {"direction": {"tally": tally, "runs": used,
                           "peptide_peptide": {"up": pp[0], "down": pp[1]},
                           "peptide_water": {"up": pw[0], "down": pw[1]},
                           "water_water": {"up": ww[0], "down": ww[1]},
                           "moved": moved},
             "pstar": pstar, "trained": trained}, indent=1))
        print(f"\nwrote {args.json}")


if __name__ == "__main__":
    main()
