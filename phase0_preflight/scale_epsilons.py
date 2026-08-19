#!/usr/bin/env python3
"""Write a copy of martini_v3.0.0.itp with the four grouped LJ-epsilon multipliers
applied.  Bead TYPES are untouched -- this is exactly the move the optimizer makes."""
import argparse, re, shutil
from pathlib import Path

AROM = {"SC4", "TC5"}
BACK = {"Q5"}
WATER = {"W", "SW", "TW"}


def multiplier(t1, t2, m):
    a, b = t1 in AROM, t2 in AROM
    ba, bb = t1 in BACK, t2 in BACK
    wa, wb = t1 in WATER, t2 in WATER
    if a and b:                      return m["aromatic_aromatic"]
    if (a and bb) or (ba and b):     return m["aromatic_backbone"]
    if (a and wb) or (wa and b):     return m["aromatic_water"]
    if (ba and wb) or (wa and bb):   return m["backbone_water"]
    return 1.0


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--src", required=True)
    p.add_argument("--dst", required=True)
    p.add_argument("--aa", type=float, default=1.0, help="aromatic_aromatic")
    p.add_argument("--ab", type=float, default=1.0, help="aromatic_backbone")
    p.add_argument("--aw", type=float, default=1.0, help="aromatic_water")
    p.add_argument("--bw", type=float, default=1.0, help="backbone_water")
    a = p.parse_args()
    m = {"aromatic_aromatic": a.aa, "aromatic_backbone": a.ab,
         "aromatic_water": a.aw, "backbone_water": a.bw}

    lines = Path(a.src).read_text().splitlines(keepends=True)
    out, inside, changed = [], False, 0
    for line in lines:
        s = line.strip()
        if s.startswith("["):
            inside = (s == "[ nonbond_params ]")
            out.append(line); continue
        tok = s.split()
        if inside and len(tok) == 5 and tok[2] == "1":
            f = multiplier(tok[0], tok[1], m)
            if f != 1.0:
                eps = float(tok[4]) * f
                out.append(f"{tok[0]:5s} {tok[1]:5s} {tok[2]:>2s} {float(tok[3]):.6f} {eps:.6f}\n")
                changed += 1
                continue
        out.append(line)
    Path(a.dst).write_text("".join(out))
    print(f"[scale] {a.dst}: {changed} epsilon entries rescaled "
          f"(aa={a.aa} ab={a.ab} aw={a.aw} bw={a.bw})")


if __name__ == "__main__":
    main()
