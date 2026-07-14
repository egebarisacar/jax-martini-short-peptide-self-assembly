#!/usr/bin/env python3
"""
make_xtc.py

Create a multi-frame XTC from a single-frame GRO by duplicating it N times.
Used to feed static synthetic-tube structures into the descriptor pipeline.

Usage:
    python make_xtc.py --gro <input.gro> --out <output.xtc> [--frames 10]
"""
import argparse
import numpy as np
import MDAnalysis as mda
from MDAnalysis.coordinates.XTC import XTCWriter

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gro", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--frames", type=int, default=10)
    args = parser.parse_args()

    u = mda.Universe(args.gro)
    atoms = u.select_atoms("all")
    print(f"  Loaded {len(atoms)} atoms from {args.gro}")

    with XTCWriter(args.out, n_atoms=len(atoms)) as w:
        for i in range(args.frames):
            u.trajectory.ts.time = float(i * 1000)  # fake time in ps
            u.trajectory.ts.frame = i
            w.write(atoms)
    print(f"  Written {args.frames} frames to {args.out}")

if __name__ == "__main__":
    main()
