#!/usr/bin/env python3
"""Tube PMF restraint-strength sensitivity check (plan_FF_PMF.md sec20 Step 5,
sec29 item 2, important.md Q73): compares each window's mean pull-coordinate
position across k=500/1000(original)/2000 kJ/mol/nm^2, stock Martini 3 only.

Same block-averaging convention as phase5c_hysteresis_check_80mer.py. Reports
mean r (not mean force) as the primary comparison, since the question here is
"does the restrained profile move under a different spring", not hysteresis.

Read-only: only reads umb_pullx.xvg files already on disk.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

WINDOWS = ["w0p60", "w0p90", "w1p20", "w1p60", "w2p22"]
K_VALUES = [500, 1000, 2000]


def read_pullx(path: Path):
    t, x = [], []
    for line in path.read_text().splitlines():
        if line.startswith(("#", "@")):
            continue
        parts = line.split()
        if len(parts) >= 2:
            t.append(float(parts[0]))
            x.append(float(parts[1]))
    return np.array(t), np.array(x)


def block_stats(pullx_path: Path, n_blocks: int = 4):
    t, r = read_pullx(pullx_path)
    edges = np.linspace(t.min(), t.max(), n_blocks + 1)
    means = []
    for i in range(n_blocks):
        lo, hi = edges[i], edges[i + 1]
        mask = (t >= lo) & (t <= hi) if i == n_blocks - 1 else (t >= lo) & (t < hi)
        r_block = r[mask]
        if len(r_block):
            means.append(r_block.mean())
    means = np.array(means)
    se = means.std(ddof=1) / np.sqrt(len(means)) if len(means) > 1 else float("nan")
    return means.mean(), se


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--original-dir", type=Path,
                     default=Path("targets/ff_tube_303K/phase14_v3_valid/windows/stockm3"))
    ap.add_argument("--ksens-dir", type=Path,
                     default=Path("targets/ff_tube_303K/phase14_v3_valid/windows_ksens"))
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()

    results = []
    for wname in WINDOWS:
        row = {"window": wname}
        r0_line = (args.original_dir / wname / "umb.mdp").read_text()
        r0 = float([ln for ln in r0_line.splitlines() if "pull-coord1-init" in ln][0].split("=")[1].strip())
        row["r0"] = r0
        for k in K_VALUES:
            if k == 1000:
                pullx = args.original_dir / wname / "umb_pullx.xvg"
            else:
                pullx = args.ksens_dir / f"{wname}_k{k}" / "umb_pullx.xvg"
            mean_r, se = block_stats(pullx)
            row[f"mean_r_k{k}"] = float(mean_r)
            row[f"se_k{k}"] = float(se)
        for k in (500, 2000):
            se_pool = np.sqrt(row[f"se_k{k}"] ** 2 + row["se_k1000"] ** 2)
            row[f"z_k{k}_vs_k1000"] = float((row[f"mean_r_k{k}"] - row["mean_r_k1000"]) / se_pool) if se_pool > 0 else float("nan")
        results.append(row)
        print(f"{wname}: r0={r0:.3f}  k500={row['mean_r_k500']:.4f}+/-{row['se_k500']:.4f}  "
              f"k1000={row['mean_r_k1000']:.4f}+/-{row['se_k1000']:.4f}  "
              f"k2000={row['mean_r_k2000']:.4f}+/-{row['se_k2000']:.4f}  "
              f"z500={row['z_k500_vs_k1000']:+.2f}  z2000={row['z_k2000_vs_k1000']:+.2f}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"windows": results}, indent=2))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
