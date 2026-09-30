#!/usr/bin/env python3
"""T3 hysteresis check for the 80-mer's near-well windows (plan_FF_PMF.md
sec29 item 1, important.md Q53.5/Q69): compares the forward bank's own
iter0 mean-force per window against the azimuthal-reverse bank's iter0,
restricted to r=2.70-3.30 nm (the only windows where the two banks differ).

Same convention as phase5c_drift_check.py: mean force at window r0 is
k_umb * (r0 - <r>), read from md_pullx.xvg. Standard error of the mean uses
the block-averaged approach (4 blocks) to account for pull-coordinate
autocorrelation, not a naive sqrt(n) on every raw sample.

Read-only: only reads md_pullx.xvg files already on disk, writes a JSON +
text report. Does not touch any protected script.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

NEAR_WELL_WINDOWS = ["w2p70", "w2p80", "w2p90", "w3p00", "w3p10", "w3p20", "w3p30"]
K_UMB = 600.0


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


def window_centre_from_name(name: str) -> float:
    return float(name.replace("w", "").replace("p", "."))


def block_mean_force(pullx_path: Path, r0: float, k_umb: float, n_blocks: int = 4):
    t, r = read_pullx(pullx_path)
    edges = np.linspace(t.min(), t.max(), n_blocks + 1)
    block_means = []
    for i in range(n_blocks):
        lo, hi = edges[i], edges[i + 1]
        mask = (t >= lo) & (t <= hi) if i == n_blocks - 1 else (t >= lo) & (t < hi)
        r_block = r[mask]
        if len(r_block) == 0:
            continue
        block_means.append(k_umb * (r0 - r_block.mean()))
    block_means = np.array(block_means)
    mean_force = block_means.mean()
    se = block_means.std(ddof=1) / np.sqrt(len(block_means)) if len(block_means) > 1 else float("nan")
    return mean_force, se, r.mean()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--forward-iter0", required=True, type=Path,
                     help="e.g. output/dimer_80mer/carved_droplet/dimer_80mer-9p-50iter-adagrad/ref_traj/iter0/FF80mer/303K "
                          "(formerly output/phase13f-.../)")
    ap.add_argument("--reverse-iter0", required=True, type=Path,
                     help="e.g. output/prework_and_smoke_test/phase16-80mer_t3reverse-.../ref_traj/iter0/FF80mer/303K")
    ap.add_argument("--k-umb", type=float, default=K_UMB)
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()

    results = []
    max_abs_z = 0.0
    for wname in NEAR_WELL_WINDOWS:
        r0 = window_centre_from_name(wname)
        fwd_pullx = args.forward_iter0 / wname / "md_pullx.xvg"
        rev_pullx = args.reverse_iter0 / wname / "md_pullx.xvg"
        if not fwd_pullx.exists() or not rev_pullx.exists():
            print(f"[hysteresis] skipping {wname}: missing pullx (fwd={fwd_pullx.exists()}, rev={rev_pullx.exists()})")
            continue
        f_fwd, se_fwd, rmean_fwd = block_mean_force(fwd_pullx, r0, args.k_umb)
        f_rev, se_rev, rmean_rev = block_mean_force(rev_pullx, r0, args.k_umb)
        se_diff = np.sqrt(se_fwd**2 + se_rev**2)
        z = (f_fwd - f_rev) / se_diff if se_diff > 0 else float("nan")
        max_abs_z = max(max_abs_z, abs(z)) if not np.isnan(z) else max_abs_z
        results.append({
            "window": wname, "r0": r0,
            "forward_mean_force_kJ_mol_nm": float(f_fwd), "forward_se": float(se_fwd), "forward_mean_r": float(rmean_fwd),
            "reverse_mean_force_kJ_mol_nm": float(f_rev), "reverse_se": float(se_rev), "reverse_mean_r": float(rmean_rev),
            "z": float(z),
        })
        print(f"{wname}: F_fwd={f_fwd:+.3f}+/-{se_fwd:.3f}, F_rev={f_rev:+.3f}+/-{se_rev:.3f}, z={z:+.2f}")

    verdict = "PASS (max|z| < 3)" if max_abs_z < 3.0 else "FAIL (max|z| >= 3)"
    print(f"\nmax|z| = {max_abs_z:.3f} -- {verdict}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({
        "windows": results, "max_abs_z": float(max_abs_z), "verdict": verdict,
        "pass_criterion": "max|z| < 3, same bar as phase5c_drift_check.py's T2 check",
    }, indent=2))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
