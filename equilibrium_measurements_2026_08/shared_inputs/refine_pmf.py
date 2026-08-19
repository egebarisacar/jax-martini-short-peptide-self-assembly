#!/usr/bin/env python3
"""
refine_pmf.py -- post-process a gmx wham profile properly.

The first pass referenced each PMF to "the last 0.3 nm" and took the global
argmin.  Both are wrong for a distance coordinate, in ways the raw numbers made
obvious:

  * gmx wham's outermost bin is an edge artifact -- it sat 1-2 kJ/mol below the
    genuinely flat region in three of the four profiles -- so an unguarded argmin
    lands there and reports a "well" at the edge of the range.
  * G(r) as WHAM reports it is the free energy along the SCALAR coordinate, so it
    contains the -2kT ln r volume term and decreases monotonically at large r
    even for two non-interacting particles.  Its argmin is meaningless.  The
    quantity with a physical minimum is w(r) = G(r) + 2kT ln r.

This script therefore takes an explicit flat reference window and an explicit
trusted range, trims edge bins, and reports the minimum only inside that range.
Where the minimum sits at the inner edge of the trusted range, it says so and
reports the value as a lower bound rather than pretending the well was bracketed.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

KB = 0.008314462618


def read_xvg(path):
    xs, ys, extra = [], [], []
    for line in Path(path).read_text().splitlines():
        if line.startswith(("#", "@")):
            continue
        p = line.split()
        if len(p) >= 2:
            xs.append(float(p[0])); ys.append(float(p[1]))
            extra.append([float(v) for v in p[2:]])
    return np.array(xs), np.array(ys), extra


def refine(wham_dir: Path, label: str, ref_lo: float, ref_hi: float,
           trust_lo: float, trust_hi: float, temperature: float, trim: int):
    r, g, _ = read_xvg(wham_dir / f"profile_{label}.xvg")
    err = None
    bs = wham_dir / f"bsprofile_{label}.xvg"
    if bs.exists():
        _, _, ex = read_xvg(bs)
        if ex and len(ex[0]) >= 1:
            err = np.array([e[0] for e in ex])

    ok = np.isfinite(g)
    if trim:
        ok[:trim] = False
        ok[-trim:] = False
    kT = KB * temperature

    ref = ok & (r >= ref_lo) & (r <= ref_hi)
    if ref.sum() < 5:
        raise SystemExit(f"{label}: reference window {ref_lo}-{ref_hi} nm has only {ref.sum()} bins")

    G = g - g[ref].mean()
    w = G + 2.0 * kT * np.log(r)
    w = w - w[ref].mean()

    trust = ok & (r >= trust_lo) & (r <= trust_hi)
    i = int(np.argmin(np.where(trust, w, np.inf)))
    r_in = r[trust].min()
    at_inner_edge = bool(abs(r[i] - r_in) < 1e-9)

    res = {
        "label": label,
        "reference_window_nm": [ref_lo, ref_hi],
        "reference_flatness_kJ": float(np.std(w[ref])),
        "trusted_range_nm": [float(r[trust].min()), float(r[trust].max())],
        "edge_bins_trimmed": trim,
        "kT_kJ_per_mol": kT,
        "w_min_r_nm": float(r[i]),
        "w_min_depth_kJ_per_mol": float(-w[i]),
        "w_min_depth_kT": float(-w[i] / kT),
        "w_min_err_kJ_per_mol": float(err[i]) if err is not None else None,
        "G_at_w_min_kJ_per_mol": float(-G[i]),
        "minimum_at_inner_edge": at_inner_edge,
        "note": ("minimum sits at the inner edge of the trusted range, so the depth is a LOWER "
                 "BOUND -- the well bottom was not bracketed" if at_inner_edge else
                 "minimum is bracketed inside the trusted range"),
    }
    np.savez_compressed(wham_dir / f"pmf_{label}.npz", r=r, w_raw=G, w_jac=w,
                        err=err if err is not None else np.zeros_like(r),
                        trusted=trust.astype(int))
    (wham_dir / f"pmf_{label}.json").write_text(json.dumps(res, indent=2) + "\n")
    return res


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dir", required=True)
    p.add_argument("--labels", required=True)
    p.add_argument("--ref-lo", type=float, required=True)
    p.add_argument("--ref-hi", type=float, required=True)
    p.add_argument("--trust-lo", type=float, required=True)
    p.add_argument("--trust-hi", type=float, required=True)
    p.add_argument("--trim", type=int, default=5)
    p.add_argument("--temperature", type=float, default=303.0)
    a = p.parse_args()

    d = Path(a.dir).resolve()
    out = []
    for lab in a.labels.split(","):
        res = refine(d, lab, a.ref_lo, a.ref_hi, a.trust_lo, a.trust_hi, a.temperature, a.trim)
        out.append(res)
        e = f" +/- {res['w_min_err_kJ_per_mol']:.2f}" if res["w_min_err_kJ_per_mol"] else ""
        print(f"{lab:<10} w(r) min {res['w_min_depth_kJ_per_mol']:6.2f}{e} kJ/mol "
              f"({res['w_min_depth_kT']:5.2f} kT) at r = {res['w_min_r_nm']:.3f} nm | "
              f"G(r) there {res['G_at_w_min_kJ_per_mol']:6.2f} kJ/mol | "
              f"ref flatness {res['reference_flatness_kJ']:.3f} kJ/mol"
              + ("  [INNER EDGE -- lower bound]" if res["minimum_at_inner_edge"] else ""))
    if len(out) == 2:
        dd = out[0]["w_min_depth_kJ_per_mol"] - out[1]["w_min_depth_kJ_per_mol"]
        print(f"\nDelta-Delta G = {dd:+.2f} kJ/mol ({dd/out[0]['kT_kJ_per_mol']:+.2f} kT), "
              f"{out[0]['label']} minus {out[1]['label']}")


if __name__ == "__main__":
    main()
