#!/usr/bin/env python3
"""
analyse_pmf.py -- WHAM analysis of a set of umbrella windows.

Runs `gmx wham` with Bayesian bootstrap error bars, then reports BOTH

    W(r)                     the raw potential of mean force, and
    W(r) + 2 kT ln r         the association free energy,

because for a distance coordinate in three dimensions the accessible volume
grows as r^2 and that entropic term is otherwise folded into the well depth,
which makes the number incomparable with any other calculation (including the
all-atom reference).  Which curve a depth is quoted from is always stated.

Also emits the per-window histograms so overlap can be checked by eye rather
than assumed, and a per-window sampled-mean-vs-target table, which is the
cheapest way to spot a window that never reached its centre.
"""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

import numpy as np

KB = 0.008314462618  # kJ/mol/K


def read_xvg(path: Path):
    xs, ys = [], []
    extra = []
    for line in Path(path).read_text().splitlines():
        if line.startswith(("#", "@")):
            continue
        parts = line.split()
        if len(parts) >= 2:
            xs.append(float(parts[0]))
            ys.append(float(parts[1]))
            extra.append([float(v) for v in parts[2:]])
    return np.array(xs), np.array(ys), extra


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--windows", required=True, help="file with one window dir per line")
    p.add_argument("--deffnm", default="umb")
    p.add_argument("--label", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--begin-ps", type=float, default=20000.0, help="discard before this time")
    p.add_argument("--temperature", type=float, default=303.0)
    p.add_argument("--bootstrap", type=int, default=200)
    p.add_argument("--gmx", default="/home/go34rit/programs/gromacs-2025.3/bin/gmx_mpi")
    a = p.parse_args()

    out = Path(a.out_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    dirs = [Path(l.strip()) for l in Path(a.windows).read_text().splitlines() if l.strip()]

    tprs, pullfs, sampled = [], [], []
    for d in dirs:
        tpr = d / f"{a.deffnm}.tpr"
        pf = d / f"{a.deffnm}_pullf.xvg"
        px = d / f"{a.deffnm}_pullx.xvg"
        if not (tpr.exists() and pf.exists() and px.exists()):
            print(f"[wham] skipping incomplete window {d}", flush=True)
            continue
        tprs.append(str(tpr)); pullfs.append(str(pf))
        t, x, _ = read_xvg(px)
        m = t >= a.begin_ps
        if m.sum() > 0:
            target = float(d.name.replace("w", "").replace("p", "."))
            sampled.append({"window": d.name, "target_nm": target,
                            "mean_nm": float(x[m].mean()), "std_nm": float(x[m].std()),
                            "n_samples": int(m.sum()),
                            "offset_nm": float(x[m].mean()) - target})
    if not tprs:
        raise SystemExit("[wham] no complete windows found")

    (out / f"tpr_{a.label}.dat").write_text("\n".join(tprs) + "\n")
    (out / f"pullf_{a.label}.dat").write_text("\n".join(pullfs) + "\n")

    cmd = [a.gmx, "wham", "-it", f"tpr_{a.label}.dat", "-if", f"pullf_{a.label}.dat",
           "-o", f"profile_{a.label}.xvg", "-hist", f"histo_{a.label}.xvg",
           "-unit", "kJ", "-b", str(a.begin_ps), "-temp", str(a.temperature),
           "-nBootstrap", str(a.bootstrap), "-bs-method", "b-hist",
           "-bsres", f"bsprofile_{a.label}.xvg", "-bsprof", f"bsprofs_{a.label}.xvg"]
    print("+ " + " ".join(cmd), flush=True)
    with open(out / f"wham_{a.label}.log", "wb") as fh:
        rc = subprocess.run(cmd, cwd=out, stdout=fh, stderr=subprocess.STDOUT).returncode
    if rc != 0:
        raise SystemExit(f"[wham] gmx wham failed (rc={rc}); see {out}/wham_{a.label}.log")

    r, w, _ = read_xvg(out / f"profile_{a.label}.xvg")
    err = None
    bs = out / f"bsprofile_{a.label}.xvg"
    if bs.exists():
        rb, wb, extra = read_xvg(bs)
        if extra and len(extra[0]) >= 1:
            err = np.array([e[0] for e in extra])

    kT = KB * a.temperature
    # Reference the raw PMF to its flat tail, then add the Jacobian term.
    tail = r >= (r.max() - 0.3)
    w_ref = w - w[tail].mean()
    w_jac = w_ref + 2.0 * kT * np.log(r)
    w_jac = w_jac - w_jac[tail].mean()

    i_raw = int(np.argmin(w_ref))
    i_jac = int(np.argmin(w_jac))
    res = {
        "label": a.label,
        "n_windows": len(tprs),
        "begin_ps": a.begin_ps,
        "temperature_K": a.temperature,
        "kT_kJ_per_mol": kT,
        "raw_pmf": {"r_min_nm": float(r[i_raw]), "depth_kJ_per_mol": float(-w_ref[i_raw]),
                    "depth_kT": float(-w_ref[i_raw] / kT),
                    "err_kJ_per_mol": float(err[i_raw]) if err is not None else None},
        "jacobian_corrected": {"r_min_nm": float(r[i_jac]), "depth_kJ_per_mol": float(-w_jac[i_jac]),
                               "depth_kT": float(-w_jac[i_jac] / kT)},
        "window_sampling": sampled,
        "max_window_offset_nm": max(abs(s["offset_nm"]) for s in sampled),
    }
    np.savez_compressed(out / f"pmf_{a.label}.npz", r=r, w_raw=w_ref, w_jac=w_jac,
                        err=err if err is not None else np.zeros_like(r))
    (out / f"pmf_{a.label}.json").write_text(json.dumps(res, indent=2) + "\n")
    print(json.dumps({k: v for k, v in res.items() if k != "window_sampling"}, indent=2))
    print(f"[wham] wrote {out}/pmf_{a.label}.json")


if __name__ == "__main__":
    main()
