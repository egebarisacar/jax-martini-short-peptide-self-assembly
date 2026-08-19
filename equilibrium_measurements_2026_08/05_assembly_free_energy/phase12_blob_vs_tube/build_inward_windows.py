#!/usr/bin/env python3
"""
build_inward_windows.py -- companion to steer_inward.py. Extracts umbrella
windows from an INWARD (compressive) steer trajectory and writes them into
the SAME ff/windows/ directory the original outward windows already live in,
so they merge into one continuous window_list.txt for WHAM. Mirrors
run_detach_pmf.py's own "windows" stage logic exactly (same mdp, same k,
same production length convention), just reading steer_inward_pullx.xvg
instead of steer_pullx.xvg.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from run_detach_pmf import mdrun_cmd, stage_copy, run, write_mdp, centres  # noqa: F401


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ffdir", required=True)
    p.add_argument("--r-min", type=float, required=True)
    p.add_argument("--r-max", type=float, required=True)
    p.add_argument("--spacing", type=float, default=0.05)
    p.add_argument("--k", type=float, default=600.0)
    p.add_argument("--prod-steps", type=int, default=2_500_000, help="20 fs steps (2.5M = 50 ns)")
    p.add_argument("--pull-nstout", type=int, default=250)
    p.add_argument("--gmx", default="/home/go34rit/programs/gromacs-2025.3/bin/gmx_mpi")
    a = p.parse_args()

    ff = Path(a.ffdir).resolve()
    wp, wa = Path(ff / "pull_weights.txt").read_text().splitlines()[:2]
    meta = dict(l.split() for l in (ff / "meta.txt").read_text().splitlines())
    pbcatom = int(meta["pbcatom"]) if "pbcatom" in meta else None
    posres = "posres_k" in meta

    st = ff / "steer_inward"
    rows = [l.split() for l in (st / "steer_inward_pullx.xvg").read_text().splitlines()
            if not l.startswith(("#", "@"))]
    times = np.array([float(r[0]) for r in rows])
    dists = np.array([float(r[1]) for r in rows])
    print(f"[inward-windows] compressed range {dists.min():.3f}-{dists.max():.3f} nm", flush=True)

    wdir = ff / "windows"
    frames = wdir / "_frames"
    frames.mkdir(parents=True, exist_ok=True)
    names = []
    for c in centres(a.r_min, a.r_max, a.spacing):
        name = f"w{c:.2f}".replace(".", "p")
        wtarget = wdir / name
        if (wtarget / "umb.gro").exists():
            print(f"[inward-windows] {name} already has umb.gro, skipping", flush=True)
            names.append(name)
            continue
        names.append(name)
        i = int(np.argmin(np.abs(dists - c)))
        gro = frames / f"{name}.gro"
        if not gro.exists():
            run([a.gmx, "trjconv", "-s", st / "steer_inward.tpr", "-f", st / "steer_inward.xtc",
                 "-o", gro, "-dump", f"{times[i]:.3f}"],
                cwd=frames, log=frames / "trjconv.log", stdin="0\n")
        stage_copy(ff, wtarget)
        write_mdp(wtarget / "umb.mdp", a.prod_steps, wp, wa, c, 0.0, a.k, a.pull_nstout,
                  gen_vel=True, xtc=25000, pbcatom=pbcatom, posres=posres)
        run([a.gmx, "grompp", "-f", "umb.mdp", "-c", gro, "-p", "topol.top",
             "-n", "index.ndx", "-r", ff / "em.gro", "-o", "umb.tpr", "-maxwarn", "5"],
            cwd=wtarget, log=wtarget / "grompp.log")
        print(f"[inward-windows] window {c:.2f} <- t={times[i]:.0f} ps (actual {dists[i]:.3f})", flush=True)

    # Merge into the existing window_list.txt (union, sorted, de-duplicated).
    existing = set()
    wl = ff / "window_list.txt"
    if wl.exists():
        existing = set(wl.read_text().splitlines())
    all_windows = existing | {str(wdir / n) for n in names}
    wl.write_text("\n".join(sorted(all_windows)) + "\n")
    print(f"[inward-windows] window_list.txt now has {len(all_windows)} windows total", flush=True)


if __name__ == "__main__":
    main()
