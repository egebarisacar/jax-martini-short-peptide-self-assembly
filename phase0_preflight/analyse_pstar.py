#!/usr/bin/env python3
"""Analyse the protocol-P* umbrella runs with the SAME estimator the new fork will use.

For each force field directory under pstar/:
  read every window's umb_pullx.xvg, discard the first EQ_NS, take the mean and
  variance of the pull coordinate, run umbrella integration on a fixed grid,
  add the +2kT ln r Jacobian, reference to the flat plateau, and report the well
  depth inside the fit range.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PSTAR = HERE / "pstar"

KB = 0.008314462618
TEMP = 303.0
KT = KB * TEMP
K_UMB = 1000.0
EQ_NS = 2.0
FIT_LO, FIT_HI = 0.45, 1.45
PLATEAU_LO, PLATEAU_HI = 1.50, 1.75
GRID = np.round(np.arange(0.35, 1.8001, 0.025), 4)


def read_pullx(path, eq_ps):
    t, x = [], []
    for line in Path(path).read_text().splitlines():
        if line.startswith(("#", "@")):
            continue
        p = line.split()
        if len(p) >= 2:
            t.append(float(p[0])); x.append(float(p[1]))
    t = np.asarray(t); x = np.asarray(x)
    m = t >= eq_ps
    return x[m]


def umbrella_integration(mu, var, n_k, centres, grid, k_umb=K_UMB, kT=KT):
    var = np.maximum(var, (0.2 * np.sqrt(kT / k_umb)) ** 2)
    dr = grid[None, :] - mu[:, None]
    local = dr / (var[:, None] / kT) - k_umb * (grid[None, :] - centres[:, None])
    p = (n_k[:, None] / np.sqrt(2 * np.pi * var[:, None])
         * np.exp(-dr ** 2 / (2 * var[:, None])))
    w = p / np.maximum(p.sum(axis=0, keepdims=True), 1e-300)
    dAdr = (w * local).sum(axis=0)
    A = np.concatenate([[0.0], np.cumsum(0.5 * (dAdr[1:] + dAdr[:-1]) * np.diff(grid))])
    wr = A + 2.0 * kT * np.log(grid)
    ref = (grid >= PLATEAU_LO) & (grid <= PLATEAU_HI)
    return wr - wr[ref].mean()


def block_err(x, nb=5):
    n = len(x) // nb
    if n < 2:
        return float(np.std(x, ddof=1) / max(np.sqrt(len(x)), 1))
    m = np.array([x[i * n:(i + 1) * n].mean() for i in range(nb)])
    return float(np.std(m, ddof=1) / np.sqrt(nb))


def analyse(ffdir: Path):
    wins = sorted(p for p in (ffdir / "windows").glob("w*p*") if p.is_dir())
    mu, var, nk, cen, mu_err = [], [], [], [], []
    for w in wins:
        f = w / "umb_pullx.xvg"
        if not f.exists():
            continue
        x = read_pullx(f, EQ_NS * 1000.0)
        if len(x) < 50:
            continue
        mu.append(x.mean()); var.append(x.var(ddof=1)); nk.append(len(x))
        cen.append(float(w.name[1:].replace("p", ".")))
        mu_err.append(block_err(x))
    if not mu:
        return None
    mu = np.array(mu); var = np.array(var); nk = np.array(nk, float)
    cen = np.array(cen); mu_err = np.array(mu_err)

    w = umbrella_integration(mu, var, nk, cen, GRID)
    fit = (GRID >= FIT_LO) & (GRID <= FIT_HI)
    depth = float(-w[fit].min()); pos = float(GRID[fit][np.argmin(w[fit])])
    ref = (GRID >= PLATEAU_LO) & (GRID <= PLATEAU_HI)
    rough = float(np.std(w[ref]))

    # error on the depth: propagate the block error of each window mean through
    # the mean force k*(r0-mu), 200 resamples
    rng = np.random.default_rng(0)
    ds = []
    for _ in range(200):
        m2 = mu + rng.normal(0, mu_err)
        w2 = umbrella_integration(m2, var, nk, cen, GRID)
        ds.append(-w2[fit].min())
    err = float(np.std(ds, ddof=1))

    return dict(label=ffdir.name, n_windows=int(len(mu)),
                frames_per_window=int(np.median(nk)),
                grid=GRID.tolist(), w=w.tolist(),
                centres=cen.tolist(), mu=mu.tolist(), var=var.tolist(),
                depth=depth, depth_err=err, pos=pos, plateau_roughness=rough,
                noise_floor=float(max(2 * err, 3 * rough, KT)),
                bound=bool(depth > max(2 * err, 3 * rough, KT)))


def main():
    out = {}
    for lbl in ("m21E", "routeA", "stock"):
        d = PSTAR / lbl
        if not d.is_dir():
            continue
        r = analyse(d)
        if r is None:
            print(f"  {lbl}: no finished windows yet")
            continue
        out[lbl] = r
        print(f"  {lbl:7s} {r['n_windows']:2d} windows, {r['frames_per_window']} frames each"
              f" | depth {r['depth']:5.2f} +- {r['depth_err']:.2f} kJ/mol at {r['pos']:.3f} nm"
              f" | plateau roughness {r['plateau_roughness']:.3f}"
              f" | {'BOUND' if r['bound'] else 'not a well'}")
    if out:
        (PSTAR / "pstar_results.json").write_text(json.dumps(out, indent=2))
        print(f"\nwrote {PSTAR/'pstar_results.json'}")


if __name__ == "__main__":
    main()
