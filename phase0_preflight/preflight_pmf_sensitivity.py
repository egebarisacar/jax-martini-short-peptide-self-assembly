#!/usr/bin/env python3
"""
preflight_pmf_sensitivity.py

Two questions, both answered from files already on disk (no new simulation):

  1. ESTIMATOR CHECK.  Does differentiable umbrella integration, fed with the
     per-frame umbrella coordinate of the existing Martini 3 / Martini 2.1-E
     windows, reproduce the campaign's own gmx-wham profile?
     (If not, the whole plan's estimator is wrong and we find out for free.)

  2. SENSITIVITY CHECK.  If a single LJ-epsilon group is scaled by +/-10 %, and
     the change is applied by DiffTRe REWEIGHTING of those same fixed frames,
     how much does the dimer free-energy curve move -- in kJ/mol?  And does the
     effective sample size survive the step?

     This is the number that decides whether the fork can work: the gap that has
     to be closed between stock Martini 3 and Martini 2.1-E is ~10 kJ/mol.

Reads the per-frame group energies cached by preflight_gradient_support.py's
machinery (recomputed here so the two scripts are independent).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import MDAnalysis as mda
from MDAnalysis.lib.distances import capped_distance

REPO = Path("/ds/students/go34rit_ege_baris_acar/Thesis/jax-martini")
sys.path.insert(0, str(REPO))
from FF_self_assembly import utils  # noqa: E402

WEEK = REPO / "equilibrium_measurements_2026_08/03_dimer_free_energy"
ITP = REPO / "FF_self_assembly/data/params/m3/martini_v3.0.0.itp"
CACHE = Path(__file__).with_name("preflight_frames_m3.npz")

KB = 0.008314462618
TEMP = 303.0
KT = KB * TEMP
K_UMB = 1000.0            # kJ/mol/nm^2, as run
CUTOFF_NM = 1.1
DISCARD_FRAMES = 40       # 40 x 500 ps = 20 ns, matching the campaign's discard

PEP_TYPES = ["Q5", "SC4", "TC5", "TC5"] * 4
AROM_LOCAL = np.array([1, 2, 3, 5, 6, 7])
BB_LOCAL = np.array([0, 4])
GROUPS = ["aromatic_aromatic", "aromatic_backbone", "aromatic_water", "backbone_water"]

FIT_LO, FIT_HI = 0.45, 1.45
PLATEAU_LO, PLATEAU_HI = 1.60, 2.10


# ---------------------------------------------------------------- frame loading
def shifted_lj_sum(il, ir, dist_ang, types, sig, eps):
    if len(il) == 0:
        return 0.0
    s = sig[types[il], types[ir]]
    e = eps[types[il], types[ir]]
    r = dist_ang / 10.0
    x6 = (s / r) ** 6
    shift = 4.0 * e * ((s / CUTOFF_NM) ** 12 - (s / CUTOFF_NM) ** 6)
    return float((4.0 * e * (x6 ** 2 - x6) - shift).sum())


def make_whole(pos, L):
    d = pos - pos[0]
    d -= L * np.round(d / L)
    return pos[0] + d


def load_all_windows():
    if CACHE.exists():
        z = np.load(CACHE, allow_pickle=True)
        return list(z["names"]), z["r"], z["E"], z["centres"]

    eps, sig = utils.read_lj_params(ITP)
    wroot = WEEK / "windows_martini3/windows"
    names, centres, R, E = [], [], [], []
    for wdir in sorted(p for p in wroot.glob("w*p*") if p.is_dir()):
        gro, xtc = wdir / "umb.gro", wdir / "umb.xtc"
        if not (gro.exists() and xtc.exists()):
            continue
        u = mda.Universe(str(gro), str(xtc))
        pep = u.select_atoms("name BB or name SC1 or name SC2 or name SC3").indices
        wat = u.select_atoms("name W").indices
        types = np.zeros(u.atoms.n_atoms, dtype=np.int32)
        for k, gi in enumerate(pep):
            types[gi] = utils.bead_type_to_idx[PEP_TYPES[k]]
        types[wat] = utils.bead_type_to_idx["W"]
        arom = pep[np.concatenate([AROM_LOCAL, AROM_LOCAL + 8])]
        bb = pep[np.concatenate([BB_LOCAL, BB_LOCAL + 8])]
        molid = np.zeros(u.atoms.n_atoms, dtype=np.int32)
        molid[pep[8:]] = 1

        rs, es = [], []
        cut = 10.0 * CUTOFF_NM
        for ts in u.trajectory:
            box = ts.dimensions.astype(float)
            L = box[0]
            P = u.atoms.positions.astype(float)
            a = make_whole(P[pep[:8]], L).mean(axis=0)
            b = make_whole(P[pep[8:]], L).mean(axis=0)
            d = b - a
            d -= L * np.round(d / L)
            rs.append(np.linalg.norm(d) / 10.0)

            row = []
            for gname, left, right in (("aromatic_aromatic", arom, arom),
                                       ("aromatic_backbone", arom, bb)):
                pr, dd = capped_distance(P[left], P[right], max_cutoff=cut,
                                         box=box, return_distances=True)
                if len(pr) == 0:
                    row.append(0.0)
                    continue
                li, ri = left[pr[:, 0]], right[pr[:, 1]]
                keep = molid[li] != molid[ri]
                if gname == "aromatic_aromatic":
                    keep &= li < ri
                row.append(shifted_lj_sum(li[keep], ri[keep], dd[keep], types, sig, eps))
            for left in (arom, bb):
                pr, dd = capped_distance(P[left], P[wat], max_cutoff=cut,
                                         box=box, return_distances=True)
                row.append(0.0 if len(pr) == 0 else
                           shifted_lj_sum(left[pr[:, 0]], wat[pr[:, 1]], dd, types, sig, eps))
            es.append(row)

        names.append(wdir.name)
        centres.append(float(wdir.name[1:].replace("p", ".")))
        R.append(np.asarray(rs))
        E.append(np.asarray(es))
        print(f"  loaded {wdir.name}: {len(rs)} frames", flush=True)

    R = np.stack(R)                       # (n_win, n_frames)
    E = np.stack(E)                       # (n_win, n_frames, n_groups)
    np.savez_compressed(CACHE, names=np.array(names), r=R, E=E,
                        centres=np.array(centres))
    return names, R, E, np.array(centres)


# ------------------------------------------------------- umbrella integration
def umbrella_integration(mu, var, n_k, centres, grid, k_umb=K_UMB, kT=KT):
    """Kaestner-Thiel umbrella integration.  Pure numpy; the JAX version is the
    same formulas with jnp."""
    var = np.maximum(var, (0.2 * np.sqrt(kT / k_umb)) ** 2)
    dr = grid[None, :] - mu[:, None]                       # (n_win, n_grid)
    local = dr / (var[:, None] / kT) - k_umb * (grid[None, :] - centres[:, None])
    p = (n_k[:, None] / np.sqrt(2 * np.pi * var[:, None])
         * np.exp(-dr ** 2 / (2 * var[:, None])))
    w = p / np.maximum(p.sum(axis=0, keepdims=True), 1e-300)
    dAdr = (w * local).sum(axis=0)
    A = np.concatenate([[0.0], np.cumsum(0.5 * (dAdr[1:] + dAdr[:-1]) * np.diff(grid))])
    w_r = A + 2.0 * kT * np.log(grid)
    ref = (grid >= PLATEAU_LO) & (grid <= PLATEAU_HI)
    return w_r - w_r[ref].mean()


def weights_for(dlog, E_win, kT=KT):
    """DiffTRe weights for scaling group g by exp(dlog).  dlog is a vector over
    groups.  dU = sum_g (s_g - 1) * E_g."""
    s = np.exp(dlog)
    dU = E_win @ (s - 1.0)
    dU = dU - dU.min()
    w = np.exp(-dU / kT)
    return w / w.sum()


def moments(r, w):
    mu = float(w @ r)
    return mu, float(w @ (r - mu) ** 2)


def neff(w):
    w = np.clip(w, 1e-300, None)
    return float(np.exp(-(w * np.log(w)).sum()))


def profile_for(dlog, R, E, centres, grid):
    n = R.shape[0]
    mu = np.empty(n); var = np.empty(n); ne = np.empty(n); nk = np.empty(n)
    for k in range(n):
        w = weights_for(dlog, E[k])
        mu[k], var[k] = moments(R[k], w)
        ne[k] = neff(w)
        nk[k] = len(R[k])
    return umbrella_integration(mu, var, nk, centres, grid), mu, var, ne


def read_xvg(path):
    xs, ys = [], []
    for line in Path(path).read_text().splitlines():
        if line.startswith(("#", "@")):
            continue
        p = line.split()
        if len(p) >= 2:
            xs.append(float(p[0])); ys.append(float(p[1]))
    return np.array(xs), np.array(ys)


def main():
    print("[1/3] loading frames (cached after the first run)...", flush=True)
    names, R, E, centres = load_all_windows()
    R = R[:, DISCARD_FRAMES:]
    E = E[:, DISCARD_FRAMES:, :]
    print(f"      {R.shape[0]} windows x {R.shape[1]} frames after discarding "
          f"{DISCARD_FRAMES} ({DISCARD_FRAMES*0.5:.0f} ns)\n")

    grid = np.round(np.arange(0.35, 2.1501, 0.025), 4)
    dlog0 = np.zeros(4)
    w0, mu0, var0, ne0 = profile_for(dlog0, R, E, centres, grid)

    # ---------------------------------------------------------- estimator check
    print("[2/3] ESTIMATOR CHECK -- umbrella integration vs the campaign's gmx wham")
    ref = np.load(WEEK / "pmf_results/pmf_m3.npz")
    rr, ww = ref["r"], ref["w_jac"]
    ok = (rr >= 0.40) & (rr <= 1.60)
    wham = np.interp(grid, rr[ok], ww[ok] - np.mean(ww[(rr >= PLATEAU_LO) & (rr <= PLATEAU_HI)]))
    band = (grid >= 0.40) & (grid <= 1.50)
    d = w0[band] - wham[band]
    print(f"      max |UI - wham| over 0.40-1.50 nm : {np.abs(d).max():.2f} kJ/mol")
    print(f"      rms |UI - wham|                   : {np.sqrt((d**2).mean()):.2f} kJ/mol")
    for g in (0.45, 0.55, 0.70, 0.90, 1.10, 1.30):
        i = int(np.argmin(np.abs(grid - g)))
        print(f"        r={grid[i]:.3f}  UI={w0[i]:+7.2f}   wham={wham[i]:+7.2f}")
    print()

    # ---------------------------------------------------------- sensitivity
    print("[3/3] SENSITIVITY -- reweight the SAME frames with one group scaled")
    fit = (grid >= FIT_LO) & (grid <= FIT_HI)
    tgt = np.load(WEEK / "pmf_results/pmf_m21E.npz")
    tr, tw = tgt["r"], tgt["w_jac"]
    target = np.interp(grid, tr, tw)
    gap = target[fit] - w0[fit]
    print(f"      gap to Martini 2.1-E over {FIT_LO}-{FIT_HI} nm: "
          f"mean {gap.mean():+.2f}, max |{np.abs(gap).max():.2f}| kJ/mol\n")

    rows = []
    print(f"      {'group':<20s} {'step':>7s} {'d depth':>9s} {'max |dw|':>9s} "
          f"{'min Neff/N':>11s}")
    for gi, gname in enumerate(GROUPS):
        for step in (+0.10, -0.10, +0.30, -0.30):
            dlog = np.zeros(4)
            dlog[gi] = np.log(1.0 + step)
            wp, mup, varp, nep = profile_for(dlog, R, E, centres, grid)
            ddepth = (-wp[fit].min()) - (-w0[fit].min())
            dmax = np.abs(wp[fit] - w0[fit]).max()
            frac = (nep / R.shape[1]).min()
            rows.append(dict(group=gname, step=step, d_depth=ddepth,
                             d_max=dmax, min_neff_frac=frac))
            print(f"      {gname:<20s} {step:+6.0%} {ddepth:+9.2f} {dmax:9.2f} "
                  f"{frac:11.3f}")
    print("\n      (d depth = change in well depth in kJ/mol; "
          "max |dw| = largest change anywhere in the fit range)")

    out = Path(__file__).with_name("preflight_pmf_sensitivity.json")
    out.write_text(json.dumps(
        dict(grid=grid.tolist(), w_stock_m3=w0.tolist(), w_target_m21E=target.tolist(),
             wham_m3=wham.tolist(), window_centres=centres.tolist(),
             mu0=mu0.tolist(), var0=var0.tolist(), sensitivity=rows), indent=2))
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
