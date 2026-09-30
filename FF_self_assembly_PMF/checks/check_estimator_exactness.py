#!/usr/bin/env python3
"""Gate G4 (plan_FF_PMF.md SS10, SS9 Phase 1 step 3) -- BLOCKING.

Two checks:
  1. Exactness: feed observables/pmf.py the per-window mu, v computed from
     PMF_prework/before_the_optimizer/published_bead_swaps/umbrella_windows/m21E/windows/w*/umb_pullx.xvg (first 2 ns
     discarded) and require the resulting w(r) to match
     PMF_prework/before_the_optimizer/published_bead_swaps/umbrella_windows/pstar_results.json["m21E"]["w"] to
     < 0.01 kJ/mol on the SAME analysis grid used there (same arithmetic, so
     this is an exactness test, not a tolerance test).
  2. Cross-check: compare against the campaign's independent gmx-wham profile
     (PMF_prework/binding_free_energy/two_molecule_umbrella/pmf_results/pmf_m21E.npz, Task A
     protocol: 39 windows/150 ns/8 nm box -- a DIFFERENT protocol) over the
     fit range [0.45, 1.45] nm, tolerance < 1.0 kJ/mol (the protocol
     systematic the campaign measured).

Run: <conda-env>/bin/python checks/check_estimator_exactness.py
"""
import json
import sys
from pathlib import Path

import numpy as np

FORK = Path(__file__).resolve().parent.parent
REPO = FORK.parent
sys.path.insert(0, str(FORK))

import jax

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
from observables import pmf as pmf_obs

PSTAR = REPO / "PMF_prework" / "before_the_optimizer" / "published_bead_swaps" / "umbrella_windows"
KB = 0.008314462618
TEMP = 303.0
KT = KB * TEMP
K_UMB = 1000.0
EQ_NS = 2.0
PLATEAU_LO, PLATEAU_HI = 1.50, 1.75
FIT_LO, FIT_HI = 0.45, 1.45
ANALYSIS_GRID = np.round(np.arange(0.35, 1.8001, 0.025), 4)


def read_pullx(path, eq_ps):
    t, x = [], []
    for line in Path(path).read_text().splitlines():
        if line.startswith(("#", "@")):
            continue
        parts = line.split()
        if len(parts) >= 2:
            t.append(float(parts[0]))
            x.append(float(parts[1]))
    t = np.asarray(t)
    x = np.asarray(x)
    return x[t >= eq_ps]


def load_moments(ffdir):
    wins = sorted(p for p in (ffdir / "windows").glob("w*p*") if p.is_dir())
    mu, var, nk, cen = [], [], [], []
    for w in wins:
        f = w / "umb_pullx.xvg"
        if not f.exists():
            continue
        x = read_pullx(f, EQ_NS * 1000.0)
        if len(x) < 50:
            continue
        mu.append(x.mean())
        var.append(x.var(ddof=1))
        nk.append(len(x))
        cen.append(float(w.name[1:].replace("p", ".")))
    return (
        jnp.asarray(mu, dtype=jnp.float64),
        jnp.asarray(var, dtype=jnp.float64),
        jnp.asarray(nk, dtype=jnp.float64),
        jnp.asarray(cen, dtype=jnp.float64),
    )


def check_exactness():
    print("=== Check 1: exactness vs PMF_prework/before_the_optimizer/published_bead_swaps/umbrella_windows/pstar_results.json ===")
    with open(PSTAR / "pstar_results.json") as fh:
        ref = json.load(fh)["m21E"]

    mu, var, nk, cen = load_moments(PSTAR / "m21E")
    print(f"n_windows read: {len(mu)} (reference: {ref['n_windows']})")

    grid = jnp.asarray(ANALYSIS_GRID, dtype=jnp.float64)
    w_mine = np.asarray(
        pmf_obs.umbrella_integration_pmf(mu, var, nk, cen, grid, K_UMB, KT, PLATEAU_LO, PLATEAU_HI)
    )
    w_ref = np.asarray(ref["w"])
    diff = w_mine - w_ref
    rms = float(np.sqrt(np.mean(diff**2)))
    worst = float(np.max(np.abs(diff)))
    print(f"rms diff: {rms:.8f} kJ/mol, max abs diff: {worst:.8f} kJ/mol")
    passed = worst < 0.01
    print(f"PASS (< 0.01 kJ/mol)? {passed}")
    return passed


def check_wham_crosscheck():
    print("\n=== Check 2: cross-check vs the campaign's independent gmx-wham profile ===")
    mu, var, nk, cen = load_moments(PSTAR / "m21E")

    full_grid = np.round(np.arange(0.30, 1.8001, 0.05), 4)  # must extend to the plateau range
    w_full = np.asarray(
        pmf_obs.umbrella_integration_pmf(
            mu, var, nk, cen, jnp.asarray(full_grid), K_UMB, KT, PLATEAU_LO, PLATEAU_HI
        )
    )
    fit_grid = np.round(np.arange(FIT_LO, FIT_HI + 1e-9, 0.05), 4)
    fit_mask = np.isin(np.round(full_grid, 4), fit_grid)
    w_mine = w_full[fit_mask]
    fit_grid = full_grid[fit_mask]

    d = np.load(REPO / "PMF_prework" / "binding_free_energy/two_molecule_umbrella" / "pmf_results" / "pmf_m21E.npz")
    r_wham, w_wham = d["r"], d["w_jac"]
    plateau_mask = (r_wham >= 1.6) & (r_wham <= 2.2)
    w_wham_ref = w_wham - w_wham[plateau_mask].mean()
    w_wham_on_grid = np.interp(fit_grid, r_wham, w_wham_ref)

    diff = w_mine - w_wham_on_grid
    rms = float(np.sqrt(np.mean(diff**2)))
    worst = float(np.max(np.abs(diff)))
    print(f"rms diff: {rms:.3f} kJ/mol, max abs diff: {worst:.3f} kJ/mol")
    passed = worst < 1.0
    print(f"PASS (< 1.0 kJ/mol)? {passed}")
    return passed


if __name__ == "__main__":
    ok1 = check_exactness()
    ok2 = check_wham_crosscheck()
    print(f"\nGate G4 overall: {'PASS' if (ok1 and ok2) else 'FAIL'}")
    sys.exit(0 if (ok1 and ok2) else 1)
