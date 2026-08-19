#!/usr/bin/env python3
"""build_80mer_target.py -- assemble targets/ff_80mer_303K/ (plan_FF_PMF.md Phase 8).

Mirrors build_dimer_target.py exactly, for the monomer-detachment-from-an-
80-mer profile (Task C2 protocol: equilibrium_measurements_2026_08/05_assembly_free_energy/).
Does NOT re-run any GROMACS -- the restrained-aggregate windows already exist
for both force fields. This script only computes the Martini 2.1-E target
curve via the fork's own observables/pmf.py (umbrella_integration_pmf, the
same estimator the fork itself uses -- not the campaign's gmx-wham numbers,
which are a cross-check, not the target) and writes the reference .npz + the
target YAML. The frozen starting-structure bank and simulation inputs are
copied verbatim by a separate shell step; this script assumes that already
happened.

Usage: <conda-env>/bin/python build_80mer_target.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as onp

FORK = Path(__file__).resolve().parent
REPO = FORK.parent
SRC_M21E = REPO / "equilibrium_measurements_2026_08" / "05_assembly_free_energy" / "windows_martini21E_restrained"
REF_JSON = REPO / "equilibrium_measurements_2026_08" / "05_assembly_free_energy" / "pmf_results" / "pmf_m21E_r.json"
TARGET_DIR = FORK / "targets" / "ff_80mer_303K"

import sys

sys.path.insert(0, str(FORK))
import jax

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
from observables import pmf as pmf_obs

KB = 0.008314462618
TEMP = 303.0
KT = KB * TEMP
K_UMB = 600.0
EQ_NS = 10.0  # README.md: "50 ns each, 10 ns discarded"
FIT_LO, FIT_HI = 2.80, 4.90
GRID_SPACING = 0.10  # matches the window spacing (2.70..5.00 step 0.10)
PLATEAU_LO, PLATEAU_HI = 4.00, 5.00  # matches pmf_m21E_r.json's own "reference_window_nm"
ANALYSIS_GRID = onp.round(onp.arange(2.70, 5.001, 0.02), 4)  # fine grid, 0.10 divides evenly
N_BOOTSTRAP = 200

# Reproduced verbatim from build_dimer_target.py -- same file format, same
# window-directory naming convention (w<int>p<frac>), so no changes needed.


def read_pullx(path, eq_ps):
    t, x = [], []
    for line in Path(path).read_text().splitlines():
        if line.startswith(("#", "@")):
            continue
        parts = line.split()
        if len(parts) >= 2:
            t.append(float(parts[0]))
            x.append(float(parts[1]))
    t = onp.asarray(t)
    x = onp.asarray(x)
    return x[t >= eq_ps]


def load_moments(ffdir):
    wins = sorted(p for p in (ffdir / "windows").glob("w*p*") if p.is_dir())
    mu, var, nk, cen, mu_err = [], [], [], [], []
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
        n = len(x) // 5
        if n < 2:
            mu_err.append(float(onp.std(x, ddof=1) / max(onp.sqrt(len(x)), 1)))
        else:
            blocks = onp.array([x[i * n:(i + 1) * n].mean() for i in range(5)])
            mu_err.append(float(onp.std(blocks, ddof=1) / onp.sqrt(5)))
    return (
        onp.asarray(mu), onp.asarray(var), onp.asarray(nk, dtype=float),
        onp.asarray(cen), onp.asarray(mu_err),
    )


def compute_curve_and_bootstrap_error(ffdir, grid, fit_mask, rng_seed=0):
    mu, var, nk, cen, mu_err = load_moments(ffdir)
    w_full = onp.asarray(
        pmf_obs.umbrella_integration_pmf(
            jnp.asarray(mu), jnp.asarray(var), jnp.asarray(nk), jnp.asarray(cen),
            jnp.asarray(grid), K_UMB, KT, PLATEAU_LO, PLATEAU_HI,
        )
    )
    w_fit = w_full[fit_mask]

    rng = onp.random.default_rng(rng_seed)
    boot = onp.empty((N_BOOTSTRAP, fit_mask.sum()))
    for b in range(N_BOOTSTRAP):
        mu_b = mu + rng.normal(0, mu_err)
        w_b = onp.asarray(
            pmf_obs.umbrella_integration_pmf(
                jnp.asarray(mu_b), jnp.asarray(var), jnp.asarray(nk), jnp.asarray(cen),
                jnp.asarray(grid), K_UMB, KT, PLATEAU_LO, PLATEAU_HI,
            )
        )
        boot[b] = w_b[fit_mask]
    boot_err = boot.std(axis=0, ddof=1)
    return w_fit, boot_err, w_full, len(mu)


def main():
    grid_fit = onp.round(onp.arange(FIT_LO, FIT_HI + 1e-9, GRID_SPACING), 4)
    fit_mask = onp.isin(onp.round(ANALYSIS_GRID, 4), grid_fit)
    assert fit_mask.sum() == len(grid_fit), (
        f"fit grid must be a subset of the analysis grid: matched {fit_mask.sum()} of {len(grid_fit)}"
    )

    print("Computing Martini 2.1-E monomer-detachment target curve...")
    w_e_fit, err_e_fit, w_e_full, n_windows = compute_curve_and_bootstrap_error(SRC_M21E, ANALYSIS_GRID, fit_mask)
    print(f"  {n_windows} windows loaded from {SRC_M21E}")

    with open(REF_JSON) as fh:
        ref_summary = json.load(fh)

    depth = float(-w_e_fit.min())
    pos = float(grid_fit[onp.argmin(w_e_fit)])
    print(f"  depth = {depth:.3f} kJ/mol at {pos:.3f} nm "
          f"(pmf_m21E_r.json, gmx-wham cross-check: {ref_summary['w_min_depth_kJ_per_mol']:.3f} "
          f"+- {ref_summary['w_min_err_kJ_per_mol']:.3f} at {ref_summary['w_min_r_nm']:.3f})")

    # Target-sanity check (blocking). Looser than the dimer's 0.02 kJ/mol
    # (that check compares two runs of the SAME UI estimator on the SAME
    # data -- a determinism check). This one compares UI (ours) against
    # gmx-wham (the campaign's own analysis, different estimator, different
    # code path) on independently-loaded data -- the same kind of comparison
    # as Gate G4/G6 in this fork's own history, which found UI-vs-wham RMS
    # 0.125-0.451 and max 0.329-0.757 kJ/mol on the dimer. Budget 1.5 kJ/mol
    # for the much larger, more complex 80-mer box.
    diff = abs(depth - ref_summary["w_min_depth_kJ_per_mol"])
    assert diff < 1.5, (
        f"Target curve depth {depth:.3f} disagrees with pmf_m21E_r.json's gmx-wham "
        f"depth {ref_summary['w_min_depth_kJ_per_mol']:.3f} by {diff:.3f} kJ/mol (budget 1.5)"
    )
    print(f"  PASS: within {diff:.3f} kJ/mol of the gmx-wham cross-check (budget 1.5)")

    tolerance = onp.maximum(err_e_fit, 1.0)

    out_path = TARGET_DIR / "reference" / "pmf_m21E_r.npz"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    onp.savez(
        out_path,
        r_fit=grid_fit,
        w_target=w_e_fit,
        tolerance_kJ=tolerance,
        bootstrap_err_kJ=err_e_fit,
        depth=depth,
        position=pos,
    )
    print(f"  wrote {out_path}")

    for r, w, s in zip(grid_fit, w_e_fit, tolerance):
        print(f"    r={r:.3f}  w={w:+7.3f}  s(r)={s:.3f}")


if __name__ == "__main__":
    main()
