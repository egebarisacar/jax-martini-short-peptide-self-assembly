#!/usr/bin/env python3
"""build_dimer_target.py -- assemble targets/ff_dimer_303K/ (plan_FF_PMF.md SS9 Phase 2).

Phase 2 is mostly file assembly: the protocol-P* simulations already exist in
PMF_prework/before_the_optimizer/published_bead_swaps/umbrella_windows/. This script does NOT re-run any GROMACS -- it
only computes the target curve (via the fork's own observables/pmf.py) from
the already-finished Martini 2.1-E windows and writes the reference .npz +
the target YAML. The frozen starting-structure bank and build inputs are
copied verbatim by the accompanying shell step (see targets/ff_dimer_303K/
README note below); this script assumes that copy already happened.

Usage: <conda-env>/bin/python build_dimer_target.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as onp

FORK = Path(__file__).resolve().parent
REPO = FORK.parent
PSTAR = REPO / "PMF_prework" / "before_the_optimizer" / "published_bead_swaps" / "umbrella_windows"
TARGET_DIR = FORK / "targets" / "ff_dimer_303K"

import sys

sys.path.insert(0, str(FORK))
import jax

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
from observables import pmf as pmf_obs

KB = 0.008314462618
TEMP = 303.0
KT = KB * TEMP
K_UMB = 1000.0
EQ_NS = 2.0
FIT_LO, FIT_HI = 0.45, 1.45
GRID_SPACING = 0.05
PLATEAU_LO, PLATEAU_HI = 1.50, 1.75
ANALYSIS_GRID = onp.round(onp.arange(0.35, 1.8001, 0.025), 4)  # extends to the plateau
N_BOOTSTRAP = 200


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
        # block error of the window mean (5 blocks), matching analyse_pstar.py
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
    return w_fit, boot_err, w_full


def main():
    grid_fit = onp.round(onp.arange(FIT_LO, FIT_HI + 1e-9, GRID_SPACING), 4)
    fit_mask = onp.isin(onp.round(ANALYSIS_GRID, 4), grid_fit)
    assert fit_mask.sum() == len(grid_fit), "fit grid must be a subset of the analysis grid"

    print("Computing Martini 2.1-E target curve (the target)...")
    w_e_fit, err_e_fit, w_e_full = compute_curve_and_bootstrap_error(PSTAR / "m21E", ANALYSIS_GRID, fit_mask)
    # NOTE: protocol P* was only run for stock/routeA/m21E (run_pstar.sh) --
    # 2.1-C does not exist under P*. That is consistent with the tolerance
    # formula actually used: the plan's original s(r) = max(sigma_bootstrap,
    # |w_E - w_C|, 1.0) was simplified 2026-08-08 (FINDINGS SS8) to
    # s(r) = max(sigma_bootstrap, 1.0) once the |E-C| term was measured to
    # never bind (0/21 points, under the Task A/R protocols). 2.1-C stays a
    # one-line consistency check in those pre-existing measurements, not an
    # ingredient computed here.

    with open(PSTAR / "pstar_results.json") as fh:
        pstar_results = json.load(fh)
    ref_summary = pstar_results["m21E"]

    depth = float(-w_e_fit.min())
    pos = float(grid_fit[onp.argmin(w_e_fit)])
    print(f"  depth = {depth:.3f} kJ/mol at {pos:.3f} nm "
          f"(pstar_results.json: {ref_summary['depth']:.3f} +- {ref_summary['depth_err']:.3f} at {ref_summary['pos']:.3f})")

    # Target-sanity check (blocking, plan SS9 Phase 2 step 3)
    assert abs(depth - ref_summary["depth"]) < 0.02, (
        f"Target curve does not reproduce pstar_results.json: {depth} vs {ref_summary['depth']}"
    )
    assert 6.0 <= depth <= 8.5, f"Depth {depth} outside the pre-registered [6.0, 8.5] bracket"
    print("  PASS: reproduces pstar_results.json and lands inside [6.0, 8.5] kJ/mol")

    # s(r) = max(sigma_bootstrap(r), 1.0 kJ/mol) -- plan SS4.3, simplified 2026-08-08
    # (the |E-C| component never binds, FINDINGS SS8)
    tolerance = onp.maximum(err_e_fit, 1.0)

    out_path = TARGET_DIR / "reference" / "pmf_m21E_Pstar.npz"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    onp.savez(
        out_path,
        r_fit=grid_fit,
        w_target=w_e_fit,
        tolerance_kJ=tolerance,
        bootstrap_err_kJ=err_e_fit,
        depth=depth,
        position=pos,
        depth_err=ref_summary["depth_err"],
        plateau_roughness=ref_summary["plateau_roughness"],
    )
    print(f"  wrote {out_path}")

    for r, w, s in zip(grid_fit, w_e_fit, tolerance):
        print(f"    r={r:.3f}  w={w:+7.3f}  s(r)={s:.3f}")


if __name__ == "__main__":
    main()
