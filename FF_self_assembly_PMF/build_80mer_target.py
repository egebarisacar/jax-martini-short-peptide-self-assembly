#!/usr/bin/env python3
"""build_80mer_target.py -- assemble targets/ff_80mer_303K/ (plan_FF_PMF.md Phase 8).

Mirrors build_dimer_target.py exactly, for the monomer-detachment-from-an-
80-mer profile (Task C2 protocol: PMF_prework/binding_free_energy/monomer_detachment_umbrella/).
Does NOT re-run any GROMACS -- the restrained-aggregate windows already exist
for both force fields. This script only computes the Martini 2.1-E target
curve via the fork's own observables/pmf.py (umbrella_integration_pmf, the
same estimator the fork itself uses -- not the campaign's gmx-wham numbers,
which are a cross-check, not the target) and writes the reference .npz + the
target YAML. The frozen starting-structure bank and simulation inputs are
copied verbatim by a separate shell step; this script assumes that already
happened.

GENERALISED 2026-09-02 for September Campaign 1. It now takes the shape as
arguments instead of hardcoding the one carved droplet, so the same, already
validated code path builds the sphere, vesicle and two-disc targets. Every
default reproduces the original single-shape behaviour, and `--check-against`
proves it: re-running with no arguments and comparing to the live
targets/ff_80mer_303K/reference/pmf_m21E_r.npz must agree to 0.0 on every array.

Usage:
    <conda-env>/bin/python build_80mer_target.py            # the original target
    <conda-env>/bin/python build_80mer_target.py \
        --src   ../PMF_prework/binding_free_energy/monomer_detachment_umbrella/solid_sphere/blob_m21E_r \
        --out   targets/ff_80mer_sphere_303K/reference/pmf_m21E_r.npz \
        --fit   1.80 4.90 --plateau 4.00 5.00 --grid-lo 1.70 --grid-hi 5.00
    <conda-env>/bin/python build_80mer_target.py --out /tmp/x.npz \
        --check-against targets/ff_80mer_303K/reference/pmf_m21E_r.npz
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as onp

FORK = Path(__file__).resolve().parent
REPO = FORK.parent
SRC_M21E = (REPO / "PMF_prework" / "binding_free_energy/monomer_detachment_umbrella"
            / "carved_droplet_restrained" / "martini21E")
REF_JSON = REPO / "PMF_prework" / "binding_free_energy/monomer_detachment_umbrella" / "pmf_results" / "pmf_m21E_r.json"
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
GRID_SPACING = 0.10  # matches the window spacing (2.70..5.00 step 0.10)
N_BOOTSTRAP = 200
# Defaults = the original carved-droplet target, unchanged.
DEF_FIT = (2.80, 4.90)
DEF_PLATEAU = (4.00, 5.00)   # matches pmf_m21E_r.json's own "reference_window_nm"
DEF_GRID = (2.70, 5.00)      # the analysis grid runs on 0.02 nm, 0.10 divides it evenly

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


# ⚑ TWO WINDOW LAYOUTS, and the defaults are the old one. The prework trees this script
# was written for put their windows in <ffdir>/windows/w2p70/umb_pullx.xvg and ran 50 ns
# with the first 10 discarded. The 2026-09-11 production windows put theirs in
# <ffdir>/w2p70/md_pullx.xvg, each with its own separate 5 ns equilibration and 25 ns of
# production, so 10 ns would throw away two fifths of every window. The three keyword
# arguments below carry that difference and every default reproduces the old behaviour
# exactly; --check-against proves it.
def load_moments(ffdir, windows_subdir="windows", deffnm="umb", eq_ns=EQ_NS):
    base = ffdir if windows_subdir in (".", "") else ffdir / windows_subdir
    wins = sorted(p for p in base.glob("w*p*") if p.is_dir())
    mu, var, nk, cen, mu_err = [], [], [], [], []
    for w in wins:
        f = w / f"{deffnm}_pullx.xvg"
        if not f.exists():
            continue
        x = read_pullx(f, eq_ns * 1000.0)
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


def compute_curve_and_bootstrap_error(ffdir, grid, fit_mask, plateau, rng_seed=0,
                                      windows_subdir="windows", deffnm="umb", eq_ns=EQ_NS):
    plateau_lo, plateau_hi = plateau
    mu, var, nk, cen, mu_err = load_moments(ffdir, windows_subdir, deffnm, eq_ns)
    w_full = onp.asarray(
        pmf_obs.umbrella_integration_pmf(
            jnp.asarray(mu), jnp.asarray(var), jnp.asarray(nk), jnp.asarray(cen),
            jnp.asarray(grid), K_UMB, KT, plateau_lo, plateau_hi,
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
                jnp.asarray(grid), K_UMB, KT, plateau_lo, plateau_hi,
            )
        )
        boot[b] = w_b[fit_mask]
    boot_err = boot.std(axis=0, ddof=1)
    return w_fit, boot_err, w_full, len(mu)


def parse_args():
    import argparse
    p = argparse.ArgumentParser(description="Build one 80-molecule detachment target curve.")
    p.add_argument("--src", default=str(SRC_M21E),
                   help="directory holding the Martini 2.1-E windows/ for this shape")
    p.add_argument("--out", default=str(TARGET_DIR / "reference" / "pmf_m21E_r.npz"),
                   help="where to write the reference .npz")
    p.add_argument("--ref-json", default=str(REF_JSON),
                   help="gmx-wham summary to cross-check the depth against; "
                        "pass 'none' to skip the cross-check (and say so in the log)")
    p.add_argument("--fit", nargs=2, type=float, default=list(DEF_FIT), metavar=("LO", "HI"))
    p.add_argument("--plateau", nargs=2, type=float, default=list(DEF_PLATEAU), metavar=("LO", "HI"))
    p.add_argument("--grid-lo", type=float, default=DEF_GRID[0])
    p.add_argument("--grid-hi", type=float, default=DEF_GRID[1])
    p.add_argument("--wham-budget-kJ", type=float, default=1.5)
    p.add_argument("--windows-subdir", default="windows",
                   help="folder under --src holding the w<int>p<frac> window directories. "
                        "'.' for the 2026-09-11 production layout, where they sit directly "
                        "under --src. Default 'windows', the prework layout.")
    p.add_argument("--deffnm", default="umb",
                   help="GROMACS -deffnm the windows were run with, so the pull trace is "
                        "<deffnm>_pullx.xvg. Default 'umb'; the production windows use 'md'.")
    p.add_argument("--eq-ns", type=float, default=EQ_NS,
                   help="nanoseconds discarded from the start of every window. Default "
                        "10.0, for the 50 ns prework windows. The production windows are "
                        "25 ns after their own separate 5 ns equilibration, so pass 5.0.")
    p.add_argument("--check-against", default=None,
                   help="an existing .npz; every array must match to 0.0 or this exits 1. "
                        "Use it to prove a change to this script left the live target alone.")
    return p.parse_args()


def main():
    a = parse_args()
    fit_lo, fit_hi = a.fit
    analysis_grid = onp.round(onp.arange(a.grid_lo, a.grid_hi + 1e-9, 0.02), 4)
    grid_fit = onp.round(onp.arange(fit_lo, fit_hi + 1e-9, GRID_SPACING), 4)
    fit_mask = onp.isin(onp.round(analysis_grid, 4), grid_fit)
    assert fit_mask.sum() == len(grid_fit), (
        f"fit grid must be a subset of the analysis grid: matched {fit_mask.sum()} of {len(grid_fit)}"
    )

    src = Path(a.src)
    print("Computing Martini 2.1-E monomer-detachment target curve...")
    w_e_fit, err_e_fit, w_e_full, n_windows = compute_curve_and_bootstrap_error(
        src, analysis_grid, fit_mask, tuple(a.plateau),
        windows_subdir=a.windows_subdir, deffnm=a.deffnm, eq_ns=a.eq_ns)
    print(f"  {n_windows} windows loaded from {src} "
          f"(layout '{a.windows_subdir}/w*/{a.deffnm}_pullx.xvg', first {a.eq_ns} ns discarded)")
    if n_windows == 0:
        raise SystemExit(
            f"REFUSING to write {a.out}: no window carried a readable {a.deffnm}_pullx.xvg "
            f"under {src}/{a.windows_subdir}/. An empty glob is not an error, so this would "
            "otherwise have written a target from nothing.")

    depth = float(-w_e_fit.min())
    pos = float(grid_fit[onp.argmin(w_e_fit)])
    ref_summary = None
    if a.ref_json.lower() != "none":
        with open(a.ref_json) as fh:
            ref_summary = json.load(fh)
        print(f"  depth = {depth:.3f} kJ/mol at {pos:.3f} nm "
              f"(gmx-wham cross-check from {Path(a.ref_json).name}: "
              f"{ref_summary['w_min_depth_kJ_per_mol']:.3f} "
              f"+- {ref_summary['w_min_err_kJ_per_mol']:.3f} at {ref_summary['w_min_r_nm']:.3f})")
    else:
        print(f"  depth = {depth:.3f} kJ/mol at {pos:.3f} nm  "
              "(NO gmx-wham cross-check was run -- --ref-json none)")

    # ⚑ TWO SEPARATE BRACKETING QUESTIONS, and they have different answers.
    # important.md Q39.3: two of Phase 12's four numbers were floors rather than
    # resolved wells, and a floor cannot be compared against a resolved value.
    #
    #   (a) Is the well resolved by the WINDOWS at all? If the minimum of the
    #       full analysis grid sits on that grid's innermost point, the umbrella
    #       windows never reached far enough in and the number is a lower bound.
    #       That is fatal, so it refuses.
    #   (b) Does the FIT RANGE contain the minimum? The existing carved-droplet
    #       target answers no: its curve bottoms at about 2.77 nm while its fit
    #       range starts at 2.80 nm, so the deepest fitted point is the fit
    #       edge. That is a real property of the target every run so far has
    #       trained against, it is small here (0.81 kJ/mol against the gmx-wham
    #       depth), and it is reported rather than refused, so that changing it
    #       stays a deliberate decision and not a side effect of this script.
    i_full = int(onp.argmin(w_e_full))
    if i_full == 0:
        raise SystemExit(
            f"REFUSING to write {a.out}: the minimum sits on the innermost SAMPLED point "
            f"({analysis_grid[0]:.2f} nm), so it is a lower bound and not a well depth. "
            "Extend the windows inward -- solid_sphere/steer_inward.py does exactly "
            "this, and it is what turned Phase 12's last two floors into resolved minima."
        )
    print(f"  well bracketed by the windows: minimum of the full curve at "
          f"{analysis_grid[i_full]:.3f} nm, innermost sampled point {analysis_grid[0]:.2f} nm")
    if onp.argmin(w_e_fit) == 0:
        print(f"  ⚑ NOTE: the fit range starts at {grid_fit[0]:.2f} nm, ABOVE the curve's own "
              f"minimum at {analysis_grid[i_full]:.3f} nm, so the deepest FITTED point is the "
              "fit edge. The loss constrains the rise, not the bottom of the well.")

    # Target-sanity check (blocking). Looser than the dimer's 0.02 kJ/mol
    # (that check compares two runs of the SAME UI estimator on the SAME
    # data -- a determinism check). This one compares UI (ours) against
    # gmx-wham (the campaign's own analysis, different estimator, different
    # code path) on independently-loaded data -- the same kind of comparison
    # as Gate G4/G6 in this fork's own history, which found UI-vs-wham RMS
    # 0.125-0.451 and max 0.329-0.757 kJ/mol on the dimer. Budget 1.5 kJ/mol
    # for the much larger, more complex 80-mer box.
    if ref_summary is not None:
        diff = abs(depth - ref_summary["w_min_depth_kJ_per_mol"])
        assert diff < a.wham_budget_kJ, (
            f"Target curve depth {depth:.3f} disagrees with the gmx-wham "
            f"depth {ref_summary['w_min_depth_kJ_per_mol']:.3f} by {diff:.3f} kJ/mol "
            f"(budget {a.wham_budget_kJ})"
        )
        print(f"  PASS: within {diff:.3f} kJ/mol of the gmx-wham cross-check "
              f"(budget {a.wham_budget_kJ})")

    tolerance = onp.maximum(err_e_fit, 1.0)

    out_path = Path(a.out)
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

    for r, w, tol in zip(grid_fit, w_e_fit, tolerance):
        print(f"    r={r:.3f}  w={w:+7.3f}  s(r)={tol:.3f}")

    if a.check_against:
        ref = onp.load(a.check_against)
        new = onp.load(out_path)
        bad = []
        for key in ref.files:
            if key not in new.files:
                bad.append(f"{key}: missing from the new file")
                continue
            d = float(onp.max(onp.abs(onp.asarray(ref[key]) - onp.asarray(new[key]))))
            print(f"  check {key:18s} max |difference| = {d:.3e}")
            if d != 0.0:
                bad.append(f"{key}: max |difference| {d:.3e}, not 0")
        if bad:
            raise SystemExit("CHECK FAILED against " + a.check_against + ":\n  " + "\n  ".join(bad))
        print(f"  CHECK PASSED: byte-for-byte identical to {a.check_against}")


if __name__ == "__main__":
    main()
