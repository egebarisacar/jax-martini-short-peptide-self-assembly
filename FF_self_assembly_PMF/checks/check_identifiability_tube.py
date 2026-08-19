#!/usr/bin/env python3
"""Phase 11 Phase B, item 3: identifiability of the crystal-growth PMF, scoring
backbone_backbone's own sensitivity alongside the other four groups.

Same machinery and method as check_identifiability.py (this fork's own
compute_group_base_energies + observables.pmf, autodiff via jax.jacrev for
the EXACT sensitivity matrix J[m, g] = dw(r_m)/dlog s_g), pointed at Phase
11's own stock-M3 tube windows instead of the 39-window dimer set, and using
the axis_projection=2 (z-only) pull coordinate + jacobian="none" that Phase
11's own measurement actually uses (report.pdf Part VII) -- NOT the dimer's
radial/3-D convention. axis_projection was added to compute_pull_coordinate
for this purpose and independently validated against the real GROMACS
umb_pullx.xvg output (matches to float precision) before being trusted here.

Stock M3 (not optimized) is used deliberately, matching
preflight_identifiability.json's own convention: identifiability is a
property of the observable evaluated at a reference point, not of any one
already-trained parameter set.
"""
import json
import sys
from pathlib import Path

import numpy as onp

FORK = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(FORK))

import jax

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

import opt_wet_m3 as m
from observables import pmf as pmf_obs

WINDOWS_ROOT = FORK / "targets" / "ff_tube_303K" / "windows" / "stockm3"
ITP = FORK / "targets" / "ff_tube_303K" / "FF_split_tube.itp"
KB = 0.008314462618
TEMP = 303.0
KT = KB * TEMP
K_UMB = 1000.0
DISCARD_FRAMES = 250  # 250 x 20 ps = 5 ns, matching the WHAM analysis's own --begin-ps 5000
PLATEAU_LO, PLATEAU_HI = 2.30, 2.50  # the well-sampled, trustworthy band identified in the WHAM writeup
GRID_LO, GRID_HI, GRID_SPACING = 0.35, 2.50, 0.025
CACHE = Path(__file__).with_name(".identifiability_tube_frames_cache.npz")
N_GROUPS = len(m.GROUP_ORDER)


def load_windows():
    if CACHE.exists():
        z = onp.load(CACHE, allow_pickle=True)
        return list(z["names"]), z["r"], z["E"], z["centres"]

    base_lj_epsilons, base_lj_sigmas = m.utils.read_lj_params(
        fpath=FORK / "data" / "params" / "m3" / m.NONBONDED_FILE_NAME
    )
    base_lj_epsilons = onp.asarray(base_lj_epsilons)
    base_lj_sigmas = onp.asarray(base_lj_sigmas)
    args = {
        "lj_cutoff_nm": 1.1,
        "pair_scope": "intermolecular",
        "peptide_selection": "name BB or name SC1 or name SC2 or name SC3",
        "aromatic_selection": "name SC1 or name SC2 or name SC3",
        "backbone_selection": "name BB",
        "water_selection": "name W or name SW or name TW or type W or type SW or type TW",
    }

    names, centres, R, E = [], [], [], []
    wins = sorted(p for p in WINDOWS_ROOT.glob("w*p*") if p.is_dir())
    for wdir in wins:
        gro, xtc = wdir / "umb.tpr", wdir / "umb.xtc"
        if not (gro.exists() and xtc.exists()):
            continue
        positions, box_dimensions, _, atom_type_indices, selection_info = m.load_selected_reference_data(
            gro, xtc, args, ITP
        )
        r_values = m.compute_pull_coordinate(
            positions, box_dimensions, selection_info,
            group1_n_molecules=1, group2_n_molecules=71,
            group1_molecule_indices=[0], group2_molecule_indices=[1],
            axis_projection=2,
        )
        base_group_energies, _ = m.compute_group_base_energies(
            positions, box_dimensions, atom_type_indices, selection_info,
            base_lj_sigmas, base_lj_epsilons, args,
        )
        if len(r_values) != positions.shape[0]:
            raise RuntimeError(f"{wdir.name}: frame count mismatch")
        names.append(wdir.name)
        centres.append(float(wdir.name[1:].replace("p", ".")))
        R.append(r_values)
        E.append(onp.asarray(base_group_energies))
        print(f"  loaded {wdir.name}: {len(r_values)} frames, r range [{r_values.min():.3f},{r_values.max():.3f}]", flush=True)

    # Windows can have slightly different frame counts (a dropped/duplicated
    # tail frame here or there); truncate to the shortest so R/E stack cleanly
    # -- consistent, not silently wrong: logged so it's auditable.
    n_min = min(len(r) for r in R)
    if any(len(r) != n_min for r in R):
        print(f"  NOTE: truncating all windows to {n_min} frames (shortest window) before stacking", flush=True)
    R = onp.stack([r[:n_min] for r in R])
    E = onp.stack([e[:n_min] for e in E])
    onp.savez_compressed(CACHE, names=onp.array(names), r=R, E=E, centres=onp.array(centres))
    return names, R, E, onp.array(centres)


def profile_and_jacobian(R, E, centres, grid):
    R_j = jnp.asarray(R, dtype=jnp.float64)
    E_j = jnp.asarray(E, dtype=jnp.float64)
    centres_j = jnp.asarray(centres, dtype=jnp.float64)
    grid_j = jnp.asarray(grid, dtype=jnp.float64)
    n_k = jnp.asarray([R.shape[1]] * R.shape[0], dtype=jnp.float64)

    def w_of_logscale(log_scales):
        s = jnp.exp(log_scales)
        dU = E_j @ (s - 1.0)
        dU = dU - jnp.min(dU, axis=1, keepdims=True)
        boltzmann = jnp.exp(-dU / KT)

        def per_window_moments(r_row, w_row):
            return pmf_obs.reweighted_moments(r_row, w_row)

        mu, var = jax.vmap(per_window_moments)(R_j, boltzmann)
        return pmf_obs.umbrella_integration_pmf(
            mu, var, n_k, centres_j, grid_j, K_UMB, KT, PLATEAU_LO, PLATEAU_HI, jacobian="none"
        )

    theta0 = jnp.zeros(N_GROUPS, dtype=jnp.float64)
    w0 = w_of_logscale(theta0)
    J = jax.jacrev(w_of_logscale)(theta0)
    return onp.asarray(w0), onp.asarray(J)


def main():
    print(f"Loading Phase 11 stock-M3 tube dataset ({N_GROUPS} groups: {m.GROUP_ORDER})...")
    names, R, E, centres = load_windows()
    print(f"{R.shape[0]} windows x {R.shape[1]} frames (after any truncation) before discarding {DISCARD_FRAMES}")
    R = R[:, DISCARD_FRAMES:]
    E = E[:, DISCARD_FRAMES:, :]
    print(f"{R.shape[0]} windows x {R.shape[1]} frames after discarding {DISCARD_FRAMES}\n")

    grid = onp.round(onp.arange(GRID_LO, GRID_HI + 1e-9, GRID_SPACING), 4)
    w0, J = profile_and_jacobian(R, E, centres, grid)

    print(f"w0 range: [{w0.min():.3f}, {w0.max():.3f}] kJ/mol (sanity check, jacobian='none', "
          f"plateau ref [{PLATEAU_LO},{PLATEAU_HI}] nm)")

    U, S, Vt = onp.linalg.svd(J, full_matrices=False)
    corr = onp.corrcoef(J.T)

    print("\n=== Phase 11 tube crystal-growth PMF -- sensitivity matrix, singular values ===")
    for i in range(N_GROUPS):
        print(f"  sigma_{i+1} = {S[i]:10.4f}   (sigma_{i+1}/sigma_1 = {S[i]/S[0]:.4f})")
    print(f"  condition number = {S[0]/S[-1]:.1f}")
    n_not_small = int(onp.sum(S / S[0] > 0.1))
    print(f"  # modes with sigma_i/sigma_1 > 0.1: {n_not_small} of {N_GROUPS}"
          f" ('the tube PMF alone determines about {n_not_small} combination(s) of the {N_GROUPS} groups')")

    print(f"\n=== pairwise |correlation| among the {N_GROUPS} groups' sensitivity columns ===")
    for i, gi in enumerate(m.GROUP_ORDER):
        for j, gj in enumerate(m.GROUP_ORDER):
            if j <= i:
                continue
            print(f"  corr({gi}, {gj}) = {corr[i,j]:+.4f}")

    print(f"\n=== backbone_backbone specifically (index {m.GROUP_ORDER.index('backbone_backbone')}) ===")
    bb_idx = m.GROUP_ORDER.index("backbone_backbone")
    print(f"  own singular-vector loading pattern -- right singular vectors (columns), row=group:")
    for i, g in enumerate(m.GROUP_ORDER):
        row = "  ".join(f"{Vt[k,i]:+.3f}" for k in range(N_GROUPS))
        marker = "  <-- backbone_backbone" if i == bb_idx else ""
        print(f"    {g:20s} {row}{marker}")

    out = {
        "group_order": m.GROUP_ORDER,
        "n_windows": int(R.shape[0]),
        "n_frames": int(R.shape[1]),
        "singular_values": S.tolist(),
        "singular_value_ratios": (S / S[0]).tolist(),
        "condition_number": float(S[0] / S[-1]),
        "n_modes_not_small": n_not_small,
        "correlation_matrix": corr.tolist(),
        "right_singular_vectors": Vt.tolist(),
        "w0_range_kJ_per_mol": [float(w0.min()), float(w0.max())],
    }
    outpath = FORK / "targets" / "ff_tube_303K" / "identifiability_tube.json"
    outpath.write_text(json.dumps(out, indent=2) + "\n")
    print(f"\nwrote {outpath}")


if __name__ == "__main__":
    main()
