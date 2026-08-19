#!/usr/bin/env python3
"""
T0.1 -- gradient-support diagnostic (WEEKPLAN-2026-08-03 SS5).

For the DiffTRe estimator with epsilon-scale parameters s_g, the exact identity is

    d<O>/ds_g  =  -beta * Cov( O , U_g )

with the covariance taken across the saved reference frames (dU/ds_g = U_g, because
epsilon enters the Lennard-Jones form linearly).  If the observable barely varies
across the frames that were actually saved -- or if it varies but is uncorrelated
with the group energy -- the covariance is near zero and the gradient is
STRUCTURALLY near zero, regardless of how good the observable is.

This script recomputes, on an already-saved reference trajectory:
  * base_group_energies  (frames x 3)  via the fork's own compute_group_base_energies
  * the SASA series                    via gmx sasa (the AP observable)
  * the in-repo shape series           via observables/shape.py
and reports Cov(O, U_g), the correlation coefficient, and the implied
d<O>/ds_g for every observable/group pair.

Nothing here is a new simulation; it reads frames that already exist.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as onp

FORK = Path("/ds/students/go34rit_ege_baris_acar/Thesis/jax-martini/FF_self_assembly_AP_TFI")
sys.path.insert(0, str(FORK))

import utils  # noqa: E402
import opt_wet_m3 as O  # noqa: E402
from observables import shape as shape_observable  # noqa: E402

KB_KJ = 0.008314462618  # kJ/mol/K


def build_args(lj_cutoff_nm: float, pair_scope: str) -> dict:
    """Argparse defaults that compute_group_base_energies / the loaders actually read."""
    return {
        "peptide_selection": "name BB or name SC1 or name SC2 or name SC3",
        "aromatic_selection": "name SC1 or name SC2 or name SC3",
        "backbone_selection": "name BB",
        "water_selection": "name W or name SW or name TW or type W or type SW or type TW",
        "ap_ndx_command": "a BB SC1 SC2 SC3",
        "pair_scope": pair_scope,
        "lj_cutoff_nm": lj_cutoff_nm,
    }


def analyse(ref_dir: Path, gromacs: str, temperature: float, lj_itp: Path,
            out_dir: Path) -> dict:
    args = build_args(1.1, "intermolecular")
    peptide_itp = ref_dir / "FF_cg.itp"
    traj = ref_dir / "md.trr"
    if not traj.exists():
        traj = ref_dir / "md.xtc"
    topol = ref_dir / "eq.gro"

    print(f"[t0] loading {traj}", flush=True)
    positions, box_dimensions, _, atom_type_indices, selection_info = O.load_selected_reference_data(
        topol, traj, args, peptide_itp
    )
    print(f"[t0]   {positions.shape[0]} frames, {positions.shape[1]} beads "
          f"({selection_info['n_peptide_atoms']} peptide, {selection_info['n_water_atoms']} water)",
          flush=True)

    # --- observables ------------------------------------------------------
    print("[t0] gmx sasa ...", flush=True)
    _, sasa_values = O.compute_sasa_timeseries(gromacs, topol, traj, args["ap_ndx_command"])
    sasa_values = onp.asarray(sasa_values, dtype=onp.float64)

    print("[t0] shape series ...", flush=True)
    peptide_positions = positions[:, selection_info["peptide_indices"], :]
    shape_series = shape_observable.compute_shape_series(onp.asarray(peptide_positions))
    shape_series = {k: onp.asarray(v, dtype=onp.float64) for k, v in shape_series.items()}

    # --- grouped LJ energies ---------------------------------------------
    print("[t0] grouped LJ base energies ...", flush=True)
    base_eps, base_sig = utils.read_lj_params(str(lj_itp))
    base_group_energies, contact_stats = O.compute_group_base_energies(
        positions, box_dimensions, atom_type_indices, selection_info,
        onp.asarray(base_sig), onp.asarray(base_eps), args,
    )
    U = onp.asarray(base_group_energies, dtype=onp.float64)  # (frames, n_groups)

    # Align frame counts: gmx writes n+1 frames for the EDR/SASA path in some
    # configurations; take the common tail, exactly as process_ff_sim does.
    n = min(U.shape[0], sasa_values.shape[0], *(s.shape[0] for s in shape_series.values()))
    U = U[-n:]
    sasa_values = sasa_values[-n:]
    shape_series = {k: v[-n:] for k, v in shape_series.items()}
    print(f"[t0]   aligned to {n} frames", flush=True)

    beta = 1.0 / (KB_KJ * temperature)

    observables = {"SASA": sasa_values}
    for key in ("asphericity_swm", "sphericity_swm", "radial_std_swm",
                "extent_fraction", "dominant_fraction", "hollow_soft"):
        if key in shape_series:
            observables[key] = shape_series[key]

    results = {
        "ref_dir": str(ref_dir),
        "n_frames": int(n),
        "temperature": temperature,
        "beta_kJ": beta,
        "groups": list(O.GROUP_ORDER),
        "contact_stats": {k: (float(v) if isinstance(v, (int, float)) else v)
                          for k, v in contact_stats.items()},
        "group_energy_stats": {},
        "observable_stats": {},
        "covariance": {},
    }

    for gi, gname in enumerate(O.GROUP_ORDER):
        u = U[:, gi]
        results["group_energy_stats"][gname] = {
            "mean_kJ": float(u.mean()), "std_kJ": float(u.std(ddof=1)),
            "min_kJ": float(u.min()), "max_kJ": float(u.max()),
            "cv": float(u.std(ddof=1) / abs(u.mean())) if u.mean() != 0 else float("nan"),
        }

    for oname, o in observables.items():
        o = onp.asarray(o, dtype=onp.float64)
        results["observable_stats"][oname] = {
            "mean": float(o.mean()), "std": float(o.std(ddof=1)),
            "min": float(o.min()), "max": float(o.max()),
            "cv": float(o.std(ddof=1) / abs(o.mean())) if o.mean() != 0 else float("nan"),
        }
        results["covariance"][oname] = {}
        for gi, gname in enumerate(O.GROUP_ORDER):
            u = U[:, gi]
            cov = float(onp.cov(o, u, ddof=1)[0, 1])
            so, su = o.std(ddof=1), u.std(ddof=1)
            corr = float(cov / (so * su)) if so > 0 and su > 0 else float("nan")
            results["covariance"][oname][gname] = {
                "cov": cov,
                "corr": corr,
                "dO_ds": -beta * cov,          # d<O>/ds_g at s = s_ref
                "dO_ds_rel": (-beta * cov / abs(o.mean())) if o.mean() != 0 else float("nan"),
            }

    # ref_dir looks like .../ref_traj/iter95/FF50/303K -> tag "iter95_FF50_303K"
    tag = "_".join(ref_dir.parts[-3:])
    onp.savez_compressed(
        out_dir / f"raw_series_{tag}.npz",
        U=U, **{f"obs_{k}": v for k, v in observables.items()},
    )
    results["tag"] = tag
    return results


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ref-dirs", nargs="+", required=True,
                   help="reference-trajectory dirs, e.g. output/<run>/ref_traj/iter95/FF50/303K")
    p.add_argument("--gromacs", default="/home/go34rit/programs/gromacs-2025.3/bin/gmx_mpi")
    p.add_argument("--temperature", type=float, default=303.0)
    p.add_argument("--out-dir", required=True)
    a = p.parse_args()

    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    all_results = []
    for d in a.ref_dirs:
        d = Path(d)
        lj_itp = d / "martini_v3.0.0.itp"
        res = analyse(d, a.gromacs, a.temperature, lj_itp, out)
        all_results.append(res)
        print(json.dumps(res, indent=2)[:2000], flush=True)

    (out / "t0_gradient_support.json").write_text(json.dumps(all_results, indent=2) + "\n")
    print(f"[t0] wrote {out / 't0_gradient_support.json'}")


if __name__ == "__main__":
    main()
