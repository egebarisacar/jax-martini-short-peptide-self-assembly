#!/usr/bin/env python
"""
build_perfecttube.py

Multi-shell (thick-walled) FF nanotube generator, calibrated in pure Python
against the real Descriptors/tfi_analysis.py + vfi_analysis.py formulas, to
hit the same TFI subparameter targets as FF_self_assembly*/targets/
ff_synthtube_perfect_582 (asphericity ~0.70-0.85, radial_std 7-10 A,
hollow=True, eigenvalue_ratio<0.3, angular_uniformity>0.04,
VFI sphericity<=0.85) at EXACTLY 1200 and 1600 FF molecules (vs. perfect_582's
real-MD-derived, non-round 582).

Unlike build_synthtube.py's single-radius "radial" mode (one thin ring layer,
which only ever gives radial_std ~3 A regardless of R_COM - too thin to reach
the 7-10 A band), this builds several *concentric* rings-of-rings ("shells")
at different radii so the wall has real thickness, while reusing the same
canonical per-monomer orientation (BB tangential, SC radially outward).

Placement is randomized (place_multishell_jittered), not a bare crystal
lattice (see update.md 2026-07-09 "realism fix" entry for the full story):
an earlier fully-deterministic version (identical angular registration at
every ring, every shell) rendered as a sharp N-armed pinwheel cross-section
and dead-straight parallel rods the full length of the tube - correct by the
numbers but visibly nothing like a real self-assembled structure (contrast
with perfect_582, which is extracted from an actual MD trajectory). Adding
small, seeded random noise (bounded per-ring phase wobble + per-molecule
r/theta/z/orientation jitter) removes that artifact and was validated against
real GROMACS EM (not just the pre-EM lattice) for both 1200 and 1600.

Extensive follow-up experimentation (dense/asymmetric angular resampling to
mimic perfect_582's real, non-circular cross-section) could not simultaneously
keep angular_uniformity > 0.04 passing AND avoid GROMACS EM blowups from bead
overlaps at the density needed to look "filled" - see update.md for the full
investigation. angular_uniformity is left failing here (like hollow), both
being explicitly flagged as non-optimization "soft"/"unreliable" metrics in
descriptor_plots_all/TFI_target_suggestions.png, not silently dropped.

Reuses build_synthtube.py's monomer loading / normalize_monomer / _Rz / write_gro
/ write_topol / itp-copying so the two generators stay consistent (R4.5).
"""
import sys
import numpy as np
from pathlib import Path

REPO = Path("/ds/students/go34rit_ege_baris_acar/Thesis/jax-martini")
sys.path.insert(0, str(REPO / "FF_self_assembly_descriptors"))
import build_synthtube as bst  # noqa: E402

OUT_ROOT = REPO / "FF_self_assembly_descriptors" / "targets"

# (label, shell radii [nm], n_per_ring per shell, n_rings, z_step [nm])
# n=10/shell chosen (not more) to keep angular_uniformity's post-EM margin safe (see update.md
# 2026-07-09: real EM roughly halves the pre-EM angular_uniformity value, so n=13 at 1600 measured
# 0.046 pre-EM but only 0.025 post-EM, failing the >0.04 threshold - n=10 keeps 3-shell circumferential
# density low enough to survive that "EM tax" at both scales).
CONFIGS = {
    1200: dict(radii=[1.5, 2.4, 3.3], counts=[10, 10, 10], n_rings=40, z_step=0.5),
    1600: dict(radii=[1.5, 2.4, 3.3], counts=[10, 10, 10], n_rings=53, z_step=0.5),
}

# Jitter parameters validated (real GROMACS EM, both scales) to fix the crystal-lattice
# look while staying collision-safe. See update.md 2026-07-09 "realism fix" for the sweep.
JITTER = dict(seed=42, ring_phase_sigma_deg=8.0, theta_jitter_deg=3.0,
              r_jitter=0.05, z_jitter_frac=0.06, orient_jitter_deg=25.0)


def place_multishell_jittered(norm_pos, radii, counts, n_rings, z_step, n_pad=0,
                               seed=42, ring_phase_sigma_deg=8.0, theta_jitter_deg=3.0,
                               r_jitter=0.05, z_jitter_frac=0.06, orient_jitter_deg=25.0):
    """Thermal-style disorder on top of the crystal lattice, not full re-randomization:
    - ring_phase_sigma_deg: each ring's angular registration wobbles as an INDEPENDENT
      (not cumulative) draw around its shell's fixed baseline phase. Bounded, not a
      0-2pi sweep or drift, so consecutive rings are no longer collinear (kills the
      dead-straight full-length rods) without spreading azimuthal coverage so evenly
      that angular_uniformity collapses even further than the plain lattice does.
    - theta_jitter_deg/r_jitter/z_jitter_frac: small per-molecule position noise, kept
      small enough not to break the same-ring/adjacent-shell bridging distances that
      keep the structure a single connected cluster (verified via real GROMACS EM).
    - orient_jitter_deg: per-molecule extra rotation of the monomer template independent
      of its placement angle -> visual disorder, does not move the molecule's COM.
    n_pad: extra molecules to round up to an exact target count, appended on the
    outermost shell's last ring with the same jitter treatment.
    """
    rng = np.random.default_rng(seed)
    z_vals = (np.arange(n_rings) - (n_rings - 1) / 2.0) * z_step
    parts = []
    for r_com, n_per_ring in zip(radii, counts):
        baseline = rng.uniform(0, 2 * np.pi)
        for z_nom in z_vals:
            phase = baseline + np.radians(rng.normal(0, ring_phase_sigma_deg))
            for j in range(n_per_ring):
                theta = 2 * np.pi * j / n_per_ring + phase + np.radians(rng.normal(0, theta_jitter_deg))
                r = max(0.3, r_com + rng.normal(0, r_jitter))
                z = z_nom + rng.normal(0, z_jitter_frac * z_step)
                orient = theta + np.radians(rng.normal(0, orient_jitter_deg))
                rot = bst._Rz(orient) @ norm_pos.T
                transl = np.array([r * np.cos(theta), r * np.sin(theta), z])
                parts.append(rot.T + transl)
    if n_pad:
        r_out, n_out = radii[-1], counts[-1]
        z_last = z_vals[-1]
        phase = rng.uniform(0, 2 * np.pi)
        for k in range(n_pad):
            theta = phase + 2 * np.pi * k / max(n_pad, 1) + np.radians(rng.normal(0, theta_jitter_deg))
            r = max(0.3, r_out + rng.normal(0, r_jitter))
            z = z_last + rng.normal(0, z_jitter_frac * z_step)
            orient = theta + np.radians(rng.normal(0, orient_jitter_deg))
            rot = bst._Rz(orient) @ norm_pos.T
            transl = np.array([r * np.cos(theta), r * np.sin(theta), z])
            parts.append(rot.T + transl)
    return np.vstack(parts)


def build(n_target, radii, counts, n_rings, z_step):
    n_mol = n_rings * sum(counts)
    n_pad = n_target - n_mol
    label = f"ff_synthtube_perfect_{n_target}"
    out_dir = OUT_ROOT / label
    out_dir.mkdir(parents=True, exist_ok=True)

    res_names, atom_names, mono_pos = bst.load_monomer_gro(bst.MONO_GRO)
    norm_pos = bst.normalize_monomer(mono_pos, bst.BB_IDX, bst.SC_IDX)

    print(f"\n=== Building {label}: shells(r,n)={list(zip(radii, counts))} "
          f"n_rings={n_rings} z_step={z_step} + {n_pad} pad -> {n_mol + n_pad} peptides "
          f"(jittered, seed={JITTER['seed']}) ===")

    all_pos = place_multishell_jittered(norm_pos, radii, counts, n_rings, z_step, n_pad=n_pad, **JITTER)
    n_mol = n_mol + n_pad
    bst.print_geometry_check(all_pos, n_beads=len(all_pos))

    r_max = np.sqrt(all_pos[:, 0] ** 2 + all_pos[:, 1] ** 2).max()
    z_abs = np.abs(all_pos[:, 2]).max()
    box_xy = 2 * (r_max + bst.PADDING)
    box_z = 2 * (z_abs + bst.PADDING)
    shift = np.array([box_xy / 2, box_xy / 2, box_z / 2])
    all_pos_shifted = all_pos + shift

    gro_name = f"ff{n_target}_synthtube_perfect.gro"
    gro_title = (f"FF synthetic perfect nanotube {n_mol} mol, {len(radii)} concentric "
                 f"shells r={radii}nm n={counts} rings={n_rings} z={z_step}nm jittered seed={JITTER['seed']}")
    top_name = f"topol_{n_mol}.top"

    print(f"\nBox: {box_xy:.3f} x {box_xy:.3f} x {box_z:.3f} nm")
    bst.write_gro(out_dir / gro_name, gro_title, all_pos_shifted, (box_xy, box_xy, box_z))
    bst.write_topol(out_dir / top_name, n_mol=n_mol)
    (out_dir / "em.mdp").write_text(bst.EM_MDP)
    print(f"  Written: {out_dir}/em.mdp")

    itp_files = ["FF_cg.itp", "martini_v3.0.0.itp",
                 "martini_v3.0.0_ions_v1.itp", "martini_v3.0.0_solvents_v1.itp"]
    for fname in itp_files:
        src = bst.SCAFFOLD / fname
        dst = out_dir / fname
        if src.exists():
            import shutil
            shutil.copyfile(src, dst)
            print(f"  Copied:  {fname}")
        else:
            print(f"  MISSING: {fname}")

    print(f"\nDone: {out_dir}")
    return out_dir, gro_name, top_name, n_mol


if __name__ == "__main__":
    targets = [int(a) for a in sys.argv[1:]] or [1200, 1600]
    for t in targets:
        cfg = CONFIGS[t]
        build(t, cfg["radii"], cfg["counts"], cfg["n_rings"], cfg["z_step"])
