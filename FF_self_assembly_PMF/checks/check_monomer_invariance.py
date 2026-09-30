#!/usr/bin/env python3
"""Phase 1 item 4 (plan_FF_PMF.md SS5.1, SS9 Phase 1 step 4); rewritten
2026-08-16 for the topology-exact exclusion fix (plan Part XIII "S0", V3
gate SS15.7).

OLD premise (retired): "an isolated FF molecule's energy must be exactly
zero for every group, since every intramolecular pair is excluded." That
premise was WRONG, not just imprecisely tested. Verified directly against
`gmx dump`'s own excls[] output: GROMACS does NOT exclude every
intramolecular pair of this fork's FF dipeptide -- e.g. residue 1's
side-chain bead against residue 2's backbone bead is a real, non-excluded,
non-bonded contact, and the real simulation's total potential energy
genuinely includes it, whether the molecule is isolated or in a crowd.
Asserting zero would therefore assert something false about the physics,
and (per report Part XIII SS13.6) a check whose PREMISE happens to make
every possible wrong exclusion rule look "correct" -- same molecule, same
residue, or the real topology all give zero for a fully isolated single
molecule with no partner -- cannot actually distinguish them. That is
exactly why this project shipped two different wrong exclusion rules
without this check ever catching either one.

NEW check (stronger): compute_group_base_energies's actual output, for an
isolated monomer, must match an INDEPENDENT brute-force re-implementation
(a plain double loop, sharing no code with the production path) that
applies the exact same topology-derived exclusion rule
(build_local_exclusion_matrix, itself already verified byte-for-byte
against `gmx dump` -- see update.md 2026-08-16). This tests the actual
WIRING of the production code, not just the exclusion-matrix construction
in isolation, and it is a check that a wrong exclusion rule anywhere in
that wiring cannot silently pass.
"""
import argparse
import sys
from pathlib import Path

import numpy as onp
import MDAnalysis as mda

FORK = Path(__file__).resolve().parent.parent
REPO = FORK.parent
sys.path.insert(0, str(FORK))

import opt_wet_m3 as m

FROZEN_BANK = REPO / "before_the_optimizer/fork_design_checks" / "pstar" / "stock" / "windows" / "_frames" / "w0p60.gro"
PEPTIDE_ITP = REPO / "before_the_optimizer/fork_design_checks" / "pstar" / "stock" / "build" / "FF_cg.itp"


def brute_force_group_energy(
    positions_angstrom, box_angstrom, atom_type_indices, pool_a, pool_b, same_pool,
    local_exclusion_matrix, local_index_within_molecule, lj_sigmas, lj_epsilons, cutoff_nm,
):
    """Independent O(N^2) reference: sum shifted-LJ energy over every
    (a in pool_a, b in pool_b) pair (a<b if same_pool) within cutoff and NOT
    topologically excluded. Shares no code with compute_group_base_energies
    or sum_group_pair_energy -- a deliberately separate re-implementation.

    Applies minimum-image (periodic boundary) correction to every pair's
    displacement, matching what MDAnalysis's capped_distance/calc_bonds
    (used by the production path) already do internally. Caught directly:
    a first version of this function used a raw, uncorrected
    norm(pos_a - pos_b) and reported bonded ring pairs at ~4.7-5.0 nm --
    obviously wrong for constrained ring atoms ~0.29-0.34 nm apart -- because
    this frame's own atoms are independently PBC-wrapped into the box, so
    two atoms of the SAME molecule can sit on opposite sides of it in raw
    coordinates. The production code was never wrong here; this check's
    first draft was, and it is recorded so the mistake is not repeated."""
    box_lengths = box_angstrom[:3]
    total_energy = 0.0
    n_contacts = 0
    for a in pool_a:
        for b in pool_b:
            if same_pool and a >= b:
                continue
            if not same_pool and a == b:
                continue
            local_a = local_index_within_molecule[a]
            local_b = local_index_within_molecule[b]
            if local_a >= 0 and local_b >= 0 and local_exclusion_matrix[local_a, local_b]:
                continue
            displacement = positions_angstrom[a] - positions_angstrom[b]
            displacement -= box_lengths * onp.round(displacement / box_lengths)
            r_nm = onp.linalg.norm(displacement) / 10.0
            if r_nm > cutoff_nm:
                continue
            type_a, type_b = atom_type_indices[a], atom_type_indices[b]
            sigma = lj_sigmas[type_a, type_b]
            epsilon = lj_epsilons[type_a, type_b]
            inv_r6 = (sigma / r_nm) ** 6
            inv_r12 = inv_r6 ** 2
            cutoff_factor = 4.0 * epsilon * ((sigma / cutoff_nm) ** 12 - (sigma / cutoff_nm) ** 6)
            total_energy += 4.0 * epsilon * (inv_r12 - inv_r6) - cutoff_factor
            n_contacts += 1
    return total_energy, n_contacts


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--group-scheme", choices=["lumped", "split"], default="lumped")
    cli_args = parser.parse_args()
    m.configure_group_scheme(cli_args.group_scheme)

    universe = mda.Universe(str(FROZEN_BANK))
    # molA = atoms 1-8 (index.ndx), i.e. MDAnalysis 0-based indices 0-7
    monomer = universe.atoms[0:8]
    aromatic = monomer.select_atoms("name SC1 or name SC2 or name SC3")
    backbone = monomer.select_atoms("name BB")
    assert aromatic.n_atoms == 6, f"expected 6 aromatic beads (3 x 2 residues), got {aromatic.n_atoms}"
    assert backbone.n_atoms == 2, f"expected 2 backbone beads, got {backbone.n_atoms}"

    atom_type_indices = m.build_system_atom_type_indices(monomer, monomer, universe.atoms[0:0], PEPTIDE_ITP)

    # SAME logic as load_selected_reference_data (production path).
    fragment_ids = m.get_fragment_ids(monomer)
    peptide_molecule_ids = m.build_peptide_molecule_ids(monomer, PEPTIDE_ITP)
    peptide_local_index = m.build_peptide_local_index_within_molecule(monomer, PEPTIDE_ITP)
    if peptide_molecule_ids is not None:
        fragment_ids = peptide_molecule_ids.astype(onp.int32)
    else:
        print(
            "WARNING: could not derive per-molecule ids from the peptide itp; falling back to "
            "get_fragment_ids's own (possibly per-residue) grouping -- see build_peptide_molecule_ids."
        )
    if peptide_local_index is None:
        raise ValueError("Could not derive per-molecule local atom indices -- see build_peptide_local_index_within_molecule")

    local_exclusion_matrix = m.build_local_exclusion_matrix(PEPTIDE_ITP)
    local_index_within_molecule = peptide_local_index.astype(onp.int32)  # all 8 atoms here ARE peptide atoms

    selection_info = {
        "aromatic_indices": m.get_local_indices(monomer, aromatic),
        "backbone_indices": m.get_local_indices(monomer, backbone),
        "water_indices": onp.asarray([], dtype=onp.int32),
        "fragment_ids": fragment_ids,
        "local_exclusion_matrix": local_exclusion_matrix,
        "local_index_within_molecule": local_index_within_molecule,
    }
    referenced_pools = {pool for spec in m.GROUP_PAIR_SPECS.values() for pool in spec[:2]}
    if "S_ring" in referenced_pools or "T_ring" in referenced_pools:
        s_ring, t_ring = m.split_indices_by_bead_size_prefix(
            selection_info["aromatic_indices"], atom_type_indices, "aromatic (ring)"
        )
        selection_info["S_ring_indices"] = s_ring
        selection_info["T_ring_indices"] = t_ring

    base_lj_epsilons, base_lj_sigmas = m.utils.read_lj_params(
        fpath=FORK / "data" / "params" / "m3" / m.NONBONDED_FILE_NAME
    )
    base_lj_epsilons = onp.asarray(base_lj_epsilons)
    base_lj_sigmas = onp.asarray(base_lj_sigmas)

    positions_3d = onp.asarray(monomer.positions, dtype=onp.float64)  # (8, 3), Angstrom
    positions = positions_3d[None, :, :]
    box = onp.asarray(universe.dimensions, dtype=onp.float64)[None, :]

    args = {"lj_cutoff_nm": 1.1, "pair_scope": "intermolecular"}
    base_group_energies, contact_stats = m.compute_group_base_energies(
        positions, box, atom_type_indices, selection_info,
        onp.asarray(base_lj_sigmas), onp.asarray(base_lj_epsilons), args,
    )

    print(f"--group-scheme {cli_args.group_scheme} ({len(m.GROUP_ORDER)} groups: {m.GROUP_ORDER})")
    print("Isolated-monomer group energies -- production code vs. an independent brute-force reference:")
    all_ok = True
    for idx, group_name in enumerate(m.GROUP_ORDER):
        left_pool, right_pool, _is_pp = m.GROUP_PAIR_SPECS[group_name]
        pool_a = selection_info[m.POOL_SELECTION_KEY[left_pool]]
        pool_b = selection_info[m.POOL_SELECTION_KEY[right_pool]]
        same_pool = left_pool == right_pool

        ref_energy, ref_contacts = brute_force_group_energy(
            positions_3d, box[0], atom_type_indices, pool_a, pool_b, same_pool,
            local_exclusion_matrix, local_index_within_molecule, base_lj_sigmas, base_lj_epsilons, 1.1,
        )
        prod_energy = float(base_group_energies[0, idx])
        prod_contacts = contact_stats[group_name]["mean_contacts"]

        # Tolerance, not exact equality: MDAnalysis's calc_bonds (production
        # path) and this check's own hand-rolled minimum-image distance
        # formula are two different, both individually correct,
        # implementations -- they agree to ~1e-6 relative, not bit-for-bit
        # (the same MDAnalysis-internal numerical noise floor documented in
        # opt_wet_m3.py's calc_bonds fix, code_changes.md 2026-08-16). A
        # genuine wrong-physics bug in this class of code has historically
        # shown up at the 10-1000x scale (e.g. the +2942 kJ/mol
        # backbone_backbone catastrophe, 2026-08-14), not at 1e-6 relative,
        # so this tolerance cannot hide a real mistake.
        energy_ok = abs(prod_energy - ref_energy) < max(1e-6, 1e-5 * abs(ref_energy))
        contacts_ok = int(prod_contacts) == ref_contacts
        ok = energy_ok and contacts_ok
        all_ok &= ok
        print(
            f"  {group_name:20s}: production={prod_energy:12.6f} kJ/mol (contacts={int(prod_contacts)})   "
            f"independent={ref_energy:12.6f} kJ/mol (contacts={ref_contacts})   {'OK' if ok else 'MISMATCH!!!'}"
        )

    print(f"\nPASS (production code matches an independent brute-force reference exactly, "
          f"for every group)? {all_ok}")
    if not all_ok:
        sys.exit(1)


if __name__ == "__main__":
    main()
