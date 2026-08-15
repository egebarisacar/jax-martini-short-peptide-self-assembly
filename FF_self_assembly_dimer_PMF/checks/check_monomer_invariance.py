#!/usr/bin/env python3
"""Phase 1 item 4 (plan_FF_dimer_PMF.md SS5.1, SS9 Phase 1 step 4) -- assert
that an isolated FF monomer's potential energy is invariant under all four
group scales. The [exclusions] block in FF_cg.itp covers every intramolecular
pair, so our from-scratch grouped-LJ energy model must reproduce that: for a
single isolated molecule (one fragment, no partner, no water), every group's
base energy must be exactly zero regardless of pair_scope="intermolecular"
filtering -- i.e. scaling any of the four epsilons cannot change a monomer's
energy at all.
"""
import sys
from pathlib import Path

import numpy as onp
import MDAnalysis as mda

FORK = Path(__file__).resolve().parent.parent
REPO = FORK.parent
sys.path.insert(0, str(FORK))

import opt_wet_m3 as m

FROZEN_BANK = REPO / "preflight_dimer_pmf" / "pstar" / "stock" / "windows" / "_frames" / "w0p60.gro"
PEPTIDE_ITP = REPO / "preflight_dimer_pmf" / "pstar" / "stock" / "build" / "FF_cg.itp"


def main():
    universe = mda.Universe(str(FROZEN_BANK))
    # molA = atoms 1-8 (index.ndx), i.e. MDAnalysis 0-based indices 0-7
    monomer = universe.atoms[0:8]
    aromatic = monomer.select_atoms("name SC1 or name SC2 or name SC3")
    backbone = monomer.select_atoms("name BB")
    assert aromatic.n_atoms == 6, f"expected 6 aromatic beads (3 x 2 residues), got {aromatic.n_atoms}"
    assert backbone.n_atoms == 2, f"expected 2 backbone beads, got {backbone.n_atoms}"

    atom_type_indices = m.build_system_atom_type_indices(monomer, monomer, universe.atoms[0:0], PEPTIDE_ITP)

    selection_info = {
        "aromatic_indices": m.get_local_indices(monomer, aromatic),
        "backbone_indices": m.get_local_indices(monomer, backbone),
        "water_indices": onp.asarray([], dtype=onp.int32),
        "fragment_ids": onp.zeros(monomer.n_atoms, dtype=onp.int32),  # one fragment: an isolated monomer
    }

    base_lj_epsilons, base_lj_sigmas = m.utils.read_lj_params(
        fpath=FORK / "data" / "params" / "m3" / m.NONBONDED_FILE_NAME
    )

    positions = onp.asarray(monomer.positions, dtype=onp.float64)[None, :, :]
    box = onp.asarray(universe.dimensions, dtype=onp.float64)[None, :]

    args = {"lj_cutoff_nm": 1.1, "pair_scope": "intermolecular"}
    base_group_energies, contact_stats = m.compute_group_base_energies(
        positions, box, atom_type_indices, selection_info,
        onp.asarray(base_lj_sigmas), onp.asarray(base_lj_epsilons), args,
    )

    print("Isolated-monomer base group energies (must be exactly 0 for every group):")
    all_zero = True
    for idx, group_name in enumerate(m.GROUP_ORDER):
        value = float(base_group_energies[0, idx])
        contacts = contact_stats[group_name]["mean_contacts"]
        print(f"  {group_name:20s}: energy={value:.10f} kJ/mol, contacts={contacts}")
        if value != 0.0 or contacts != 0.0:
            all_zero = False

    print(f"\nPASS (all groups exactly zero -- energy invariant under all 4 scales)? {all_zero}")
    if not all_zero:
        sys.exit(1)


if __name__ == "__main__":
    main()
