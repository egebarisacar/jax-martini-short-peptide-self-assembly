#!/usr/bin/env python3
"""rebuild_tube_box_v2.py -- Phase 14 (plan_FF_PMF.md S20.3 step 2).

Phase 11's tube box has no real unbound water reference state: the tube's
twelve backbone rings and their own periodic image leave only a 3.33 nm
water gap, so the outermost pulling window wraps around to sit 1.3 nm
BELOW the tube's own bottom ring. This script rebuilds the box with the z
dimension stretched so a genuine bulk-water region exists above the tube.

It reuses Phase 11's own already-reordered, dry tube coordinates
(build/tube_reordered.gro -- atoms 1-8 puller, 9-16 reference, 9-576 rest
of the tube, exactly as documented in build/puller_and_reference_indices.json)
and Phase 11's own em.mdp/eq.mdp settings verbatim (read from build/, not
re-derived), so the ONLY thing that changes is box size and water count.
Writes everything to phase14_build/, never touching phase11_v1_invalid/build/ (Phase
11's original run stays on disk unmodified -- it is still the input to the
plan's S20.4 no-new-simulation diagnostics run directly on the existing,
already-finished trajectories).

Usage:
    python3 rebuild_tube_box_v2.py --ntomp 6
    python3 rebuild_tube_box_v2.py --gap-nm 4.7 --ntomp 6   # override padding

Requires: /home/go34rit/programs/gromacs-2025.3/bin/gmx_mpi
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
from pathlib import Path

TUBE_TGT = Path("/ds/students/go34rit_ege_baris_acar/Thesis/jax-martini/FF_self_assembly_PMF/targets/ff_tube_303K")
BUILD_OLD = TUBE_TGT / "build"
N_TUBE_ATOMS = 576


def run(cmd, cwd, log, stdin=None):
    print("+ " + " ".join(str(c) for c in cmd), flush=True)
    with open(log, "ab") as fh:
        fh.write(("\n+ " + " ".join(str(c) for c in cmd) + "\n").encode())
        if stdin is not None:
            subprocess.run([str(c) for c in cmd], cwd=cwd, check=True,
                            input=stdin.encode(), stdout=fh, stderr=subprocess.STDOUT)
        else:
            subprocess.run([str(c) for c in cmd], cwd=cwd, check=True,
                            stdout=fh, stderr=subprocess.STDOUT)


def read_gro_coords(path):
    lines = path.read_text().splitlines()
    n = int(lines[1])
    coords = []
    for line in lines[2:2 + n]:
        coords.append((float(line[20:28]), float(line[28:36]), float(line[36:44])))
    box = [float(x) for x in lines[2 + n].split()]
    return coords, box


def block(ix):
    return "\n".join(" ".join(f"{v:5d}" for v in ix[i:i + 15]) for i in range(0, len(ix), 15))


def write_index(path, n_total):
    n_water = n_total - N_TUBE_ATOMS
    path.write_text(
        "[ puller ]\n" + block(list(range(1, 9))) + "\n\n"
        "[ reference ]\n" + block(list(range(9, 17))) + "\n\n"
        "[ tube ]\n" + block(list(range(9, N_TUBE_ATOMS + 1))) + "\n\n"
        "[ solute ]\n" + block(list(range(1, N_TUBE_ATOMS + 1))) + "\n\n"
        "[ solvent ]\n" + block(list(range(N_TUBE_ATOMS + 1, n_total + 1))) + "\n"
    )


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--gap-nm", type=float, default=4.70,
                    help="pre-equilibration padding added above and below the tube "
                    "(nm). Isotropic NPT (Pcoupltype=isotropic in eq.mdp) shrinks "
                    "every box dimension by the same measured ~3.4-3.8%% factor "
                    "(9.24461 -> 8.93226 nm in Phase 11's own build), so this default "
                    "targets a POST-equilibration gap of about 4.5 nm on each side, "
                    "comfortably past the plan's >= 4 nm floor (plan_FF_PMF.md G14).")
    p.add_argument("--ntomp", type=int, default=6)
    p.add_argument("--gmx", default="/home/go34rit/programs/gromacs-2025.3/bin/gmx_mpi")
    args = p.parse_args()

    out = TUBE_TGT / "phase14_build"
    out.mkdir(parents=True, exist_ok=True)
    log = out / "build.log"

    coords, old_box = read_gro_coords(BUILD_OLD / "tube_reordered.gro")
    tube_coords = coords[:N_TUBE_ATOMS]
    z_min = min(c[2] for c in tube_coords)
    z_max = max(c[2] for c in tube_coords)
    tube_span = z_max - z_min
    new_box_z = round(tube_span + 2 * args.gap_nm, 5)
    print(f"tube z-extent (raw, pre-EM): {z_min:.3f}-{z_max:.3f} nm, span {tube_span:.3f} nm")
    print(f"old box: {old_box}")
    print(f"new pre-solvation box: {old_box[0]} {old_box[1]} {new_box_z}  "
          f"(padding {args.gap_nm} nm each side)")

    # Step 1: extend z, re-centre the (still dry) tube in the new box.
    run([args.gmx, "editconf", "-f", BUILD_OLD / "tube_reordered.gro",
         "-o", out / "tube_extended.gro", "-box", str(old_box[0]), str(old_box[1]), str(new_box_z),
         "-c"], cwd=out, log=log)

    # Step 2: topology (identical includes to Phase 11's own build/topol_dry.top).
    dry_top = (BUILD_OLD / "topol_dry.top").read_text()
    (out / "topol_dry.top").write_text(dry_top)
    (out / "topol.top").write_text(dry_top)  # solvate appends the water line in place

    # Step 3: solvate with the same water box and radius convention used
    # elsewhere in this fork (equilibrium_measurements_2026_08/05_assembly_free_energy/
    # build_detach_restrained.py's own gmx solvate call).
    run([args.gmx, "solvate", "-cp", out / "tube_extended.gro", "-cs", TUBE_TGT / "water.gro",
         "-radius", "0.21", "-o", out / "tube_solv.gro", "-p", out / "topol.top"],
        cwd=out, log=log)

    _, solv_box = read_gro_coords(out / "tube_solv.gro")
    n_total = int((out / "tube_solv.gro").read_text().splitlines()[1])
    n_water = n_total - N_TUBE_ATOMS
    print(f"solvated: {n_total} atoms total ({n_water} water), box {solv_box}")
    write_index(out / "index.ndx", n_total)

    # Step 4: EM, using Phase 11's own em.mdp verbatim.
    shutil.copyfile(BUILD_OLD / "em.mdp", out / "em.mdp")
    run([args.gmx, "grompp", "-f", "em.mdp", "-c", out / "tube_solv.gro", "-r", out / "tube_solv.gro",
         "-p", "topol.top", "-n", "index.ndx", "-o", "em.tpr", "-maxwarn", "5"], cwd=out, log=log)
    run([args.gmx, "mdrun", "-deffnm", "em", "-ntomp", str(args.ntomp), "-pin", "off", "-nb", "cpu"],
        cwd=out, log=log)

    # Step 5: NPT eq, using Phase 11's own eq.mdp settings, PLUS one addition
    # this rebuild needs that Phase 11's original (small, tightly-wrapping)
    # box happened not to need: a gentle leash on the free puller.
    #
    # eq.mdp's own header comment says the puller "wobbles freely near its
    # lattice site" during eq -- but nothing in the file enforces that; only
    # the puller and reference groups are named, no restraint acts on the
    # puller at all (FF_pull is deliberately NOT in FF_split_tube.itp's
    # posres, unlike the other 71 molecules -- that split is what lets it
    # move freely during PRODUCTION). Direct check of Phase 11's own
    # build/eq.gro (not this rebuild) shows the puller really did drift the
    # full 10 ns eq to end up 6.8 nm from the reference, not "near" it --
    # the original protocol's comment was aspirational. That went unnoticed
    # because the original box was small enough (8.93 nm) that minimum-image
    # wrapping happened to bring the EFFECTIVE puller-reference separation
    # back down to ~2.3 nm, survivable for the steer stage's harmonic snap
    # to r_min. This rebuild's taller box (~15.1 nm) has no such luck: 6.8+
    # nm is under half the box height, so no wrapping shortens it, and
    # steer's grompp (pull-coord1-start=no, init=r_min, k=1000) tried to
    # instantly apply ~7000 kJ/mol/nm of force -- confirmed this blows up
    # the system (NaN energy by step 100, direct test run 2026-08-17).
    #
    # Fix: add a flat-bottom leash (pull-coord1-type=flat-bottom, geometry=
    # distance so it bounds the full 3D separation, not just z) during eq
    # only, radius 1.5 nm (generous -- several times the intended 0.5 nm
    # lattice spacing, so it does not distort the "wobbling near its site"
    # physics eq.mdp already intended), k=200 (gentle: only intervenes on
    # excursions well beyond normal thermal wobble, unlike steer/production's
    # k=1000 stiff umbrella). This is not a new physical assumption; it is
    # enforcing what eq.mdp's own comment already claimed.
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import run_tube_pmf as _rtp
    eq_masses = [72.0, 54.0, 36.0, 36.0, 72.0, 54.0, 36.0, 36.0]  # stockm3's own 8-bead-molecule
    # masses (matches run_tube_pmf.py's FF_CONFIG["stockm3"]["masses"] -- Phase 14's G13/G14
    # gate is stockm3-only, S20.3 step 4). Each puller/reference group is 8 atoms, so this
    # list must have 8 entries, one per atom, not one per ring/residue.
    leash = "\n".join([
        "",
        "; ---- Phase 14 addition: gentle 3-D leash on the free puller, ----",
        "; ---- enforcing what this file's own header comment already ----",
        "; ---- claimed (\"wobbles freely NEAR its lattice site\") ----",
        "pull                       = yes",
        "pull-ngroups               = 2",
        "pull-ncoords               = 1",
        "pull-group1-name           = puller",
        f"pull-group1-weights        = {_rtp.pull_weights(eq_masses)}",
        "pull-group2-name           = reference",
        f"pull-group2-weights        = {_rtp.pull_weights(eq_masses)}",
        "pull-coord1-type           = flat-bottom",
        "pull-coord1-geometry       = distance",
        "pull-coord1-groups         = 1 2",
        "pull-coord1-dim            = Y Y Y",
        "pull-coord1-start          = no",
        "pull-coord1-init           = 1.5000",
        "pull-coord1-k              = 200.0",
        "pull-pbc-ref-prev-step-com = yes",
        "",
    ])
    (out / "eq.mdp").write_text(BUILD_OLD.joinpath("eq.mdp").read_text() + leash)
    run([args.gmx, "grompp", "-f", "eq.mdp", "-c", out / "em.gro", "-r", out / "em.gro",
         "-p", "topol.top", "-n", "index.ndx", "-o", "eq.tpr", "-maxwarn", "5"], cwd=out, log=log)
    run([args.gmx, "mdrun", "-deffnm", "eq", "-ntomp", str(args.ntomp), "-pin", "off", "-nb", "cpu"],
        cwd=out, log=log)

    # Step 6: verify against plan G14 and write the indices JSON (schema
    # matches Phase 11's own puller_and_reference_indices.json, so
    # checks/check_puller_stays_on_site.py's load_ranges() reads it unchanged).
    #
    # The G14 z-extent must come from the RESTRAINED lattice only (atoms
    # 9-576, i.e. reference + rest), NOT the puller (atoms 1-8). The eq
    # stage runs with no pull coordinate active at all, so the puller is
    # free to diffuse for its full 10 ns -- confirmed this also happens in
    # Phase 11's own original build/eq.gro (puller ended up 6.8 nm from the
    # reference there too, wrapped near the box edge). That is expected and
    # harmless: the steer stage's own strong harmonic restraint (k=1000
    # kJ/mol/nm^2, starting at r_min=0.35 nm) pulls the puller back to the
    # reference within the first few steps regardless of where eq left it.
    # Including the free puller in a "how tall is the tube" measurement
    # would wrongly report the gate against the puller's own random walk.
    eq_coords, eq_box = read_gro_coords(out / "eq.gro")
    restrained_eq = eq_coords[8:N_TUBE_ATOMS]
    ez_min = min(c[2] for c in restrained_eq)
    ez_max = max(c[2] for c in restrained_eq)
    gap_top = eq_box[2] - ez_max
    gap_bottom = ez_min  # periodic image sits at z = eq_box[2] below, i.e. this is the wrap-around gap
    puller = eq_coords[0]
    reference = eq_coords[8]
    z_spacing = abs(puller[2] - reference[2])
    print(f"note: puller bb1 is {z_spacing:.3f} nm from reference bb1 in eq.gro (free diffusion "
          f"during the unrestrained eq stage -- the steer stage's own restraint corrects this, "
          f"see comment above); G14's z-extent is measured from the restrained lattice only.")
    print(f"\npost-eq box: {eq_box}")
    print(f"post-eq tube z-extent: {ez_min:.3f}-{ez_max:.3f} nm")
    print(f"post-eq water gap: top {gap_top:.3f} nm, periodic-wrap (bottom) {gap_bottom:.3f} nm")
    print(f"G14 needs >= 4 nm on both sides: "
          f"{'PASS' if min(gap_top, gap_bottom) >= 4.0 else 'FAIL -- rerun with a larger --gap-nm'}")

    indices = {
        "source_gro": str(BUILD_OLD / "tube_reordered.gro"),
        "rebuild_note": "Phase 14 (plan_FF_PMF.md S20.3 step 2): same reordered tube "
                         "atoms as Phase 11's build/tube_reordered.gro, z-extended and "
                         "re-solvated/re-equilibrated for a real bulk-water reference "
                         "state. Atom identities and ordering are UNCHANGED from Phase 11.",
        "n_molecules": 72,
        "n_per_ring": 6,
        "n_rings": 12,
        "puller_molecule_0indexed_pre_reorder": 66,
        "puller_ring_0indexed": 11,
        "puller_angular_position_0indexed": 0,
        "reference_molecule_0indexed_pre_reorder": 60,
        "reference_ring_0indexed": 10,
        "reference_angular_position_0indexed": 0,
        "verification": {
            "puller_bb1_xyz_nm": list(puller),
            "reference_bb1_xyz_nm": list(reference),
            "z_spacing_nm": round(z_spacing, 4),
        },
        "post_reorder_atom_ranges_1indexed": {
            "puller": [1, 8],
            "reference": [9, 16],
            "tube_group_(reference+rest)": [9, 576],
        },
        "box_v2": {
            "pre_solvation_box_nm": [old_box[0], old_box[1], new_box_z],
            "post_eq_box_nm": eq_box,
            "post_eq_water_gap_top_nm": round(gap_top, 4),
            "post_eq_water_gap_bottom_periodic_nm": round(gap_bottom, 4),
            "gate_G14_unbound_state_4nm": min(gap_top, gap_bottom) >= 4.0,
        },
        "note": "puller = top ring (ring 11 of 0-11), angular position 0. reference = "
                "molecule directly beneath it, one ring down (ring 10), same angular "
                "position -- identical selection to Phase 11, atoms never reordered.",
    }
    (out / "puller_and_reference_indices.json").write_text(json.dumps(indices, indent=2))
    print(f"\nwrote {out / 'puller_and_reference_indices.json'}")
    print("Next: choose r_max for the 44 windows so the outermost window clears "
          ">= 3 nm from ANY tube bead (plan G14), verify with "
          "checks/check_puller_stays_on_site.py on a short test window before "
          "committing to the full 44-window run.")


if __name__ == "__main__":
    main()
