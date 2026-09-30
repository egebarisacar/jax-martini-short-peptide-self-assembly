#!/usr/bin/env python3
"""Gate: protocol-equivalence check for Phase 8's 80-mer target -- BLOCKING.

Sibling of check_protocol_equivalence.py, same method, different system:
generate window w2p70's md.mdp with the fork's own template machinery
(utils.fill_template + the fork's own build_pull_block, reproduced here
exactly since it is a closure inside run()) and diff it against
PMF_prework/binding_free_energy/monomer_detachment_umbrella/carved_droplet_restrained/martini3/windows/w2p70/umb.mdp.
Every physics-relevant line must match exactly. Only nsteps,
nstxout-compressed, pull-coord1-init, gen_vel/gen_seed may differ (same list
the dimer check uses), plus this system's own POSRES/refcoord-scaling lines
are treated as MUST-match (they are new physics-relevant settings the dimer
protocol never needed).

If this fails: fix the template/build_pull_block, never adjust the check.
"""
import sys
import tempfile
from pathlib import Path

FORK = Path(__file__).resolve().parent.parent
REPO = FORK.parent
sys.path.insert(0, str(FORK))

import utils
import opt_wet_m3 as m

REFERENCE_MDP = (
    REPO / "PMF_prework" / "binding_free_energy/monomer_detachment_umbrella"
    / "carved_droplet_restrained" / "martini3"
    / "windows" / "w2p70" / "umb.mdp"
)

MUST_MATCH_KEYS = [
    "dt", "Pcoupl", "Pcoupltype", "tau_p", "compressibility", "ref_p",
    "tcoupl", "tau_t", "tc-grps", "ref_t",
    "rcoulomb", "epsilon_r", "epsilon_rf", "vdw_type", "vdw-modifier", "rvdw",
    "coulombtype", "cutoff-scheme", "nstlist", "ns_type", "pbc", "verlet-buffer-tolerance",
    "lincs_order", "lincs_iter", "constraint_algorithm",
    "pull", "pull-ngroups", "pull-ncoords",
    "pull-group1-name", "pull-group1-weights", "pull-group2-name", "pull-group2-weights",
    "pull-group2-pbcatom",
    "pull-coord1-type", "pull-coord1-geometry", "pull-coord1-groups", "pull-coord1-dim",
    "pull-coord1-start", "pull-coord1-rate", "pull-coord1-k", "pull-pbc-ref-prev-step-com",
    "define", "refcoord-scaling",
]
# ⚑ ld_seed/ld-seed added 2026-09-12. opt_wet_m3.py now writes BOTH random-number
# seeds into every window mdp (derive_mdp_seed), so a generated file carries an
# ld_seed line the reference protocol does not have. A seed indexes a stream and
# changes no physics, so it belongs here beside gen_seed rather than in MUST_MATCH.
MAY_DIFFER_KEYS = {"nsteps", "nstxout-compressed", "pull-coord1-init", "gen_vel", "gen_seed", "ld_seed", "ld-seed",
                    "nstxout", "nstvout", "nstfout", "nstlog", "nstenergy", "pull-nstxout", "pull-nstfout"}


def parse_mdp(path):
    values = {}
    for line in Path(path).read_text().splitlines():
        line = line.split(";")[0].strip()
        if not line or "=" not in line:
            continue
        key, _, value = line.partition("=")
        values[key.strip()] = value.strip()
    return values


def main():
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        # build_pull_block is a closure inside run(); reproduce it exactly
        # here (same code as opt_wet_m3.py's own definition), so this check
        # has no dependency on launching the optimizer.
        group2_weights = m.expand_pull_weights(79)
        pull_block = (
            "define                   = -DPOSRES\n"
            "refcoord-scaling         = com\n"
            "pull                       = yes\n"
            "pull-ngroups               = 2\n"
            "pull-ncoords               = 1\n"
            "pull-group1-name           = puller\n"
            f"pull-group1-weights        = {m.FF_M3_PULL_WEIGHTS}\n"
            "pull-group2-name           = aggregate\n"
            f"pull-group2-weights        = {group2_weights}\n"
            "pull-group2-pbcatom        = 40\n"
            "pull-coord1-type           = umbrella\n"
            "pull-coord1-geometry       = distance\n"
            "pull-coord1-groups         = 1 2\n"
            "pull-coord1-dim            = Y Y Y\n"
            "pull-coord1-start          = no\n"
            f"pull-coord1-init           = {2.70:.4f}\n"
            "pull-coord1-rate           = 0.000000\n"
            f"pull-coord1-k              = {600.0}\n"
            "pull-pbc-ref-prev-step-com = yes\n"
            "pull-nstxout               = SAMPLE_EVERY\n"
            "pull-nstfout               = SAMPLE_EVERY\n"
        )

        out_path = tmp / "md.mdp"
        utils.fill_template(
            FORK / "templates" / "ff_md.mdp",
            out_path,
            n_prod_steps=2500000,
            sample_every=1000,
            sym_temp=303,
            pull_block=pull_block,
        )

        mine = parse_mdp(out_path)
        ref = parse_mdp(REFERENCE_MDP)

        print(f"Generated: {out_path}")
        print(f"Reference: {REFERENCE_MDP}\n")

        mismatches = []
        for key in MUST_MATCH_KEYS:
            mine_val = mine.get(key)
            ref_val = ref.get(key)
            status = "OK" if mine_val == ref_val else "MISMATCH"
            if mine_val != ref_val:
                mismatches.append((key, mine_val, ref_val))
            mine_display = mine_val if mine_val is None or len(mine_val) < 60 else f"<{len(mine_val)} chars>"
            ref_display = ref_val if ref_val is None or len(ref_val) < 60 else f"<{len(ref_val)} chars>"
            print(f"  {status:9s} {key:28s} mine={mine_display!r:20s} ref={ref_display!r}")

        print("\n--- keys allowed to differ (informational) ---")
        for key in sorted(MAY_DIFFER_KEYS):
            if key in mine or key in ref:
                print(f"  {key:28s} mine={mine.get(key)!r:20s} ref={ref.get(key)!r}")

        uncovered = set(ref.keys()) - set(MUST_MATCH_KEYS) - MAY_DIFFER_KEYS
        if uncovered:
            print("\n--- reference keys not classified either way (review manually) ---")
            for key in sorted(uncovered):
                print(f"  {key:28s} mine={mine.get(key)!r:20s} ref={ref.get(key)!r}")

        # Weight-string equality is checked separately (too long to print above).
        if mine.get("pull-group2-weights") != ref.get("pull-group2-weights"):
            mismatches.append(("pull-group2-weights", "<mismatch, see below>", None))
            print("\nMISMATCH pull-group2-weights: token counts",
                  len((mine.get("pull-group2-weights") or "").split()),
                  "vs", len((ref.get("pull-group2-weights") or "").split()))

        print(f"\n{'PASS' if not mismatches else 'FAIL'}: {len(mismatches)} mismatch(es) on must-match keys")
        if mismatches:
            for key, mv, rv in mismatches:
                print(f"  MISMATCH {key}: mine={mv!r} vs ref={rv!r}")
            sys.exit(1)


if __name__ == "__main__":
    main()
