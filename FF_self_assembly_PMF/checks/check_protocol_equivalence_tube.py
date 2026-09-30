#!/usr/bin/env python3
"""Gate: protocol-equivalence check for Phase 11's tube target -- BLOCKING
(plan_FF_PMF.md Phase 11 Phase A.3: "require 0 mismatches before
running anything").

Sibling of check_protocol_equivalence.py / check_protocol_equivalence_80mer.py,
same method. Reference: PMF_prework/before_the_optimizer/published_bead_swaps/umbrella_windows/stock/windows/w0p65/umb.mdp,
an ACTUAL, already-existing, already-validated production window mdp built by
this same directory's run_dimer_pmf_sbeads.py -- the steer-then-extract-frames
methodology before_the_optimizer/fork_design_checks/run_tube_pmf.py explicitly reuses for the tube
(gen_vel=True per window, no per-window eq/cpt to inherit velocities from --
different from opt_wet_m3.py's own per-resample frozen-bank pipeline, which is
why templates/ff_md.mdp is NOT the right reference here).

Generated: run_tube_pmf.py's own write_mdp(), called exactly as stage_windows()
calls it for a representative window, so this check has no dependency on
actually running anything.

If this fails: fix before_the_optimizer/fork_design_checks/run_tube_pmf.py, never adjust the check.
"""
import sys
import tempfile
from pathlib import Path

FORK = Path(__file__).resolve().parent.parent
REPO = FORK.parent
sys.path.insert(0, str(REPO / "before_the_optimizer/fork_design_checks"))

REFERENCE_MDP = REPO / "PMF_prework" / "before_the_optimizer" / "published_bead_swaps" / "umbrella_windows" / "stock" / "windows" / "w0p65" / "umb.mdp"

MUST_MATCH_KEYS = [
    "dt", "Pcoupl", "Pcoupltype", "tau_p", "compressibility", "ref_p",
    "tcoupl", "tau_t", "tc-grps", "ref_t",
    "rcoulomb", "epsilon_r", "epsilon_rf", "vdw_type", "vdw-modifier", "rvdw",
    "coulombtype", "cutoff-scheme", "nstlist", "ns_type", "pbc", "verlet-buffer-tolerance",
    "lincs_order", "lincs_iter", "constraint_algorithm",
    "pull", "pull-ngroups", "pull-ncoords",
    "pull-coord1-type", "pull-coord1-start", "pull-coord1-rate", "pull-coord1-k",
    "pull-pbc-ref-prev-step-com", "pull-coord1-groups",
    "gen_vel", "gen_temp", "nstenergy",
]

# Window-specific, not protocol-defining -- deliberately excluded. "continuation"
# is absent (defaults to "no") in the reference but set explicitly to "no" in
# the tube mdp -- semantically identical, not a real difference.
NOT_COMPARED_KEYS = {"pull-coord1-init", "nsteps", "nstxout-compressed", "pull-nstxout", "pull-nstfout",
                      "gen_seed", "continuation"}

# Every intentional protocol difference from the reference, with its reason.
# Nothing outside this set may differ among the keys both files define.
# (pull-group1/2-weights are NOT listed: both systems use stock-M3 masses, so
# the 1/m_i weight strings come out numerically identical -- confirmed, not
# assumed.)
EXPECTED_DIFFERENCES = {
    "pull-group1-name": "puller vs molA -- one named molecule, not a generic split",
    "pull-group2-name": "reference vs molB -- one named lattice neighbour, not the rest of the tube",
    "pull-coord1-geometry": "direction vs distance -- Phase 11 Phase A.2b/A.3: a molecule pulled off a "
                             "flat growth face along a fixed axis, not a free 3-D separation",
    "pull-coord1-dim": "N N Y vs Y Y Y -- direction geometry, tube axis only, lateral movement must not "
                        "contribute (Phase 11 Phase A.3)",
    "pull-coord1-vec": "present here (tube axis 0 0 1), absent in the dimer -- required by geometry=direction",
    "refcoord-scaling": "com, absent in the dimer protocol -- required here because FF_split_tube.itp's "
                         "[position_restraints] are absolute-coordinate restraints under pressure "
                         "coupling (grompp WARNING otherwise, found and fixed live during Phase 11 A.1)",
}


def parse_mdp_text(text):
    values = {}
    for line in text.splitlines():
        line = line.split(";")[0].strip()
        if not line or "=" not in line:
            continue
        key, _, value = line.partition("=")
        values[key.strip()] = value.strip()
    return values


def build_tube_mdp(tmp_dir):
    import run_tube_pmf as t
    out_path = tmp_dir / "tube.mdp"
    t.write_mdp(
        out_path, nsteps=1250000, masses=t.FF_CONFIG["stockm3"]["masses"],
        init_nm=1.0, rate=0.0, k=1000.0, nstout=1000, gen_vel=True, nstxout_compressed=1000,
    )
    return parse_mdp_text(out_path.read_text())


def main():
    reference = parse_mdp_text(REFERENCE_MDP.read_text())
    with tempfile.TemporaryDirectory() as tmp:
        tube = build_tube_mdp(Path(tmp))

    mismatches = []
    for key in MUST_MATCH_KEYS:
        ref_val = reference.get(key)
        tube_val = tube.get(key)
        if ref_val != tube_val:
            mismatches.append(f"MUST-MATCH key {key!r} differs: P*={ref_val!r} vs tube={tube_val!r}")

    unexplained = []
    all_keys = set(reference) | set(tube)
    for key in all_keys:
        if key in MUST_MATCH_KEYS or key in EXPECTED_DIFFERENCES or key in NOT_COMPARED_KEYS:
            continue
        if reference.get(key) != tube.get(key):
            unexplained.append(f"UNEXPECTED difference in {key!r}: P*={reference.get(key)!r} vs tube={tube.get(key)!r}")

    for key in EXPECTED_DIFFERENCES:
        if key not in reference and key not in tube:
            unexplained.append(f"Expected-difference key {key!r} present in NEITHER file (stale entry?)")
        elif reference.get(key) == tube.get(key):
            unexplained.append(f"Expected-difference key {key!r} is actually IDENTICAL ({reference.get(key)!r}) "
                                "-- remove it from EXPECTED_DIFFERENCES or find the real difference")

    print(f"Reference: {REFERENCE_MDP}")
    print(f"MUST-MATCH keys checked: {len(MUST_MATCH_KEYS)}")
    print(f"Documented expected differences: {len(EXPECTED_DIFFERENCES)}")
    print()
    if mismatches:
        print("MISMATCHES (must be zero):")
        for m in mismatches:
            print(f"  {m}")
    if unexplained:
        print("UNEXPLAINED DIFFERENCES (must be zero):")
        for u in unexplained:
            print(f"  {u}")
    if not mismatches and not unexplained:
        print("All MUST-MATCH keys identical; every remaining difference is on the documented list.")

    ok = not mismatches and not unexplained
    print()
    print(f"Gate: protocol equivalence (tube) -- {'PASS' if ok else 'FAIL'}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
