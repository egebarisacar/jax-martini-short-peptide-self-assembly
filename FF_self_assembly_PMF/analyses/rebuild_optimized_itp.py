"""Rebuild martini_v3.0.0_optimized.itp from a finished run's log/group_scales.txt.

Promoted 2026-08-16 (plan_FF_PMF.md SS17.2) from an old session's /tmp scratchpad, where the entire
800-molecule held-out test procedure previously lived -- one cleanup away from being lost. Paths are
now derived from this script's own location (__file__), not a hardcoded absolute path, so the promotion
survives both the fork rename and the loss of /tmp.

--group-scheme aware (new, plan SS15/SS17.2): reads the run's own logged scheme from log/params.txt
(defaulting to "lumped" for runs from before --group-scheme existed) and configures opt_wet_m3's group
machinery to match, so a --group-scheme split run's nine scales are looked up against the nine split
names, not the five lumped ones. Without this, a split run's group_scales.txt keys would match NONE of
the (wrong) GROUP_ORDER, and the old code's tolerant "missing group -> 1.0" fallback would silently
write a STOCK Martini 3 force field labelled "optimized" -- a wrong-science failure with no error
message (important.md Q42.4). Guarded against here: if literally none of the active scheme's group
names appear in the run's own logged scales, this aborts loudly rather than defaulting everything to
1.0. (A partial mismatch -- e.g. phase6's log genuinely has no backbone_backbone entry, because that
group did not exist yet when phase6 ran -- is not an error; it is printed as a NOTE and that group is
treated as unscaled (1.0), exactly as before. Requiring a 100%% match would break rebuilding every
pre-2026-08-14 lumped-scheme run, contradicting this script's own regression test below.)

Usage: python rebuild_optimized_itp.py <run_dir> <dest_itp_path> [--peptide-itp PATH]

Regression check (run once after promoting): rebuilding dimer-2p-200iter-adagrad (formerly phase6-dimer-2p-200iter)
must reproduce that run's own test/inputs/martini_v3.0.0_optimized.itp byte-for-byte.
"""
import argparse
import ast
import re
import shutil
import sys
from pathlib import Path

FORK_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(FORK_DIR))
import numpy as onp
import opt_wet_m3 as m
import utils


def parse_last_iteration_scales(group_scales_path):
    text = Path(group_scales_path).read_text()
    # Blocks look like "Iteration N:\n{...}\n" -- take the last one.
    blocks = re.findall(r"Iteration (\d+):\s*\n(\{.*?\})\n", text, flags=re.S)
    if not blocks:
        raise ValueError(f"No 'Iteration N: {{...}}' blocks found in {group_scales_path}")
    last_iter, last_dict_text = blocks[-1]
    scales = ast.literal_eval(last_dict_text)
    return int(last_iter), scales


def read_group_scheme(params_path):
    if not Path(params_path).exists():
        return "lumped"
    text = Path(params_path).read_text()
    match = re.search(r"^group_scheme:\s*(\S+)\s*$", text, flags=re.M)
    return match.group(1) if match else "lumped"


def read_include_water_water(params_path):
    # Mirrors read_group_scheme above. Without this, configure_group_scheme(scheme)
    # is called with its default include_water_water=False regardless of what the
    # run itself used, so a --include-water-water run's 10th group is silently
    # dropped from m.GROUP_ORDER and the rebuilt itp never applies its trained
    # water<->water epsilon -- caught 2026-08-22 rebuilding phase19's held-out test
    # (important.md), before the test simulation itself ran on the wrong force field.
    if not Path(params_path).exists():
        return False
    text = Path(params_path).read_text()
    match = re.search(r"^include_water_water:\s*(\S+)\s*$", text, flags=re.M)
    return match.group(1) == "True" if match else False


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("dest_itp_path", type=Path)
    parser.add_argument(
        "--peptide-itp", type=Path, default=None,
        help="Defaults to <fork>/targets/ff_dimer_303K/FF_cg.itp -- any FF_cg.itp works, since it only "
             "defines one molecule's atom names/types, identical across every target in this fork.",
    )
    args = parser.parse_args()

    params_path = args.run_dir / "log" / "params.txt"
    scheme = read_group_scheme(params_path)
    include_water_water = read_include_water_water(params_path)
    m.configure_group_scheme(scheme, include_water_water)
    print(f"--group-scheme {scheme} (read from {params_path if params_path.exists() else 'default, no params.txt'}) "
          f"-- {len(m.GROUP_ORDER)} groups: {m.GROUP_ORDER}"
          + (" (includes water_water)" if include_water_water else ""))

    group_scales_path = args.run_dir / "log" / "group_scales.txt"
    last_iter, scales = parse_last_iteration_scales(group_scales_path)
    print(f"Read {group_scales_path}: last iteration = {last_iter}")

    missing_from_log = [g for g in m.GROUP_ORDER if g not in scales]
    if missing_from_log and len(missing_from_log) == len(m.GROUP_ORDER):
        raise ValueError(
            f"--group-scheme {scheme!r} produced ZERO matching group names against this run's own "
            f"logged scales ({sorted(scales)}) -- this almost certainly means the wrong scheme was "
            f"read for this run's log. Refusing to silently rebuild a stock (all-1.0) force field "
            "labelled 'optimized' (important.md Q42.4)."
        )
    for g in missing_from_log:
        print(f"  NOTE: group '{g}' not in this run's scales (frozen, a historical group not yet "
              "added when this run launched, or otherwise held at 1.0)")
    extra_in_log = [g for g in scales if g not in m.GROUP_ORDER]
    if extra_in_log:
        print(f"  NOTE: this run's log also names group(s) {extra_in_log}, not in the active "
              f"--group-scheme {scheme} -- ignored.")
    print("Scales used:")
    for g in m.GROUP_ORDER:
        print(f"    {g:20s} = {scales.get(g, 1.0):.6f}" + ("  (defaulted, see NOTE above)" if g in missing_from_log else ""))

    peptide_itp = args.peptide_itp
    if peptide_itp is None:
        peptide_itp = FORK_DIR / "targets" / "ff_dimer_303K" / "FF_cg.itp"
    assert peptide_itp.exists(), f"missing {peptide_itp}"

    cli_defaults = vars(m.get_parser().parse_args([
        "--run-name", "rebuild-helper",
        "--gromacs-path", "gmx",
        "--targets-dir", str(FORK_DIR / "targets" / "ff_dimer_303K"),
        "--group-scheme", scheme,
    ]))
    aromatic_types, backbone_types = m.build_type_sets_from_peptide(
        peptide_itp,
        set(cli_defaults["aromatic_atom_names"].split(",")),
        set(cli_defaults["backbone_atom_names"].split(",")),
    )
    masks = m.build_group_masks(aromatic_types, backbone_types, cli_defaults["water_bead_types"].split(","))

    base_lj_epsilons, base_lj_sigmas = utils.read_lj_params(
        fpath=FORK_DIR / "data" / "params" / "m3" / m.NONBONDED_FILE_NAME
    )

    full_scales = {g: scales.get(g, 1.0) for g in m.GROUP_ORDER}
    scaled_epsilons = m.apply_group_scales_to_epsilons(base_lj_epsilons, masks, full_scales)

    args.dest_itp_path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy(FORK_DIR / "data" / "params" / "m3" / m.NONBONDED_FILE_NAME, args.dest_itp_path)
    utils.update_lj_params(
        onp.asarray(scaled_epsilons), onp.asarray(base_lj_sigmas), fpath=str(args.dest_itp_path)
    )
    print(f"Wrote {args.dest_itp_path}")

    # Printed summary saved next to the itp, so the force field used by a
    # held-out test is auditable from the test directory alone (plan SS17.2).
    summary_path = args.dest_itp_path.parent / (args.dest_itp_path.stem + "_scales_summary.txt")
    with open(summary_path, "w") as handle:
        handle.write(f"Rebuilt from: {args.run_dir}\n")
        handle.write(f"group_scheme: {scheme}\n")
        handle.write(f"source last iteration: {last_iter}\n")
        handle.write(f"peptide_itp: {peptide_itp}\n\n")
        for g in m.GROUP_ORDER:
            note = "  (defaulted -- not in this run's own log)" if g in missing_from_log else ""
            handle.write(f"{g:20s} = {scales.get(g, 1.0):.6f}{note}\n")
    print(f"Wrote {summary_path}")


if __name__ == "__main__":
    main()
