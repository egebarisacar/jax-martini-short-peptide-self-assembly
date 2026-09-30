#!/usr/bin/env python3
"""pbc_fix_frame.py -- make one frame's molecules and aggregates contiguous, and prove the
physics did not change.

WHY. GROMACS puts atoms back into the box one at a time, so an aggregate that crosses a box
face is drawn in pieces and some molecules are drawn broken, which is what PyMOL shows.
Under periodic boundaries that is only a choice of which image of each atom to write: a
translation of the whole system plus whole box vectors per atom leaves every minimum-image
distance, and therefore every energy and force, exactly as it was. This tool changes the
images and nothing else, and it checks that it did (important.md Q149.2).

RECIPE (GROMACS 2025.3 `trjconv`, measured 2026-09-23 on 14 Martini 2.1-E frames):
  1. -dump T        the exact frame of a trajectory          (skipped when --gro is given)
  2. -pbc whole     every molecule whole
  3. -pbc cluster   the --group molecules (the peptides) shifted into one contiguous set
  4. -center        that group centred by a pure translation. ⚑ NO -pbc option here:
                    `-center -pbc mol` re-wraps molecules into the box and cut 3 of the 14
                    test frames' aggregates -- those nearly as large as the box -- into 2-3
                    pieces, where the translation-only form left all three whole.

CHECKS (independent of GROMACS; the tool exits 2 if one fails):
  a. same configuration: output = input + one translation + whole box vectors per atom,
     worst deviation <= --tolerance-nm (default 0.0021 nm, twice the .gro precision); atom
     names and order and the box identical
  b. every molecule whole: no molecule spans more than 2.0 nm (a diphenylalanine is about
     1 nm end to end; a molecule split by a box face spans about a box length)
  c. every aggregate of >= 5 molecules (0.60 nm bead contact, periodic images) is drawn as
     one piece -- unless it PERCOLATES (is connected to its own periodic image), which no
     tool can draw as a finite object; that is reported, not failed

USAGE
  pbc_fix_frame.py --tpr md.tpr --traj md.xtc --time-ps 863750 --ndx run.ndx \\
                   --out fixed.gro --workdir prep/pbc_fix --report prep/pbc_fix_report.json
  pbc_fix_frame.py --tpr em.tpr --gro em.gro --ndx run.ndx --out start.gro ...

Pass the run's own .tpr: it supplies the molecule definitions `-pbc whole/cluster` need.
⚑ This host's GROMACS 2025.3 cannot read a .tpr written by 2026.0 (the original M2.1-E run
files); use the `md.tpr` regenerated beside each of those runs.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pbc_frame_common as pfc  # noqa: E402

DEFAULT_GMX = "/home/go34rit/programs/gromacs-2025.3/bin/gmx_mpi"
# gmx_mpi's RPATH points at a conda env that vanished from this host on 2026-08-29; the same
# library lives in .../envs/gmx/lib (run_800ff_test.sh carries the same workaround).
GMX_LIB_FALLBACK = "/home/go34rit/miniconda3/envs/gmx/lib"
MAX_MOLECULE_SPAN_NM = 2.0


def gmx_env():
    env = dict(os.environ)
    if Path(GMX_LIB_FALLBACK).is_dir():
        env["LD_LIBRARY_PATH"] = GMX_LIB_FALLBACK + (":" + env["LD_LIBRARY_PATH"]
                                                     if env.get("LD_LIBRARY_PATH") else "")
    return env


def trjconv(gmx, args, groups, log):
    """Run `gmx trjconv`, answering its group prompts with GROMACS group numbers."""
    stdin = "".join(f"{g}\n" for g in groups)
    proc = subprocess.run([gmx, "trjconv", *args], input=stdin, text=True,
                          capture_output=True, env=gmx_env())
    log.write(f"$ {gmx} trjconv {' '.join(args)}   <<< groups {groups}\n{proc.stdout}{proc.stderr}\n")
    if proc.returncode != 0:
        raise RuntimeError(f"trjconv {' '.join(args)} failed (exit {proc.returncode}); see log")
    return proc.stdout + proc.stderr


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gmx", default=DEFAULT_GMX)
    ap.add_argument("--tpr", required=True)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--traj", help="trajectory to take one frame from (needs --time-ps)")
    src.add_argument("--gro", help="a single structure instead of a trajectory frame")
    ap.add_argument("--time-ps", type=float, help="the frame's time in the trajectory, ps")
    ap.add_argument("--ndx", required=True)
    ap.add_argument("--group", default="solute", help="molecules to cluster and centre")
    ap.add_argument("--output-group", default="System")
    ap.add_argument("--beads-per-molecule", type=int, default=8)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workdir", required=True)
    ap.add_argument("--report", required=True)
    ap.add_argument("--tolerance-nm", type=float, default=0.0021)
    args = ap.parse_args(argv)
    if args.traj and args.time_ps is None:
        ap.error("--traj needs --time-ps")

    work = Path(args.workdir)
    work.mkdir(parents=True, exist_ok=True)
    groups = list(pfc.read_ndx(args.ndx))
    if args.group not in groups or args.output_group not in groups:
        raise SystemExit(f"groups {args.group!r}/{args.output_group!r} not in {args.ndx}: {groups}")
    g_mol, g_out = groups.index(args.group), groups.index(args.output_group)

    raw = work / "frame_raw.gro"
    whole, cluster = work / "frame_whole.gro", work / "frame_cluster.gro"
    report = {"tpr": str(Path(args.tpr).resolve()), "ndx": str(Path(args.ndx).resolve()),
              "group": args.group, "recipe": ["-pbc whole", f"-pbc cluster ({args.group})",
                                              f"-center ({args.group}), no -pbc"]}
    with open(work / "trjconv.log", "w") as log:
        if args.traj:
            out = trjconv(args.gmx, ["-s", args.tpr, "-f", args.traj, "-n", args.ndx,
                                     "-dump", f"{args.time_ps:g}", "-o", str(raw)], [g_out], log)
            dumped = re.findall(r"Dumping frame at t=\s*([0-9.eE+-]+)", out)
            report.update(source=str(Path(args.traj).resolve()), time_ps_asked=args.time_ps,
                          time_ps_dumped=float(dumped[0]) if dumped else None)
            if not dumped or abs(float(dumped[0]) - args.time_ps) > 1e-3:
                raise SystemExit(f"trjconv dumped t={dumped} ps, asked {args.time_ps} ps")
        else:
            raw.write_text(Path(args.gro).read_text())
            report.update(source=str(Path(args.gro).resolve()))
        trjconv(args.gmx, ["-s", args.tpr, "-f", str(raw), "-n", args.ndx, "-pbc", "whole",
                           "-o", str(whole)], [g_out], log)
        trjconv(args.gmx, ["-s", args.tpr, "-f", str(whole), "-n", args.ndx, "-pbc", "cluster",
                           "-o", str(cluster)], [g_mol, g_out], log)
        trjconv(args.gmx, ["-s", args.tpr, "-f", str(cluster), "-n", args.ndx, "-center",
                           "-o", args.out], [g_mol, g_out], log)

    a, b = pfc.read_gro(raw), pfc.read_gro(args.out)
    failures = []
    # a. same configuration
    names_same = (a.resnames == b.resnames) and (a.names == b.names)
    box_same = bool(np.allclose(a.box, b.box, atol=1e-5))
    translation, worst, moved = pfc.same_configuration(a.xyz, b.xyz, a.box)
    if not (names_same and box_same and worst <= args.tolerance_nm):
        failures.append("a: not the same configuration")
    # b. molecules whole
    mol = pfc.molecule_atoms(pfc.read_ndx(args.ndx)[args.group], args.beads_per_molecule)
    spans = pfc.molecule_spans(b.xyz[mol])
    n_split = int((spans > MAX_MOLECULE_SPAN_NM).sum())
    if n_split:
        failures.append(f"b: {n_split} molecule(s) still split")
    # c. aggregates drawn whole
    aggs, loose, _ = pfc.aggregate_report(b.xyz[mol], b.box)
    for k, g in enumerate(aggs, 1):
        if g["pieces_as_drawn"] != 1 and g["percolation_rank"] == 0:
            failures.append(f"c: aggregate {k} ({g['n_molecules']} molecules) drawn in {g['pieces_as_drawn']} pieces")
    raw_aggs, _, _ = pfc.aggregate_report(a.xyz[mol], a.box)
    report.update({
        "output": str(Path(args.out).resolve()),
        "atoms": len(b.names), "box_nm": b.box.tolist(),
        "check_a_same_configuration": {"names_and_order_identical": names_same, "box_identical": box_same,
                                       "global_translation_nm": translation.tolist(),
                                       "worst_deviation_from_exact_image_shift_nm": worst,
                                       "tolerance_nm": args.tolerance_nm, "atoms_shifted_by_box_vectors": moved},
        "check_b_molecules_whole": {"molecules": len(mol), "largest_span_nm": float(spans.max()),
                                    "split_molecules": n_split},
        "check_c_aggregates": [{k: v for k, v in g.items() if k != "molecules"} for g in aggs],
        "loose_molecules_in_clusters_below_5": int(loose),
        "raw_frame_pieces_per_aggregate": [g["pieces_as_drawn"] for g in raw_aggs],
        "failures": failures, "passed": not failures,
    })
    Path(args.report).write_text(json.dumps(report, indent=2) + "\n")
    print(f"{args.out}: {'PASSED' if not failures else 'FAILED'}; worst deviation {worst:.4f} nm; "
          f"{len(aggs)} aggregate(s) {[g['n_molecules'] for g in aggs]}, pieces "
          f"{[g['pieces_as_drawn'] for g in aggs]} (raw frame {[g['pieces_as_drawn'] for g in raw_aggs]}), "
          f"percolation {[g['percolation_rank'] for g in aggs]}; split molecules {n_split}")
    for f in failures:
        print("  FAILED", f)
    return 0 if not failures else 2


if __name__ == "__main__":
    sys.exit(main())
