#!/usr/bin/env python3
"""compare_start_structure.py -- is a simulation's starting structure still the aggregate it
was built from?

WHY. The M2.1-E pre-formed-shape campaign (plan_FF_PMF.md section 35) takes a frame of a
Martini 2.1-E run, rebuilds it in Martini 3 and minimises it before any production step.
The user's requirement: the preparation must not lose the starting coordinates or the
morphology. This tool measures that, and exits 2 when the gate fails, so a campaign script
can stop before production instead of simulating a shape that is no longer the frame's.

Every measurement handles periodic images, so re-wrapping by GROMACS cannot fool it, and a
uniform rescaling of the whole box by a barostat is reported apart from a change of shape:
  displacement   per bead, minimum image, after removing one global translation (the
                 circular mean of the displacement, which also absorbs the centring shift
                 pbc_fix_frame.py applies) and after mapping the candidate back into the
                 reference box (x * L_ref / L_cand), which undoes a Berendsen rescaling
  aggregates     >= 5 molecules joined by any bead pair within 0.60 nm with periodic images;
                 each reference aggregate is matched to the candidate aggregate that shares
                 most molecules, and scored by the Jaccard index of the two molecule sets
  shape          radius of gyration and this project's asphericity (-1 sphere, 0 disc,
                 +1 rod) of each unwrapped aggregate, from pbc_aware_shape.py's own functions;
                 a percolating aggregate has no finite shape, so only its percolation rank
                 is compared
  contacts       molecule pairs with any bead pair within 0.60 nm; the share of the
                 reference's pairs still in contact, and the share of new ones

GATE (defaults set from measurements on 2026-09-23, important.md Q149): same number of
aggregates; every Jaccard >= 0.98; |Rg change| <= 2 % and |asphericity change| <= 0.05 for a
finite aggregate, identical rank for a percolating one; >= 90 % of reference contacts kept.

USAGE
  compare_start_structure.py --ref frame_pbcfixed.gro --cand start.gro --ndx run.ndx \\
                             --report gate.json --label "after the build minimisation"
Both files must hold the same atoms in the same order (atom names are checked).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pbc_frame_common as pfc  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ref", required=True)
    ap.add_argument("--cand", required=True)
    ap.add_argument("--ndx", required=True)
    ap.add_argument("--group", default="solute")
    ap.add_argument("--beads-per-molecule", type=int, default=8)
    ap.add_argument("--report", required=True)
    ap.add_argument("--label", default="")
    ap.add_argument("--min-jaccard", type=float, default=0.98)
    ap.add_argument("--max-rg-change", type=float, default=0.02)
    ap.add_argument("--max-asphericity-change", type=float, default=0.05)
    ap.add_argument("--min-contacts-kept", type=float, default=0.90)
    args = ap.parse_args(argv)

    ref, cand = pfc.read_gro(args.ref), pfc.read_gro(args.cand)
    if len(ref.names) != len(cand.names) or ref.names != cand.names:
        raise SystemExit("reference and candidate do not hold the same atoms in the same order")
    box_ref, box_cand = ref.box, cand.box
    group = pfc.read_ndx(args.ndx)[args.group]
    mol = pfc.molecule_atoms(group, args.beads_per_molecule)
    pep = np.zeros(len(ref.names), dtype=bool)
    pep[group] = True

    # ⚑ A BAROSTAT RESCALES THE WHOLE BOX. Berendsen multiplies every coordinate and the box
    # by one factor per axis about the origin, which shrinks every length and changes no
    # shape. To keep that apart from a real change of shape, displacement and the radius of
    # gyration are measured on the candidate mapped back into the reference box
    # (x * L_ref / L_cand). Aggregates and contacts are counted in the candidate's own box,
    # because a contact is a real distance.
    box_scale = box_ref / box_cand
    cand_xyz_in_ref_box = cand.xyz * box_scale

    # displacement, minimum image in the reference box, one global translation removed
    d = pfc.min_image(cand_xyz_in_ref_box - ref.xyz, box_ref)
    angle = 2 * np.pi * d / box_ref
    translation = np.angle(np.exp(1j * angle).mean(axis=0)) * box_ref / (2 * np.pi)
    disp = np.linalg.norm(pfc.min_image(d - translation, box_ref), axis=1)

    rep_ref, loose_ref, edges_ref = pfc.aggregate_report(ref.xyz[mol], box_ref)
    rep_cand, loose_cand, edges_cand = pfc.aggregate_report(cand.xyz[mol], box_cand)
    if np.ptp(box_scale) > 1e-6:
        raise SystemExit(f"anisotropic box change {box_scale}; only isotropic coupling is handled")
    scale = float(box_scale[0])      # a uniform rescaling multiplies every Rg by exactly this
    failures = []
    if len(rep_ref) != len(rep_cand):
        failures.append(f"aggregate count {len(rep_ref)} -> {len(rep_cand)}")
    matches = []
    for k, a in enumerate(rep_ref, 1):
        sa = set(a["molecules"])
        best, jac = None, 0.0
        for b in rep_cand:
            sb = set(b["molecules"])
            j = len(sa & sb) / len(sa | sb)
            if j > jac:
                best, jac = b, j
        row = {"aggregate": k, "molecules_ref": a["n_molecules"],
               "molecules_cand": best["n_molecules"] if best else 0, "jaccard": jac,
               "percolation_rank_ref": a["percolation_rank"],
               "percolation_rank_cand": best["percolation_rank"] if best else None}
        if jac < args.min_jaccard:
            failures.append(f"aggregate {k}: Jaccard {jac:.4f} < {args.min_jaccard}")
        if best is not None and a["percolation_rank"] == 0 and best["percolation_rank"] == 0:
            rg_cand_in_ref_box = best["radius_of_gyration_nm"] * scale
            rg_change = rg_cand_in_ref_box / a["radius_of_gyration_nm"] - 1.0
            asph_change = best["asphericity"] - a["asphericity"]
            row.update(rg_ref_nm=a["radius_of_gyration_nm"], rg_cand_nm=best["radius_of_gyration_nm"],
                       rg_cand_in_ref_box_nm=rg_cand_in_ref_box, rg_change=rg_change,
                       asphericity_ref=a["asphericity"], asphericity_cand=best["asphericity"],
                       asphericity_change=asph_change)
            if abs(rg_change) > args.max_rg_change:
                failures.append(f"aggregate {k}: Rg change {rg_change:+.4f} beyond {args.max_rg_change}")
            if abs(asph_change) > args.max_asphericity_change:
                failures.append(f"aggregate {k}: asphericity change {asph_change:+.4f} beyond "
                                f"{args.max_asphericity_change}")
        elif best is not None and a["percolation_rank"] != best["percolation_rank"]:
            failures.append(f"aggregate {k}: percolation rank {a['percolation_rank']} -> {best['percolation_rank']}")
        matches.append(row)

    kept = len(edges_ref & edges_cand) / len(edges_ref) if edges_ref else 1.0
    new = len(edges_cand - edges_ref) / len(edges_cand) if edges_cand else 0.0
    if kept < args.min_contacts_kept:
        failures.append(f"molecule contacts kept {kept:.4f} < {args.min_contacts_kept}")

    report = {
        "label": args.label, "reference": str(Path(args.ref).resolve()),
        "candidate": str(Path(args.cand).resolve()),
        "box_ref_nm": box_ref.tolist(), "box_cand_nm": box_cand.tolist(),
        "box_scale_ref_over_cand": scale,
        "global_translation_removed_nm": translation.tolist(),
        "displacement_peptide_nm": {"mean": float(disp[pep].mean()), "p95": float(np.percentile(disp[pep], 95)),
                                    "max": float(disp[pep].max())},
        "displacement_water_nm": ({"mean": float(disp[~pep].mean()), "p95": float(np.percentile(disp[~pep], 95)),
                                   "max": float(disp[~pep].max())} if (~pep).any() else None),
        "aggregates": matches,
        "loose_molecules_ref": int(loose_ref), "loose_molecules_cand": int(loose_cand),
        "molecule_contacts_ref": len(edges_ref), "molecule_contacts_cand": len(edges_cand),
        "molecule_contacts_kept": kept, "molecule_contacts_new": new,
        "gate": {"min_jaccard": args.min_jaccard, "max_rg_change": args.max_rg_change,
                 "max_asphericity_change": args.max_asphericity_change,
                 "min_contacts_kept": args.min_contacts_kept},
        "failures": failures, "passed": not failures,
    }
    Path(args.report).write_text(json.dumps(report, indent=2) + "\n")
    agg_txt = "; ".join(
        f"agg {m['aggregate']}: {m['molecules_ref']}->{m['molecules_cand']} FF, J {m['jaccard']:.4f}"
        + (f", Rg {m['rg_ref_nm']:.3f}->{m['rg_cand_nm']:.3f} nm"
           + (f" ({m['rg_cand_in_ref_box_nm']:.3f} in the reference box)" if abs(scale - 1) > 1e-6 else "")
           + f", asph {m['asphericity_ref']:+.3f}->{m['asphericity_cand']:+.3f}"
           if "rg_ref_nm" in m else f", rank {m['percolation_rank_ref']}->{m['percolation_rank_cand']}")
        for m in matches)
    box_txt = f" | box rescaled by {1 / scale:.5f}" if abs(scale - 1) > 1e-6 else ""
    print(f"{args.label or args.cand}: {'PASSED' if not failures else 'FAILED'}{box_txt} | peptide beads moved "
          f"{report['displacement_peptide_nm']['mean']:.3f} nm mean, {report['displacement_peptide_nm']['p95']:.3f} p95, "
          f"{report['displacement_peptide_nm']['max']:.3f} max | {agg_txt} | contacts kept {kept:.3f}, new {new:.3f}")
    for f in failures:
        print("  FAILED", f)
    return 0 if not failures else 2


if __name__ == "__main__":
    sys.exit(main())
