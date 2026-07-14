#!/usr/bin/env python3
"""
build_step0_target.py

Builds a self-contained, dispersed-peptide "Step 0" FF_self_assembly_AP_TFI target:
random insert-molecules placement + Martini CG water solvation + steepest-descent EM.
Mirrors the paper's Screening Step 0 protocol (Sasselli & Coluzza, JCTC 2024, Table 1:
"insert-molecules tool to add a certain number of peptides randomly in a cubic box")
and this repo's existing targets/ff_step0_1200 / targets/ff_step0_1600.

Unlike this fork's other build_*.py scripts (build_synthtube.py, build_perfecttube.py,
build_realistic_tfi.py), this one derives all its paths from its own location rather
than a hardcoded absolute REPO path, because it is meant to run inside a freshly
`git clone`d checkout on any server (see 400FF_ap_tfi_optimization.sh at the repo root,
which calls it). Its monomer/water/EM inputs live in data/ff_monomer/ (committed,
unlike targets/ which is gitignored).

Usage:
  python build_step0_target.py --n-peptides 400 --box-nm 16.9874 \
      --out-dir FF_self_assembly_AP_TFI/targets/ff_step0_400 \
      --gmx /path/to/gmx --ap-target 3.55 --ap-lower 3.3 --ap-upper 3.8 \
      --concentration-mm 135.5
"""

import argparse
import json
import shutil
import subprocess
from pathlib import Path

FORK_DIR = Path(__file__).resolve().parent
MONOMER_DIR = FORK_DIR / "data" / "ff_monomer"
PARAMS_DIR = FORK_DIR / "data" / "params" / "m3"

PARAM_INCLUDES = [
    "martini_v3.0.0.itp",
    "martini_v3.0.0_ions_v1.itp",
    "martini_v3.0.0_solvents_v1.itp",
]
N_BEADS_PER_PEPTIDE = 8  # FF = 2 PHE residues x 4 CG beads (BB, SC1, SC2, SC3)


def run(cmd, cwd):
    print("+ " + " ".join(str(c) for c in cmd), flush=True)
    subprocess.run([str(c) for c in cmd], cwd=cwd, check=True)


def read_gro_atom_count(path):
    lines = Path(path).read_text().splitlines()
    return int(lines[1].strip())


def write_index(ndx_path, n_peptide_atoms, n_atoms_total):
    """[ solute ] = peptide atoms, [ solvent ] = water beads, as contiguous
    atom-index blocks. Exact (no residue-name guessing) because insert-molecules
    always writes the inserted peptides first and `gmx solvate` always appends
    solvent after all pre-existing atoms."""

    def block(indices):
        lines = []
        for i in range(0, len(indices), 15):
            lines.append(" ".join(f"{v:5d}" for v in indices[i : i + 15]))
        return "\n".join(lines)

    solute = list(range(1, n_peptide_atoms + 1))
    solvent = list(range(n_peptide_atoms + 1, n_atoms_total + 1))
    ndx_path.write_text(
        "[ solute ]\n" + block(solute) + "\n\n[ solvent ]\n" + block(solvent) + "\n"
    )


def write_target_yaml(yaml_path, system_name, n, topol_name, ndx_name, em_gro_name,
                       ap_target, ap_lower, ap_upper):
    """Same schema as targets/ff_step0_{1200,1600}/ff{N}_303K.yaml -- Morphology /
    MorphologyGate blocks copied verbatim (scale-transferable per the fork's design,
    see plan.md Appendix A SS5/SSA.5); only the Simulation block and AP block are
    specific to this target. Written as JSON (this fork's ".yaml" targets are
    JSON-formatted, per opt_wet_m3.py's json.load)."""
    data = {
        "system": system_name,
        "Simulation": {
            "template_dir": ".",
            "topology": topol_name,
            "index": ndx_name,
            "initial_structure": em_gro_name,
            "peptide_itp": "FF_cg.itp",
        },
        "Temperature": {
            "303": {
                "AP": {
                    "target": ap_target,
                    "lower": ap_lower,
                    "upper": ap_upper,
                    "tail_fraction": 0.1,
                    "min_tail_frames": 5,
                    "weight": 0.15,
                    "_comment": (
                        "AP demoted to a guardrail (plan.md Appendix A SS1/SS3/SS4); "
                        "morphology drives the loss. Target/window matches "
                        "targets/ff_step0_1200 (same 135 mM concentration this "
                        f"{n}-FF target was built to match)."
                    ),
                },
                "Descriptors": {
                    desc: {"target": None, "tail_fraction": 0.1, "min_tail_frames": 5}
                    for desc in ("ADI", "SFI", "VFI", "TFI", "FFI")
                },
                "Morphology": {
                    "TFI_asphericity": {
                        "target": 0.62, "direction": "max", "weight": 1.0,
                        "scale": 0.10, "tier": 1, "extent_gated": True,
                        "_comment": "unchanged from ff_step0_1200/1600 (scale-transferable, see FF_self_assembly_AP_TFI/README.md)",
                    },
                    "VFI_sphericity": {
                        "target": 0.85, "direction": "anti", "weight": 0.8,
                        "scale": 0.03, "tier": 1, "extent_gated": True,
                    },
                    "TFI_radial_std": {
                        "band_lo": 7.0, "band_hi": 10.0, "direction": "band",
                        "weight": 0.5, "scale": 2.0, "tier": 1, "extent_gated": True,
                    },
                    "ADI_extent": {
                        "floor": 0.40, "direction": "min", "weight": 0.3,
                        "scale": 0.10, "tier": 0,
                    },
                    "TFI_hollow": {
                        "target": 1.0, "direction": "max", "weight": 0.05,
                        "scale": 0.30, "tier": 2, "extent_gated": True,
                    },
                },
                "MorphologyGate": {"f0": 0.40, "a": 10.0},
            }
        },
    }
    with open(yaml_path, "w") as handle:
        json.dump(data, handle, indent=2)
        handle.write("\n")


def build(args):
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    n = args.n_peptides
    em_gro = out_dir / f"ff{n}_em.gro"
    yaml_path = out_dir / f"ff{n}_303K.yaml"

    if em_gro.exists() and yaml_path.exists() and not args.force:
        print(f"{em_gro} and {yaml_path} already exist; skipping build (pass --force to rebuild).")
        return em_gro

    # 1. Copy monomer/water/EM inputs + general Martini-3 params into the
    #    self-contained target dir (so opt_wet_m3.py's template_dir="." + its
    #    #include existence checks are satisfied with no external paths).
    for name in ("FF_cg.pdb", "FF_cg.itp", "water.gro", "em.mdp"):
        shutil.copyfile(MONOMER_DIR / name, out_dir / name)
    for name in PARAM_INCLUDES:
        shutil.copyfile(PARAMS_DIR / name, out_dir / name)

    box = args.box_nm
    topol_name = f"topol_{n}.top"
    topol_path = out_dir / topol_name

    # 2. Skeleton topology; `gmx solvate -p` appends the water molecule count itself.
    topol_path.write_text(
        "\n".join(
            [f'#include "{inc}"' for inc in (*PARAM_INCLUDES, "FF_cg.itp")]
            + [
                "",
                "[ system ]",
                f"FF Martini 3 Step 0, {n} molecules in water ({box:.4f} nm box, {args.concentration_mm:.1f} mM)",
                "",
                "[ molecules ]",
                f"molecule_0 {n}",
                "",
            ]
        )
    )

    # 3. Random dispersed placement (paper's Step 0 protocol).
    dry_gro = out_dir / f"ff{n}_dry.gro"
    run(
        [args.gmx, "insert-molecules", "-ci", out_dir / "FF_cg.pdb", "-nmol", n,
         "-box", f"{box:.4f}", f"{box:.4f}", f"{box:.4f}", "-radius", "0.21",
         "-o", dry_gro],
        cwd=out_dir,
    )

    # 4. Solvate with the standard Martini CG water box template.
    solv_gro = out_dir / f"ff{n}_solv.gro"
    run(
        [args.gmx, "solvate", "-cp", dry_gro, "-cs", out_dir / "water.gro",
         "-radius", "0.21", "-o", solv_gro, "-p", topol_path],
        cwd=out_dir,
    )

    # 5. Index groups (solute/solvent) for the eq/production mdp's tc-grps.
    n_peptide_atoms = n * N_BEADS_PER_PEPTIDE
    n_atoms_total = read_gro_atom_count(solv_gro)
    ndx_name = f"ff{n}.ndx"
    write_index(out_dir / ndx_name, n_peptide_atoms, n_atoms_total)

    # 6. Energy minimize (steepest descent, no water/no thermal motion needed --
    #    this is a one-off clash-relaxation step, not part of the optimizer loop).
    em_tpr = out_dir / f"ff{n}_em.tpr"
    run(
        [args.gmx, "grompp", "-f", out_dir / "em.mdp", "-c", solv_gro,
         "-p", topol_path, "-n", out_dir / ndx_name, "-o", em_tpr, "-maxwarn", "5"],
        cwd=out_dir,
    )
    mdrun_cmd = [args.gmx, "mdrun", "-deffnm", f"ff{n}_em", "-v"]
    if args.gpu_id is not None:
        mdrun_cmd += ["-ntmpi", "1", "-nb", "gpu", "-gpu_id", str(args.gpu_id), "-pin", "on"]
    run(mdrun_cmd, cwd=out_dir)

    # 7. Target YAML (JSON-formatted; same schema as ff_step0_1200/1600).
    write_target_yaml(
        yaml_path, args.system_name, n, topol_name, ndx_name, f"ff{n}_em.gro",
        args.ap_target, args.ap_lower, args.ap_upper,
    )

    print(f"Built target: {out_dir}")
    return em_gro


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n-peptides", type=int, required=True)
    parser.add_argument("--box-nm", type=float, required=True)
    parser.add_argument("--concentration-mm", type=float, required=True,
                         help="Concentration this box/N pair implements (for the topology comment only).")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--gmx", default="gmx", help="GROMACS executable (thread-MPI+CUDA build, e.g. the jax-martini-gpu env's gmx).")
    parser.add_argument("--gpu-id", type=int, default=None,
                         help="Visible-device-relative GPU index for the EM mdrun (e.g. 0 after CUDA_VISIBLE_DEVICES restricts visibility). Omit to run EM on CPU.")
    parser.add_argument("--system-name", default=None, help="Defaults to FF<n-peptides>.")
    parser.add_argument("--ap-target", type=float, default=3.55)
    parser.add_argument("--ap-lower", type=float, default=3.3)
    parser.add_argument("--ap-upper", type=float, default=3.8)
    parser.add_argument("--force", action="store_true", help="Rebuild even if the target already exists.")
    args = parser.parse_args()
    if args.system_name is None:
        args.system_name = f"FF{args.n_peptides}"
    return args


if __name__ == "__main__":
    build(parse_args())
