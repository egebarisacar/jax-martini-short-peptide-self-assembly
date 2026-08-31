from pathlib import Path
import argparse
import csv
import numpy as onp
import random
import time
import shutil
import shlex
from copy import deepcopy
import subprocess
import pprint
import os
import sys
import json
import pickle
import gc
import socket
import tempfile

import MDAnalysis as mda
from tqdm import tqdm
import ray

import jax

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
from jax import value_and_grad
import optax

if __package__ in {None, ""}:
    # Unlike the descriptors fork (which imports via an absolute
    # "FF_self_assembly_descriptors.<module>" package path -- that fork was
    # removed 2026-08-19), this fork adds ITS
    # OWN directory to sys.path and imports its modules bare. This was originally
    # required because the directory was once named "FF_self_assembly_AP+TFI"
    # (a literal "+" cannot appear in a dotted package name); kept after the
    # rename to "FF_self_assembly_AP_TFI" because it makes the fork's internal
    # imports independent of the directory's name entirely.
    sys.path.insert(0, str(Path(__file__).resolve().parent))

import utils
from descriptor_metrics import (
    build_descriptor_target_block,
    count_descriptor_targets,
    load_descriptor_series,
    reweighted_tail_mean,
    run_descriptor_suite,
    safe_percent_deviation,
    summarize_raw_descriptor_targets,
)
import morphology_metrics
from observables import self_assembly
from observables import shape as shape_observable


GROUP_ORDER = ["aromatic_ff_ff", "aromatic_water", "backbone_water"]
GROUP_INITIAL_SCALE_ATTRS = {
    "aromatic_ff_ff": "initial_aromatic_ff_scale",
    "aromatic_water": "initial_aromatic_water_scale",
    "backbone_water": "initial_backbone_water_scale",
}
NONBONDED_FILE_NAME = "martini_v3.0.0.itp"


def get_kt(t_kelvin):
    return t_kelvin * 0.0083144621


def percent_deviation(measured_value, true_value):
    return safe_percent_deviation(measured_value, true_value, min_scale=1.0)


def format_temperature_label(temperature):
    numeric_temp = float(temperature)
    if numeric_temp.is_integer():
        return f"{int(numeric_temp)}K"
    return f"{numeric_temp:g}K"


def parse_temperature_key(raw_value):
    numeric_temp = float(raw_value)
    if numeric_temp.is_integer():
        return int(numeric_temp)
    return numeric_temp


def resolve_path(base_dir, raw_path):
    raw_path = Path(raw_path)
    if raw_path.is_absolute():
        return raw_path
    return (base_dir / raw_path).resolve()


def parse_csv_names(raw_text):
    return {token.strip() for token in raw_text.split(",") if token.strip()}


def run_command(command, stdin_text=None):
    result = subprocess.run(
        command,
        input=stdin_text,
        text=True,
        capture_output=True,
        check=False,
    )
    if result.returncode != 0:
        raise RuntimeError(
            f"Command failed: {' '.join(command)}\nstdout:\n{result.stdout}\nstderr:\n{result.stderr}"
        )
    return result


def parse_xvg_series(xvg_path):
    xs = []
    ys = []
    with open(xvg_path, "r") as handle:
        for line in handle:
            stripped = line.strip()
            if not stripped or stripped[0] in {"#", "@"}:
                continue
            tokens = stripped.split()
            if len(tokens) < 2:
                continue
            xs.append(float(tokens[0]))
            ys.append(float(tokens[1]))
    if not ys:
        raise RuntimeError(f"No numeric data found in {xvg_path}")
    return onp.asarray(xs, dtype=onp.float64), onp.asarray(ys, dtype=onp.float64)


def keep_last_index_group(index_path):
    with open(index_path, "r") as handle:
        lines = handle.readlines()

    blocks = []
    current_block = []
    for line in lines:
        if line.strip().startswith("["):
            if current_block:
                blocks.append(current_block)
            current_block = [line]
        elif current_block:
            current_block.append(line)
    if current_block:
        blocks.append(current_block)

    if not blocks:
        raise RuntimeError(f"No index groups found in {index_path}")

    with open(index_path, "w") as handle:
        handle.writelines(blocks[-1])


def compute_sasa_timeseries(gromacs_path, structure_path, trajectory_path, ap_ndx_command):
    with tempfile.TemporaryDirectory(prefix="ff_ap_sasa_") as tmp_dir:
        tmp_dir = Path(tmp_dir)
        index_path = tmp_dir / "ap_selection.ndx"
        sasa_path = tmp_dir / "sasa.xvg"

        make_ndx_cmd = [gromacs_path, "make_ndx", "-f", str(structure_path), "-o", str(index_path)]
        run_command(make_ndx_cmd, stdin_text=f"{ap_ndx_command}\nq\n")
        keep_last_index_group(index_path)

        sasa_cmd = [
            gromacs_path,
            "sasa",
            "-f",
            str(trajectory_path),
            "-n",
            str(index_path),
            "-s",
            str(structure_path),
            "-o",
            str(sasa_path),
        ]
        run_command(sasa_cmd, stdin_text="0\n")

        return parse_xvg_series(sasa_path)


def extract_energy_series(gromacs_path, edr_path, tpr_path, term_name, output_path):
    cmd = [
        gromacs_path,
        "energy",
        "-f",
        str(edr_path),
        "-s",
        str(tpr_path),
        "-o",
        str(output_path),
    ]
    run_command(cmd, stdin_text=f"{term_name}\n")
    return parse_xvg_series(output_path)


def read_peptide_atom_records(peptide_itp):
    records = []
    in_atoms = False
    with open(peptide_itp, "r") as handle:
        for line in handle:
            stripped = line.strip()
            if not stripped or stripped[0] == ";":
                continue
            if stripped.startswith("["):
                in_atoms = stripped in {"[ atoms ]", "[atoms]"}
                continue
            if not in_atoms:
                continue

            tokens = stripped.split()
            if len(tokens) < 5:
                continue
            records.append({"type": tokens[1], "name": tokens[4]})

    if not records:
        raise ValueError(f"No [ atoms ] records were found in peptide itp {peptide_itp}")

    return records


def get_supported_atom_type(atom):
    for candidate in (getattr(atom, "type", None), getattr(atom, "name", None)):
        if candidate and candidate in utils.bead_type_to_idx:
            return candidate
    return None


def get_fragment_ids(atom_group):
    atom_index_to_local = {
        int(global_idx): local_idx for local_idx, global_idx in enumerate(atom_group.indices)
    }
    fragment_ids = onp.full(atom_group.n_atoms, -1, dtype=onp.int32)

    try:
        for fragment_idx, fragment in enumerate(atom_group.fragments):
            for global_idx in fragment.indices:
                local_idx = atom_index_to_local.get(int(global_idx))
                if local_idx is not None:
                    fragment_ids[local_idx] = fragment_idx
    except Exception:
        fragment_ids[:] = -1

    if (fragment_ids >= 0).all():
        return fragment_ids

    if hasattr(atom_group, "molnums"):
        molnums = onp.asarray(atom_group.molnums, dtype=onp.int32)
        if len(onp.unique(molnums)) > 1:
            return molnums

    return onp.asarray(atom_group.resindices, dtype=onp.int32)


def get_local_indices(system_atoms, subset_atoms):
    atom_index_to_local = {
        int(global_idx): local_idx for local_idx, global_idx in enumerate(system_atoms.indices)
    }
    local_indices = [atom_index_to_local[int(global_idx)] for global_idx in subset_atoms.indices]
    return onp.asarray(local_indices, dtype=onp.int32)


def build_system_atom_type_indices(system_atoms, peptide_atoms, water_atoms, peptide_itp):
    atom_type_by_global = {}

    peptide_supported = all(get_supported_atom_type(atom) is not None for atom in peptide_atoms)
    if peptide_supported:
        for atom in peptide_atoms:
            atom_type_by_global[int(atom.index)] = get_supported_atom_type(atom)
    else:
        peptide_records = read_peptide_atom_records(peptide_itp)
        atoms_per_molecule = len(peptide_records)
        if peptide_atoms.n_atoms % atoms_per_molecule != 0:
            raise ValueError(
                f"Peptide selection has {peptide_atoms.n_atoms} atoms, which is not divisible by the {atoms_per_molecule} atoms defined in {peptide_itp}"
            )

        n_molecules = peptide_atoms.n_atoms // atoms_per_molecule
        expected_names = [record["name"] for record in peptide_records] * n_molecules
        actual_names = [atom.name for atom in peptide_atoms]
        if actual_names != expected_names:
            raise ValueError(
                "The peptide atom ordering in the analysis topology does not match the ordering in the peptide .itp"
            )

        repeated_types = [record["type"] for record in peptide_records] * n_molecules
        for atom, atom_type in zip(peptide_atoms, repeated_types):
            atom_type_by_global[int(atom.index)] = atom_type

    for atom in water_atoms:
        atom_type = get_supported_atom_type(atom)
        if atom_type is None:
            raise ValueError(
                f"Could not infer a Martini bead type for water atom {atom.index} ({atom.name}); adjust --water-selection or the topology metadata"
            )
        atom_type_by_global[int(atom.index)] = atom_type

    system_types = []
    for atom in system_atoms:
        global_idx = int(atom.index)
        if global_idx not in atom_type_by_global:
            raise ValueError(f"Missing Martini bead type for atom index {global_idx}")
        system_types.append(utils.bead_type_to_idx[atom_type_by_global[global_idx]])

    return onp.asarray(system_types, dtype=onp.int32)


def load_selected_reference_data(analysis_topology, trajectory_path, args, peptide_itp):
    universe = mda.Universe(str(analysis_topology), str(trajectory_path))
    peptide_atoms = universe.select_atoms(args["peptide_selection"])
    if peptide_atoms.n_atoms == 0:
        raise ValueError("The peptide selection returned zero atoms")

    aromatic_atoms = universe.select_atoms(
        f"({args['peptide_selection']}) and ({args['aromatic_selection']})"
    )
    if aromatic_atoms.n_atoms == 0:
        raise ValueError("The aromatic selection returned zero atoms inside the peptide selection")

    backbone_atoms = universe.select_atoms(
        f"({args['peptide_selection']}) and ({args['backbone_selection']})"
    )
    water_atoms = universe.select_atoms(args["water_selection"])

    system_indices = onp.unique(onp.concatenate([peptide_atoms.indices, water_atoms.indices]))
    system_atoms = universe.atoms[system_indices]
    atom_type_indices = build_system_atom_type_indices(system_atoms, peptide_atoms, water_atoms, peptide_itp)

    selection_info = {
        "aromatic_indices": get_local_indices(system_atoms, aromatic_atoms),
        "backbone_indices": get_local_indices(system_atoms, backbone_atoms),
        "peptide_indices": get_local_indices(system_atoms, peptide_atoms),
        "water_indices": get_local_indices(system_atoms, water_atoms),
        "fragment_ids": get_fragment_ids(system_atoms),
        "n_peptide_atoms": int(peptide_atoms.n_atoms),
        "n_water_atoms": int(water_atoms.n_atoms),
        "analysis_topology": str(analysis_topology),
    }

    positions = []
    box_dimensions = []
    for ts in universe.trajectory:
        positions.append(system_atoms.positions.copy())
        box_dimensions.append(onp.asarray(ts.dimensions, dtype=onp.float64))

    return (
        onp.asarray(positions, dtype=onp.float64),
        onp.asarray(box_dimensions, dtype=onp.float64),
        system_atoms,
        atom_type_indices,
        selection_info,
    )


def sum_group_pair_energy(
    left_indices,
    right_indices,
    distances_angstrom,
    atom_type_indices,
    lj_sigmas,
    lj_epsilons,
    cutoff_nm,
):
    if len(left_indices) == 0:
        return 0.0

    left_types = atom_type_indices[left_indices]
    right_types = atom_type_indices[right_indices]
    sigmas = lj_sigmas[left_types, right_types]
    epsilons = lj_epsilons[left_types, right_types]
    distances_nm = distances_angstrom / 10.0
    inv_r = sigmas / distances_nm
    inv_r6 = inv_r**6
    inv_r12 = inv_r6**2
    cutoff_factor = 4.0 * epsilons * ((sigmas / cutoff_nm) ** 12 - (sigmas / cutoff_nm) ** 6)
    energies = 4.0 * epsilons * (inv_r12 - inv_r6) - cutoff_factor
    return float(energies.sum())


def compute_group_base_energies(
    positions,
    box_dimensions,
    atom_type_indices,
    selection_info,
    lj_sigmas,
    lj_epsilons,
    args,
):
    from MDAnalysis.lib.distances import capped_distance

    cutoff_angstrom = 10.0 * args["lj_cutoff_nm"]
    atom_type_indices = onp.asarray(atom_type_indices, dtype=onp.int32)
    aromatic_indices = selection_info["aromatic_indices"]
    backbone_indices = selection_info["backbone_indices"]
    water_indices = selection_info["water_indices"]
    fragment_ids = onp.asarray(selection_info["fragment_ids"], dtype=onp.int32)

    group_energy_columns = []
    contact_stats = {}

    for group_name in GROUP_ORDER:
        frame_energies = []
        frame_contacts = []

        for frame_idx in range(positions.shape[0]):
            frame_positions = onp.asarray(positions[frame_idx], dtype=onp.float64)
            box = onp.asarray(box_dimensions[frame_idx], dtype=onp.float64)

            if group_name == "aromatic_ff_ff":
                rel_pairs, distances = capped_distance(
                    frame_positions[aromatic_indices],
                    frame_positions[aromatic_indices],
                    max_cutoff=cutoff_angstrom,
                    box=box,
                    return_distances=True,
                )
                if len(rel_pairs) == 0:
                    left_indices = onp.asarray([], dtype=onp.int32)
                    right_indices = onp.asarray([], dtype=onp.int32)
                    distances = onp.asarray([], dtype=onp.float64)
                else:
                    left_indices = aromatic_indices[rel_pairs[:, 0]]
                    right_indices = aromatic_indices[rel_pairs[:, 1]]
                    keep_mask = left_indices < right_indices
                    if args["pair_scope"] == "intermolecular":
                        keep_mask &= fragment_ids[left_indices] != fragment_ids[right_indices]
                    left_indices = left_indices[keep_mask]
                    right_indices = right_indices[keep_mask]
                    distances = distances[keep_mask]
            elif group_name == "aromatic_water":
                rel_pairs, distances = capped_distance(
                    frame_positions[aromatic_indices],
                    frame_positions[water_indices],
                    max_cutoff=cutoff_angstrom,
                    box=box,
                    return_distances=True,
                )
                if len(rel_pairs) == 0:
                    left_indices = onp.asarray([], dtype=onp.int32)
                    right_indices = onp.asarray([], dtype=onp.int32)
                    distances = onp.asarray([], dtype=onp.float64)
                else:
                    left_indices = aromatic_indices[rel_pairs[:, 0]]
                    right_indices = water_indices[rel_pairs[:, 1]]
            else:
                rel_pairs, distances = capped_distance(
                    frame_positions[backbone_indices],
                    frame_positions[water_indices],
                    max_cutoff=cutoff_angstrom,
                    box=box,
                    return_distances=True,
                )
                if len(rel_pairs) == 0:
                    left_indices = onp.asarray([], dtype=onp.int32)
                    right_indices = onp.asarray([], dtype=onp.int32)
                    distances = onp.asarray([], dtype=onp.float64)
                else:
                    left_indices = backbone_indices[rel_pairs[:, 0]]
                    right_indices = water_indices[rel_pairs[:, 1]]

            frame_contacts.append(int(len(left_indices)))
            frame_energies.append(
                sum_group_pair_energy(
                    left_indices,
                    right_indices,
                    distances,
                    atom_type_indices,
                    lj_sigmas,
                    lj_epsilons,
                    args["lj_cutoff_nm"],
                )
            )

        frame_energies = onp.asarray(frame_energies, dtype=onp.float64)
        frame_contacts = onp.asarray(frame_contacts, dtype=onp.int32)
        group_energy_columns.append(frame_energies)
        contact_stats[group_name] = {
            "mean_contacts": float(frame_contacts.mean()) if len(frame_contacts) else 0.0,
            "max_contacts": int(frame_contacts.max()) if len(frame_contacts) else 0,
            "min_contacts": int(frame_contacts.min()) if len(frame_contacts) else 0,
        }

    base_group_energies = jnp.asarray(onp.stack(group_energy_columns, axis=1), dtype=jnp.float64)
    return base_group_energies, contact_stats


def build_type_sets_from_peptide(peptide_itp, aromatic_atom_names, backbone_atom_names):
    peptide_records = read_peptide_atom_records(peptide_itp)
    aromatic_types = sorted(
        {record["type"] for record in peptide_records if record["name"] in aromatic_atom_names}
    )
    backbone_types = sorted(
        {record["type"] for record in peptide_records if record["name"] in backbone_atom_names}
    )
    if not aromatic_types:
        raise ValueError(f"No aromatic bead types were found in {peptide_itp}")
    if not backbone_types:
        raise ValueError(f"No backbone bead types were found in {peptide_itp}")
    return aromatic_types, backbone_types


def build_group_masks(aromatic_types, backbone_types, water_types):
    n_bead_types = len(utils.bead_types)

    def indices_for(type_names):
        return [utils.bead_type_to_idx[type_name] for type_name in type_names]

    aromatic_indices = indices_for(aromatic_types)
    backbone_indices = indices_for(backbone_types)
    water_indices = indices_for([type_name for type_name in water_types if type_name in utils.bead_type_to_idx])
    if not water_indices:
        raise ValueError("No valid water bead types were found for the selected force field")

    masks = {group_name: onp.zeros((n_bead_types, n_bead_types), dtype=onp.bool_) for group_name in GROUP_ORDER}

    masks["aromatic_ff_ff"][onp.ix_(aromatic_indices, aromatic_indices)] = True
    masks["aromatic_water"][onp.ix_(aromatic_indices, water_indices)] = True
    masks["aromatic_water"][onp.ix_(water_indices, aromatic_indices)] = True
    masks["backbone_water"][onp.ix_(backbone_indices, water_indices)] = True
    masks["backbone_water"][onp.ix_(water_indices, backbone_indices)] = True
    return masks


def merge_group_masks(group_masks_by_system):
    merged_masks = {
        group_name: onp.zeros_like(next(iter(group_masks_by_system.values()))[group_name])
        for group_name in GROUP_ORDER
    }
    for masks in group_masks_by_system.values():
        for group_name in GROUP_ORDER:
            merged_masks[group_name] |= masks[group_name]
    return merged_masks


def apply_group_scales_to_epsilons(base_epsilons, group_masks, group_scales):
    scaled_epsilons = jnp.asarray(base_epsilons, dtype=jnp.float64)
    for group_name in GROUP_ORDER:
        mask = jnp.asarray(group_masks[group_name])
        scaled_epsilons = jnp.where(mask, scaled_epsilons * group_scales[group_name], scaled_epsilons)
    return scaled_epsilons


def choose_optimizer(optimizer_type, learning_rate):
    if optimizer_type == "sgd":
        # Plain gradient descent: the ONLY rule on this list under which the
        # gradient's own magnitude sets the step size. Every other entry
        # divides the gradient by an accumulated norm (adam/rmsprop/adagrad/
        # yogi, per coordinate; lamb/lars/fromage, per layer), which is what
        # makes every trained group move by nearly the same amount whatever
        # the loss asked for -- measured across all sixteen finished runs,
        # important.md Q88 and reports/parameter_weighting.pdf. Added
        # 2026-08-22 so the comparison can be run inside the real loop; the
        # default is unchanged, so no existing run is affected.
        return optax.sgd(learning_rate=learning_rate)
    if optimizer_type == "adam":
        return optax.adam(learning_rate=learning_rate)
    if optimizer_type == "rmsprop":
        return optax.rmsprop(learning_rate=learning_rate)
    if optimizer_type == "lamb":
        return optax.lamb(learning_rate=learning_rate)
    if optimizer_type == "adagrad":
        return optax.adagrad(learning_rate=learning_rate)
    if optimizer_type == "lbfgs":
        return optax.lbfgs(learning_rate=learning_rate)
    if optimizer_type == "lars":
        return optax.lars(learning_rate=learning_rate)
    if optimizer_type == "fromage":
        return optax.fromage(learning_rate=learning_rate)
    if optimizer_type == "yogi":
        return optax.yogi(learning_rate=learning_rate)
    raise ValueError(f"Invalid optimizer type: {optimizer_type}")


def parse_include_filenames(topology_path):
    include_files = []
    with open(topology_path, "r") as handle:
        for line in handle:
            stripped = line.strip()
            if not stripped.startswith("#include"):
                continue
            include_name = stripped.split('"')[1]
            include_files.append(include_name)
    return include_files


def load_ff_targets(targets_dir, args):
    target_fpaths = [fpath for fpath in Path(targets_dir).glob("**/*") if fpath.suffix == ".yaml"]
    if not target_fpaths:
        raise ValueError(f"No .yaml target files were found in {targets_dir}")

    n_ap_targets = 0
    system_temps = {}
    target_info = {}
    sim_specs = {}

    for target_fpath in target_fpaths:
        with open(target_fpath, "r") as handle:
            all_target_data = json.load(handle)

        system_name = all_target_data["system"]
        base_sim_block = all_target_data.get("Simulation", {})
        if "Temperature" not in all_target_data:
            raise ValueError(f"Missing Temperature block in {target_fpath}")

        for temp_key, temp_data in all_target_data["Temperature"].items():
            temperature = parse_temperature_key(temp_key)
            ap_block = temp_data.get("AP")
            if ap_block is None:
                raise ValueError(f"Missing AP target block for {system_name} at {temp_key} in {target_fpath}")

            sim_block = dict(base_sim_block)
            sim_block.update(temp_data.get("Simulation", {}))

            template_dir = resolve_path(target_fpath.parent, sim_block["template_dir"])
            topology_path = resolve_path(template_dir, sim_block["topology"])
            index_path = resolve_path(template_dir, sim_block["index"])
            initial_structure_path = resolve_path(template_dir, sim_block["initial_structure"])
            peptide_itp_path = resolve_path(template_dir, sim_block["peptide_itp"])

            if not template_dir.is_dir():
                raise ValueError(f"Template directory does not exist: {template_dir}")
            for required_path in (topology_path, index_path, initial_structure_path, peptide_itp_path):
                if not required_path.exists():
                    raise ValueError(f"Required target input does not exist: {required_path}")

            include_files = parse_include_filenames(topology_path)
            for include_name in include_files:
                include_path = resolve_path(template_dir, include_name)
                if not include_path.exists():
                    raise ValueError(f"Topology include does not exist: {include_path}")

            morphology_target_info, morphology_gate_info = morphology_metrics.build_morphology_target_block(
                temp_data.get("Morphology", {}),
                temp_data.get("MorphologyGate", {}),
                args["tail_fraction"],
                args["min_tail_frames"],
            )
            target_info.setdefault(system_name, {})[temperature] = {
                "AP": {
                    "target": float(ap_block.get("target", self_assembly.FF_TUBE_AP_TARGET)),
                    "lower": float(ap_block.get("lower", self_assembly.FF_TUBE_AP_LOWER)),
                    "upper": float(ap_block.get("upper", self_assembly.FF_TUBE_AP_UPPER)),
                    "tail_fraction": float(ap_block.get("tail_fraction", args["tail_fraction"])),
                    "min_tail_frames": int(ap_block.get("min_tail_frames", args["min_tail_frames"])),
                    # Demoted guardrail weight (plan SS3/SS4); defaults to 1.0 so any
                    # target YAML lacking this key keeps the pre-existing behavior.
                    "weight": float(ap_block.get("weight", 1.0)),
                },
                "Descriptors": build_descriptor_target_block(
                    temp_data.get("Descriptors", {}),
                    args["tail_fraction"],
                    args["min_tail_frames"],
                ),
                "Morphology": morphology_target_info,
                "MorphologyGate": morphology_gate_info,
            }
            sim_specs.setdefault(system_name, {})[temperature] = {
                "template_dir": template_dir,
                "topology": topology_path,
                "index": index_path,
                "initial_structure": initial_structure_path,
                "peptide_itp": peptide_itp_path,
                "include_files": include_files,
                "temperature_label": format_temperature_label(temperature),
            }
            system_temps.setdefault(system_name, []).append(temperature)
            n_ap_targets += 1

    for system_name in system_temps:
        system_temps[system_name] = sorted(system_temps[system_name])

    return target_info, system_temps, sim_specs, n_ap_targets


def run(args):
    ray_num_cpus = args["ray_num_cpus"]
    ray_num_gpus = args["ray_num_gpus"]

    @ray.remote(num_gpus=ray_num_gpus, num_cpus=ray_num_cpus)
    def run_subprocess_ray(cmd_list):
        time.sleep(1)

        node_devices = jax.devices()
        hostname = socket.gethostbyname(socket.gethostname())

        start = time.time()
        process = subprocess.Popen(cmd_list)
        process.wait()
        end = time.time()

        return process.returncode, end - start, hostname, [str(device) for device in node_devices]

    random.seed(args["seed"])

    continue_opt = args["continue_opt"]
    serial = args["serial"]
    use_ray = args["use_ray"]
    if use_ray:
        assert not serial
    elif serial:
        assert not use_ray

    if use_ray:
        if "ip_head" in os.environ:
            ray.init(address=os.environ["ip_head"])
        else:
            ray.init()

    run_name = args["run_name"]
    gromacs_path = args["gromacs_path"]
    save_every = args["save_every"]
    optimizer_type = args["optimizer_type"]

    target_info, system_temps, sim_specs, n_ap_targets = load_ff_targets(args["targets_dir"], args)
    n_descriptor_targets = count_descriptor_targets(target_info)
    n_topdown_targets = n_ap_targets + n_descriptor_targets
    if n_topdown_targets <= 0:
        raise ValueError("At least one AP or descriptor target is required")
    systems = list(system_temps.keys())

    n_eq_steps_per_sim = args["n_eq_steps_per_sim"]
    n_steps_per_sim = args["n_steps_per_sim"]
    sample_every = args["sample_every"]
    assert n_steps_per_sim % sample_every == 0
    n_ref_states = int(n_steps_per_sim // sample_every)

    n_iters = args["n_iters"]
    learning_rate = args["lr"]
    min_neff_factor = args["min_neff_factor"]
    max_approx_iters = args["max_approx_iters"]
    min_n_eff = int(n_ref_states * min_neff_factor)

    output_dir = Path(args["output_dir"])
    run_dir = output_dir / run_name
    analysis_dir = run_dir / "analysis"
    ref_traj_dir = run_dir / "ref_traj"
    log_dir = run_dir / "log"
    obj_dir = run_dir / "obj"
    last_dir = obj_dir / "last"
    if continue_opt:
        assert run_dir.exists()
        analysis_dir.mkdir(parents=False, exist_ok=True)
    else:
        run_dir.mkdir(parents=False, exist_ok=False)
        analysis_dir.mkdir(parents=False, exist_ok=False)
        ref_traj_dir.mkdir(parents=False, exist_ok=False)
        log_dir.mkdir(parents=False, exist_ok=False)
        obj_dir.mkdir(parents=False, exist_ok=False)
        last_dir.mkdir(parents=False, exist_ok=False)

    loss_path = log_dir / "loss.txt"
    iter_params_path = log_dir / "iter_params.txt"
    resample_times_path = log_dir / "resample_times.txt"
    grads_path = log_dir / "grads.txt"
    all_losses_path = log_dir / "all_losses.txt"
    global_time_path = log_dir / "global_time.txt"
    n_effs_path = log_dir / "n_effs.txt"
    ap_loss_path = log_dir / "ap_loss.txt"
    aps_path = log_dir / "aps.txt"
    descriptor_loss_path = log_dir / "descriptor_loss.txt"
    descriptor_scores_path = log_dir / "descriptor_scores.txt"
    final_sasa_path = log_dir / "final_sasa.txt"
    group_scales_path = log_dir / "group_scales.txt"
    morphology_loss_path = log_dir / "morphology_loss.txt"
    morphology_scores_path = log_dir / "morphology_scores.txt"
    asphericity_path = log_dir / "asphericity.txt"
    sphericity_path = log_dir / "sphericity.txt"
    radial_std_path = log_dir / "radial_std.txt"
    extent_fraction_path = log_dir / "extent_fraction.txt"
    dominant_fraction_path = log_dir / "dominant_fraction.txt"
    hollow_soft_path = log_dir / "hollow_soft.txt"
    lockstep_divergence_path = log_dir / "lockstep_divergence.txt"
    optimizer_iteration_timing_path = log_dir / "optimizer_iteration_timing.csv"
    total_timing_summary_path = log_dir / "total_timing_summary.txt"

    analysis_scripts_dir = Path(__file__).resolve().parent / "analyses"
    run_opt_analysis_script = analysis_scripts_dir / "run_opt_ff_analyses.sh"
    plot_opt_analysis_script = analysis_scripts_dir / "plot_opt_ff_analyses.sh"

    params_str = f"n_ref_states: {n_ref_states}\n"
    params_str += f"n_ap_targets: {n_ap_targets}\n"
    params_str += f"n_descriptor_targets: {n_descriptor_targets}\n"
    params_str += f"n_topdown_targets: {n_topdown_targets}\n"
    hidden_param_keys = {"swarmcg_w0", "swarmcg_w2", "swarmcg_w3", "swarmcg_eps_tm"}
    for key, value in args.items():
        if key in hidden_param_keys:
            continue
        params_str += f"{key}: {value}\n"
    with open(log_dir / "params.txt", "w") as handle:
        handle.write(params_str)

    aromatic_atom_names = parse_csv_names(args["aromatic_atom_names"])
    backbone_atom_names = parse_csv_names(args["backbone_atom_names"])
    water_bead_types = parse_csv_names(args["water_bead_types"])

    system_group_masks = {}
    for system_name in systems:
        example_temp = system_temps[system_name][0]
        peptide_itp = sim_specs[system_name][example_temp]["peptide_itp"]
        aromatic_types, backbone_types = build_type_sets_from_peptide(
            peptide_itp,
            aromatic_atom_names,
            backbone_atom_names,
        )
        system_group_masks[system_name] = build_group_masks(
            aromatic_types,
            backbone_types,
            water_bead_types,
        )
    global_group_masks = merge_group_masks(system_group_masks)

    base_lj_epsilons, base_lj_sigmas = utils.read_lj_params(
        fpath=Path(__file__).resolve().parent / "data" / "params" / "m3" / NONBONDED_FILE_NAME
    )
    base_lj_epsilons = jnp.asarray(base_lj_epsilons, dtype=jnp.float64)
    base_lj_sigmas = jnp.asarray(base_lj_sigmas, dtype=jnp.float64)

    if continue_opt:
        init_params = jnp.load(last_dir / "params_subset.npy", allow_pickle=True).item()
    else:
        init_params = {
            "lj_groups": {
                "log_scales": jnp.asarray(
                    onp.log(
                        [
                            args[GROUP_INITIAL_SCALE_ATTRS[group_name]]
                            for group_name in GROUP_ORDER
                        ]
                    ),
                    dtype=jnp.float64,
                )
            }
        }

    timing_fieldnames = [
        "iteration_index",
        "reference_iter_label",
        "had_resample",
        "resample_reason_codes",
        "pre_gradient_seconds",
        "resample_wall_seconds",
        "reference_simulation_seconds",
        "reference_processing_seconds",
        "post_resample_gradient_seconds",
        "parameter_update_and_save_seconds",
        "auto_iteration_analysis_seconds",
        "iteration_total_seconds",
        "analysis_status",
    ]

    def ensure_csv_header(csv_path, fieldnames):
        if csv_path.exists():
            return
        with open(csv_path, "w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()

    def append_csv_row(csv_path, fieldnames, row):
        ensure_csv_header(csv_path, fieldnames)
        with open(csv_path, "a", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writerow(row)

    def trim_iteration_csv(csv_path, fieldnames, max_iteration_index):
        if not csv_path.exists():
            return

        with open(csv_path, "r", newline="") as handle:
            reader = csv.DictReader(handle)
            kept_rows = []
            for row in reader:
                try:
                    row_iteration = int(row["iteration_index"])
                except (KeyError, TypeError, ValueError):
                    continue
                if row_iteration <= max_iteration_index:
                    kept_rows.append(row)

        with open(csv_path, "w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(kept_rows)

    def maybe_float(value):
        try:
            return float(value)
        except (TypeError, ValueError):
            return value

    def nested_float_dict(nested_values):
        converted = {}
        for outer_key, inner_values in nested_values.items():
            if isinstance(inner_values, dict):
                converted[str(outer_key)] = nested_float_dict(inner_values)
            else:
                converted[str(outer_key)] = maybe_float(inner_values)
        return converted

    def discover_analyzed_reference_iters():
        analyzed_iters = set()
        if not analysis_dir.exists():
            return analyzed_iters

        for iter_dir in analysis_dir.glob("iter*"):
            if not iter_dir.is_dir():
                continue
            iter_suffix = iter_dir.name.replace("iter", "", 1)
            if not iter_suffix.isdigit():
                continue
            for child in iter_dir.iterdir():
                if child.is_dir() and child.name != "summary":
                    analyzed_iters.add(int(iter_suffix))
                    break
        return analyzed_iters

    def run_incremental_iteration_analysis(reference_iter_idx):
        iter_label = f"iter{reference_iter_idx}"
        summary_dir = analysis_dir / iter_label / "summary"
        summary_dir.mkdir(parents=True, exist_ok=True)
        runner_log_path = summary_dir / "analysis_runner.log"

        if not run_opt_analysis_script.is_file():
            message = f"Missing analysis script: {run_opt_analysis_script}"
            with open(runner_log_path, "a") as handle:
                handle.write(f"{message}\n")
            return {
                "success": False,
                "status": "missing_script",
                "elapsed_seconds": 0.0,
                "message": message,
                "log_path": str(runner_log_path),
            }

        env = os.environ.copy()
        env["GMX_BIN"] = gromacs_path
        env["GMX_MAXBACKUP"] = "-1"
        env["FF_ANALYSIS_ITER_FILTER"] = iter_label

        start = time.time()
        result = subprocess.run(
            ["bash", str(run_opt_analysis_script), str(run_dir)],
            capture_output=True,
            text=True,
            check=False,
            env=env,
        )
        elapsed_seconds = time.time() - start

        with open(runner_log_path, "a") as handle:
            handle.write(f"Iteration analysis for {iter_label}\n")
            handle.write(f"Return code: {result.returncode}\n")
            if result.stdout:
                handle.write("stdout:\n")
                handle.write(result.stdout)
                if not result.stdout.endswith("\n"):
                    handle.write("\n")
            if result.stderr:
                handle.write("stderr:\n")
                handle.write(result.stderr)
                if not result.stderr.endswith("\n"):
                    handle.write("\n")
            handle.write("\n")

        success = result.returncode == 0
        status = "completed" if success else "failed"
        message = f"Per-iteration analysis {status} for {iter_label}"
        if not success and result.stderr:
            message = result.stderr.strip().splitlines()[-1]

        return {
            "success": success,
            "status": status,
            "elapsed_seconds": elapsed_seconds,
            "message": message,
            "log_path": str(runner_log_path),
        }

    def run_iteration_plotting(reference_iter_idx):
        iter_label = f"iter{reference_iter_idx}"
        summary_dir = analysis_dir / iter_label / "summary"
        summary_dir.mkdir(parents=True, exist_ok=True)
        runner_log_path = summary_dir / "plot_runner.log"

        if not plot_opt_analysis_script.is_file():
            message = f"Missing plotting script: {plot_opt_analysis_script}"
            with open(runner_log_path, "a") as handle:
                handle.write(f"{message}\n")
            return {
                "success": False,
                "status": "missing_script",
                "elapsed_seconds": 0.0,
                "message": message,
                "log_path": str(runner_log_path),
            }

        env = os.environ.copy()
        env["FF_PLOT_PYTHON"] = sys.executable
        env["FF_ANALYSIS_ITER_FILTER"] = iter_label

        start = time.time()
        result = subprocess.run(
            ["bash", str(plot_opt_analysis_script), str(run_dir)],
            capture_output=True,
            text=True,
            check=False,
            env=env,
        )
        elapsed_seconds = time.time() - start

        with open(runner_log_path, "a") as handle:
            handle.write(f"Iteration plotting for {iter_label}\n")
            handle.write(f"Return code: {result.returncode}\n")
            if result.stdout:
                handle.write("stdout:\n")
                handle.write(result.stdout)
                if not result.stdout.endswith("\n"):
                    handle.write("\n")
            if result.stderr:
                handle.write("stderr:\n")
                handle.write(result.stderr)
                if not result.stderr.endswith("\n"):
                    handle.write("\n")
            handle.write("\n")

        success = result.returncode == 0
        status = "completed" if success else "failed"
        message = f"Per-iteration plotting {status} for {iter_label}"
        if not success and result.stderr:
            message = result.stderr.strip().splitlines()[-1]

        return {
            "success": success,
            "status": status,
            "elapsed_seconds": elapsed_seconds,
            "message": message,
            "log_path": str(runner_log_path),
        }

    def run_overview_analysis():
        overview_dir = analysis_dir / "overview"
        overview_dir.mkdir(parents=True, exist_ok=True)
        runner_log_path = overview_dir / "plot_runner.log"

        if not plot_opt_analysis_script.is_file():
            message = f"Missing overview plotting script: {plot_opt_analysis_script}"
            with open(runner_log_path, "a") as handle:
                handle.write(f"{message}\n")
            return {
                "success": False,
                "status": "missing_script",
                "elapsed_seconds": 0.0,
                "message": message,
                "log_path": str(runner_log_path),
            }

        env = os.environ.copy()
        env["FF_PLOT_PYTHON"] = sys.executable
        start = time.time()
        result = subprocess.run(
            ["bash", str(plot_opt_analysis_script), str(run_dir)],
            capture_output=True,
            text=True,
            check=False,
            env=env,
        )
        elapsed_seconds = time.time() - start

        with open(runner_log_path, "a") as handle:
            handle.write("Overview plotting\n")
            handle.write(f"Return code: {result.returncode}\n")
            if result.stdout:
                handle.write("stdout:\n")
                handle.write(result.stdout)
                if not result.stdout.endswith("\n"):
                    handle.write("\n")
            if result.stderr:
                handle.write("stderr:\n")
                handle.write(result.stderr)
                if not result.stderr.endswith("\n"):
                    handle.write("\n")
            handle.write("\n")

        success = result.returncode == 0
        status = "completed" if success else "failed"
        message = "Overview plotting completed" if success else "Overview plotting failed"
        if not success and result.stderr:
            message = result.stderr.strip().splitlines()[-1]

        return {
            "success": success,
            "status": status,
            "elapsed_seconds": elapsed_seconds,
            "message": message,
            "log_path": str(runner_log_path),
        }

    def write_iteration_workflow_summary(
        iter_idx,
        reference_iter_idx,
        loss_value,
        n_effs,
        curr_ap_values,
        curr_descriptor_values,
        curr_morphology_values,
        curr_group_scales,
        timing_record,
        low_neff_triggers,
        max_approx_triggers,
        analysis_result,
    ):
        summary_dir = analysis_dir / f"iter{iter_idx}" / "summary"
        summary_dir.mkdir(parents=True, exist_ok=True)
        summary_path = summary_dir / "workflow_summary.txt"

        n_eff_text = pprint.pformat(nested_float_dict(n_effs))
        ap_text = pprint.pformat(nested_float_dict(curr_ap_values))
        descriptor_text = pprint.pformat(nested_float_dict(curr_descriptor_values))
        morphology_text = pprint.pformat(nested_float_dict(curr_morphology_values))
        group_scale_text = pprint.pformat({name: float(value) for name, value in curr_group_scales.items()})

        summary_lines = [
            f"Optimizer iteration: {iter_idx}",
            f"Reference trajectory used: iter{reference_iter_idx}",
            f"Resampled reference states this iteration: {timing_record['had_resample']}",
            f"Loss: {float(loss_value):.12f}",
            f"Analysis status: {analysis_result['status']}",
            "",
            "Concept summary:",
            "- Reweighted the currently active reference states to evaluate AP loss and any descriptor losses that have explicit targets configured for the grouped LJ scales.",
        ]

        if timing_record["had_resample"] == "yes":
            trigger_bits = []
            if low_neff_triggers:
                trigger_bits.append("effective sample size dropped below the configured threshold")
            if max_approx_triggers:
                trigger_bits.append("the maximum number of approximation-only iterations was reached")
            trigger_text = "; ".join(trigger_bits) if trigger_bits else "a resample condition was met"
            summary_lines.extend(
                [
                    f"- Triggered a fresh MD resample because {trigger_text}.",
                    f"- Generated new reference trajectory data in ref_traj/iter{reference_iter_idx} and recomputed the loss/gradient on those refreshed frames.",
                    "- Saved the updated optimizer state and parameter checkpoint after applying the gradient step.",
                ]
            )
        else:
            summary_lines.extend(
                [
                    f"- Reused previously generated reference trajectory iter{reference_iter_idx}; no new MD was launched because the reuse criteria stayed acceptable.",
                    "- Saved the updated optimizer state and parameter checkpoint after applying the gradient step.",
                ]
            )

        if analysis_result["status"] == "completed":
            summary_lines.append(
                f"- Ran automatic structural analysis for iter{reference_iter_idx}; see {analysis_result['log_path']} for the raw runner log."
            )
        elif analysis_result["status"] == "skipped_already_analyzed":
            summary_lines.append(
                f"- Skipped structural analysis because iter{reference_iter_idx} had already been analyzed earlier in this run."
            )
        else:
            summary_lines.append(f"- Structural analysis status: {analysis_result['message']}")

        summary_lines.extend(
            [
                "",
                "Current metrics:",
                f"Neff values: {n_eff_text}",
                f"AP values: {ap_text}",
                f"Descriptor values: {descriptor_text}",
                f"Morphology values: {morphology_text}",
                f"Group scales: {group_scale_text}",
                "",
                "Timing (seconds):",
                f"pre_gradient_seconds: {timing_record['pre_gradient_seconds']:.6f}",
                f"resample_wall_seconds: {timing_record['resample_wall_seconds']:.6f}",
                f"reference_simulation_seconds: {timing_record['reference_simulation_seconds']:.6f}",
                f"reference_processing_seconds: {timing_record['reference_processing_seconds']:.6f}",
                f"post_resample_gradient_seconds: {timing_record['post_resample_gradient_seconds']:.6f}",
                f"parameter_update_and_save_seconds: {timing_record['parameter_update_and_save_seconds']:.6f}",
                f"auto_iteration_analysis_seconds: {timing_record['auto_iteration_analysis_seconds']:.6f}",
                f"iteration_total_seconds: {timing_record['iteration_total_seconds']:.6f}",
            ]
        )

        if low_neff_triggers:
            summary_lines.extend(["", "Low-Neff triggers:", *[f"- {line}" for line in low_neff_triggers]])
        if max_approx_triggers:
            summary_lines.extend(["", "Max-approx triggers:", *[f"- {line}" for line in max_approx_triggers]])

        with open(summary_path, "w") as handle:
            handle.write("\n".join(summary_lines) + "\n")

    def write_total_timing_summary(initial_reference_info, iteration_timing_rows, overview_result, invocation_seconds):
        recorded_rows = []
        if optimizer_iteration_timing_path.exists():
            with open(optimizer_iteration_timing_path, "r", newline="") as handle:
                reader = csv.DictReader(handle)
                for row in reader:
                    recorded_rows.append(
                        {
                            "pre_gradient_seconds": float(row.get("pre_gradient_seconds", 0.0) or 0.0),
                            "resample_wall_seconds": float(row.get("resample_wall_seconds", 0.0) or 0.0),
                            "reference_simulation_seconds": float(row.get("reference_simulation_seconds", 0.0) or 0.0),
                            "reference_processing_seconds": float(row.get("reference_processing_seconds", 0.0) or 0.0),
                            "post_resample_gradient_seconds": float(row.get("post_resample_gradient_seconds", 0.0) or 0.0),
                            "parameter_update_and_save_seconds": float(row.get("parameter_update_and_save_seconds", 0.0) or 0.0),
                            "auto_iteration_analysis_seconds": float(row.get("auto_iteration_analysis_seconds", 0.0) or 0.0),
                            "iteration_total_seconds": float(row.get("iteration_total_seconds", 0.0) or 0.0),
                        }
                    )

        if not recorded_rows:
            recorded_rows = iteration_timing_rows

        total_pre_gradient = sum(row["pre_gradient_seconds"] for row in recorded_rows)
        total_resample = sum(row["resample_wall_seconds"] for row in recorded_rows)
        total_reference_simulation = sum(row["reference_simulation_seconds"] for row in recorded_rows)
        total_reference_processing = sum(row["reference_processing_seconds"] for row in recorded_rows)
        total_post_gradient = sum(row["post_resample_gradient_seconds"] for row in recorded_rows)
        total_parameter_update = sum(row["parameter_update_and_save_seconds"] for row in recorded_rows)
        total_auto_iteration_analysis = sum(row["auto_iteration_analysis_seconds"] for row in recorded_rows)
        total_iteration_time = sum(row["iteration_total_seconds"] for row in recorded_rows)

        summary_lines = [
            "Short-peptide self-assembly timing summary",
            f"Recorded optimizer iterations: {len(recorded_rows)}",
            f"Initial reference generation wall time: {initial_reference_info['wall_seconds']:.6f}",
            f"Initial reference simulation time: {initial_reference_info['simulation_seconds']:.6f}",
            f"Initial reference processing time: {initial_reference_info['reference_processing_seconds']:.6f}",
            f"Total pre-gradient time across optimizer iterations: {total_pre_gradient:.6f}",
            f"Total resample wall time across optimizer iterations: {total_resample:.6f}",
            f"Total reference simulation time across optimizer iterations: {total_reference_simulation:.6f}",
            f"Total reference processing time across optimizer iterations: {total_reference_processing:.6f}",
            f"Total post-resample gradient time: {total_post_gradient:.6f}",
            f"Total parameter update and save time: {total_parameter_update:.6f}",
            f"Total automatic per-iteration analysis time: {total_auto_iteration_analysis:.6f}",
            f"Total optimizer iteration wall time: {total_iteration_time:.6f}",
            f"Overview plotting status: {overview_result['status']}",
            f"Overview plotting time: {overview_result['elapsed_seconds']:.6f}",
            f"Overall invocation wall time: {invocation_seconds:.6f}",
        ]

        with open(total_timing_summary_path, "w") as handle:
            handle.write("\n".join(summary_lines) + "\n")

    def get_full_params(base_params):
        log_scales = base_params["lj_groups"]["log_scales"]
        scale_values = jnp.exp(log_scales)
        group_scales = {
            group_name: scale_values[idx] for idx, group_name in enumerate(GROUP_ORDER)
        }
        lj_epsilons = apply_group_scales_to_epsilons(base_lj_epsilons, global_group_masks, group_scales)
        return {
            "group_scales": group_scales,
            "lj": {
                "epsilons": lj_epsilons,
                "sigmas": base_lj_sigmas,
            },
        }

    templates_dir = Path(__file__).resolve().parent / "templates"
    eq_template_fpath = templates_dir / "ff_eq.mdp"
    prod_template_fpath = templates_dir / "ff_md.mdp"

    def setup_ff_sim(params, system_name, system_temp, iter_dir, prev_basedir):
        sim_spec = sim_specs[system_name][system_temp]

        system_dir = iter_dir / system_name
        system_dir.mkdir(parents=False, exist_ok=True)
        iter_sim_dir = system_dir / sim_spec["temperature_label"]
        iter_sim_dir.mkdir(parents=False, exist_ok=False)

        if prev_basedir is None:
            initial_position_path = sim_spec["initial_structure"]
        else:
            initial_position_path = (
                prev_basedir / system_name / sim_spec["temperature_label"] / "md.gro"
            )
            if not initial_position_path.exists():
                raise ValueError(f"Missing previous-iteration structure: {initial_position_path}")

        shutil.copyfile(sim_spec["topology"], iter_sim_dir / "topol.top")
        shutil.copyfile(sim_spec["index"], iter_sim_dir / "index.ndx")
        shutil.copyfile(initial_position_path, iter_sim_dir / "md_input.gro")
        for include_name in sim_spec["include_files"]:
            shutil.copyfile(sim_spec["template_dir"] / include_name, iter_sim_dir / include_name)

        params_full = get_full_params(params)
        utils.update_lj_params(
            onp.asarray(params_full["lj"]["epsilons"], dtype=onp.float64),
            onp.asarray(params_full["lj"]["sigmas"], dtype=onp.float64),
            iter_sim_dir / NONBONDED_FILE_NAME,
        )

        utils.fill_template(
            eq_template_fpath,
            iter_sim_dir / "eq.mdp",
            n_eq_steps=n_eq_steps_per_sim,
            sample_every=sample_every,
            sym_temp=system_temp,
        )
        utils.fill_template(
            prod_template_fpath,
            iter_sim_dir / "md.mdp",
            n_prod_steps=n_steps_per_sim,
            sample_every=sample_every,
            sym_temp=system_temp,
        )

        return iter_sim_dir

    def process_ff_sim(params, system_name, system_temp, iter_dir, local_target_info):
        iter_sim_dir = iter_dir / system_name / sim_specs[system_name][system_temp]["temperature_label"]
        time_path = iter_sim_dir / "time.txt"
        descriptor_output_dir = iter_sim_dir / "descriptor_results"

        traj_path = iter_sim_dir / "md.trr"
        if not traj_path.exists():
            traj_path = iter_sim_dir / "md.xtc"
        if not traj_path.exists():
            raise ValueError(f"Missing production trajectory in {iter_sim_dir}")

        start = time.time()
        positions, box_dimensions, _, atom_type_indices, selection_info = load_selected_reference_data(
            iter_sim_dir / "eq.gro",
            traj_path,
            args,
            sim_specs[system_name][system_temp]["peptide_itp"],
        )
        _, sasa_values = compute_sasa_timeseries(
            gromacs_path,
            iter_sim_dir / "eq.gro",
            traj_path,
            args["ap_ndx_command"],
        )
        _, ref_energies = extract_energy_series(
            gromacs_path,
            iter_sim_dir / "md.edr",
            iter_sim_dir / "md.tpr",
            "Potential",
            iter_sim_dir / "energies_gromacs_potential.xvg",
        )
        run_descriptor_suite(
            args["descriptors_root"],
            descriptor_output_dir,
            iter_sim_dir / "eq.gro",
            traj_path,
            args["descriptor_selection"],
            args["descriptor_conda_env"],
            first=args["descriptor_first_frame"],
            last=args["descriptor_last_frame"],
            skip=args["descriptor_skip_frame"],
            descriptor_python_path=args.get("descriptor_python_path"),
        )
        _desc_atoms_per_mol = len(
            read_peptide_atom_records(sim_specs[system_name][system_temp]["peptide_itp"])
        )
        _desc_n_peptides = selection_info["n_peptide_atoms"] // _desc_atoms_per_mol
        descriptor_series_dict, descriptor_source_paths = load_descriptor_series(
            descriptor_output_dir,
            n_peptides=_desc_n_peptides,
            n_beads_per_peptide=_desc_atoms_per_mol,
        )
        end = time.time()
        with open(time_path, "a+") as handle:
            handle.write(f"Loading and observable extraction: {end - start}\n")

        # Take the last n_ref_states frames from each series.  Different descriptors
        # disagree on whether they emit a frame-0 record (ADI skips it; TFI/SFI/VFI/FFI
        # include it), and the EDR always includes step-0.  Slicing from the tail is
        # robust to all these cases without counting frames explicitly.
        positions = positions[-n_ref_states:]
        box_dimensions = box_dimensions[-n_ref_states:]
        sasa_values = onp.asarray(sasa_values[-n_ref_states:], dtype=onp.float64)
        ref_energies = jnp.asarray(ref_energies[-n_ref_states:], dtype=jnp.float64)
        descriptor_series_dict = {
            descriptor_name: onp.asarray(series[-n_ref_states:], dtype=onp.float64)
            for descriptor_name, series in descriptor_series_dict.items()
        }

        n_frames = min(positions.shape[0], box_dimensions.shape[0], sasa_values.shape[0], ref_energies.shape[0])
        for series in descriptor_series_dict.values():
            n_frames = min(n_frames, series.shape[0])
        positions = positions[:n_frames]
        box_dimensions = box_dimensions[:n_frames]
        sasa_values = jnp.asarray(sasa_values[:n_frames], dtype=jnp.float64)
        ref_energies = ref_energies[:n_frames]
        descriptor_series_dict = {
            descriptor_name: jnp.asarray(series[:n_frames], dtype=jnp.float64)
            for descriptor_name, series in descriptor_series_dict.items()
        }
        if n_frames != n_ref_states:
            raise ValueError(
                f"Expected {n_ref_states} reference states for {system_name} at {system_temp}K, found {n_frames}"
            )

        # In-repo (numpy/scipy) shape observables -- NOT JAX, NOT in the gradient
        # path: precomputed once on these fixed reference frames, exactly like
        # descriptor_series_dict above and base_group_energies below. Only the
        # Boltzmann importance weights (loss_fn) are ever differentiated; see
        # observables/shape.py module docstring and plan SS7 Phase 2.
        start = time.time()
        peptide_positions = positions[:, selection_info["peptide_indices"], :]
        shape_series_dict = shape_observable.compute_shape_series(onp.asarray(peptide_positions))
        shape_series_dict = {
            field_name: jnp.asarray(series, dtype=jnp.float64)
            for field_name, series in shape_series_dict.items()
        }
        end = time.time()
        with open(time_path, "a+") as handle:
            handle.write(f"Computing in-repo shape series: {end - start}\n")

        start = time.time()
        base_group_energies, contact_stats = compute_group_base_energies(
            positions,
            box_dimensions,
            atom_type_indices,
            selection_info,
            onp.asarray(base_lj_sigmas),
            onp.asarray(base_lj_epsilons),
            args,
        )
        end = time.time()
        with open(time_path, "a+") as handle:
            handle.write(f"Computing grouped LJ base energies: {end - start}\n")

        params_full = get_full_params(params)
        scale_vector = jnp.asarray(
            [params_full["group_scales"][group_name] for group_name in GROUP_ORDER],
            dtype=jnp.float64,
        )
        ref_selected_group_energies = jnp.dot(base_group_energies, scale_vector)
        ref_energy_corrections = ref_energies - ref_selected_group_energies

        ap_block = local_target_info[system_name][system_temp]["AP"]
        tail_start = self_assembly.tail_window_start(
            sasa_values.shape[0], ap_block["tail_fraction"], ap_block["min_tail_frames"]
        )
        raw_tail_mean_sasa = float(jnp.mean(sasa_values[tail_start:]))
        raw_ap = float(self_assembly.aggregation_propensity(sasa_values[0], raw_tail_mean_sasa))
        descriptor_target_info = local_target_info[system_name][system_temp]["Descriptors"]
        raw_descriptor_values = {}
        for descriptor_name, descriptor_block in descriptor_target_info.items():
            descriptor_tail_start = self_assembly.tail_window_start(
                descriptor_series_dict[descriptor_name].shape[0],
                descriptor_block["tail_fraction"],
                descriptor_block["min_tail_frames"],
            )
            raw_descriptor_values[descriptor_name] = float(
                jnp.mean(descriptor_series_dict[descriptor_name][descriptor_tail_start:])
            )

        morphology_target_info = local_target_info[system_name][system_temp]["Morphology"]
        raw_shape_values = {}
        for axis_name, axis_block in morphology_target_info.items():
            axis_series = shape_series_dict[axis_block["series_field"]]
            axis_tail_start = self_assembly.tail_window_start(
                axis_series.shape[0], axis_block["tail_fraction"], axis_block["min_tail_frames"]
            )
            raw_shape_values[axis_name] = float(jnp.mean(axis_series[axis_tail_start:]))

        with open(iter_sim_dir / "summary.txt", "a+") as handle:
            handle.write(f"Raw AP (tail mean): {raw_ap}\n")
            handle.write(f"Initial SASA: {float(sasa_values[0])}\n")
            handle.write(f"Raw tail-mean SASA: {raw_tail_mean_sasa}\n")
            handle.write(
                f"Descriptor targets: {pprint.pformat(summarize_raw_descriptor_targets(descriptor_target_info))}\n"
            )
            handle.write(f"Raw descriptor tail means: {pprint.pformat(raw_descriptor_values)}\n")
            handle.write(f"Descriptor source CSVs: {pprint.pformat(descriptor_source_paths)}\n")
            handle.write(f"Raw morphology tail means: {pprint.pformat(raw_shape_values)}\n")
            handle.write(f"Contact stats: {pprint.pformat(contact_stats)}\n")

        return {
            "ref_energies": ref_energies,
            "ref_energy_corrections": ref_energy_corrections,
            "base_group_energies": base_group_energies,
            "sasa_values": sasa_values,
            "descriptor_series": descriptor_series_dict,
            "shape_series": shape_series_dict,
            "contact_stats": contact_stats,
            "raw_ap": raw_ap,
            "raw_descriptors": raw_descriptor_values,
            "raw_shape_values": raw_shape_values,
            "target_info": {
                "AP": deepcopy(ap_block),
                "Descriptors": deepcopy(descriptor_target_info),
                "Morphology": deepcopy(morphology_target_info),
                "MorphologyGate": deepcopy(local_target_info[system_name][system_temp]["MorphologyGate"]),
            },
            "n_peptide_atoms": selection_info["n_peptide_atoms"],
            "n_water_atoms": selection_info["n_water_atoms"],
        }

    target_info_ref = ray.put(target_info) if use_ray else None

    if use_ray:

        @ray.remote(num_gpus=ray_num_gpus, num_cpus=ray_num_cpus)
        def run_processing_ray(params, system_name, system_temp, iter_dir):
            local_target_info = ray.get(target_info_ref)
            msim_info = process_ff_sim(params, system_name, system_temp, iter_dir, local_target_info)
            gc.collect()
            return msim_info, system_name, system_temp

    def execute_commands(command_lists, phase_name):
        if serial:
            for cmd_list in command_lists:
                proc = subprocess.Popen(cmd_list)
                proc.wait()
                if proc.returncode != 0:
                    raise RuntimeError(f"{phase_name} failed with error code: {proc.returncode}")
            return

        if use_ray:
            tasks = []
            for cmd_list in command_lists:
                if ray_num_gpus > 0 and "mdrun" in cmd_list:
                    # Thread-MPI GROMACS builds (e.g. the jax-martini-gpu env's
                    # plain `gmx`) refuse to auto-pick a thread-MPI rank count
                    # when GPU offload is combined with an externally-pinned
                    # OpenMP thread count (Ray sets this) -- "-ntmpi" must be
                    # explicit. Real-MPI builds (`gmx_mpi`, launched via
                    # `mpirun -n 1 ...`) reject "-ntmpi" outright, so only add
                    # it for non-gmx_mpi binaries.
                    if not gromacs_path.endswith("gmx_mpi"):
                        cmd_list = cmd_list + ["-ntmpi", "1"]
                    cmd_list = cmd_list + ["-gpu_id", "0"]
                tasks.append(run_subprocess_ray.remote(cmd_list))
            all_ret_info = ray.get(tasks)
            all_rcs = [ret_info[0] for ret_info in all_ret_info]
            all_devices = [ret_info[3] for ret_info in all_ret_info]
            print(f"\nLOOK-HERE: {pprint.pformat(all_devices)}\n")
            for rc in all_rcs:
                if rc != 0:
                    raise RuntimeError(f"{phase_name} failed with error code: {rc}")
            gc.collect()
            return

        procs = [subprocess.Popen(cmd_list) for cmd_list in command_lists]
        for proc in procs:
            proc.wait()
        for proc in procs:
            if proc.returncode != 0:
                raise RuntimeError(f"{phase_name} failed with error code: {proc.returncode}")

    def get_ref_states(params_subset, iter_idx, prev_basedir):
        iter_dir = ref_traj_dir / f"iter{iter_idx}"
        iter_dir.mkdir(parents=False, exist_ok=False)

        params_full = get_full_params(params_subset)
        with open(iter_dir / "iter_params.txt", "a+") as handle:
            handle.write(pprint.pformat(params_full))

        start_sim = time.time()
        all_iter_sim_dirs = []
        for system_name in systems:
            for system_temp in system_temps[system_name]:
                all_iter_sim_dirs.append(
                    setup_ff_sim(params_subset, system_name, system_temp, iter_dir, prev_basedir)
                )

        eq_grompp_cmds = []
        eq_mdrun_cmds = []
        prod_grompp_cmds = []
        prod_mdrun_cmds = []
        for iter_sim_dir in all_iter_sim_dirs:
            eq_grompp_cmds.append(
                shlex.split(
                    f"{gromacs_path} grompp -f {iter_sim_dir / 'eq.mdp'} -c {iter_sim_dir / 'md_input.gro'} -p {iter_sim_dir / 'topol.top'} -n {iter_sim_dir / 'index.ndx'} -o {iter_sim_dir / 'eq.tpr'} -maxwarn 1"
                )
            )
            eq_mdrun_cmds.append(
                shlex.split(f"mpirun -n 1 {gromacs_path} mdrun -v -deffnm {iter_sim_dir / 'eq'}")
            )
            prod_grompp_cmds.append(
                shlex.split(
                    f"{gromacs_path} grompp -f {iter_sim_dir / 'md.mdp'} -c {iter_sim_dir / 'eq.gro'} -p {iter_sim_dir / 'topol.top'} -n {iter_sim_dir / 'index.ndx'} -o {iter_sim_dir / 'md.tpr'} -maxwarn 1"
                )
            )
            prod_mdrun_cmds.append(
                shlex.split(f"mpirun -n 1 {gromacs_path} mdrun -v -deffnm {iter_sim_dir / 'md'}")
            )

        # On NFS filesystems (e.g. /ds/), GROMACS cannot atomically rename
        # <deffnm>.cpt -> <deffnm>_prev.cpt and exits with code 1 even after
        # writing all real output. -cpt -1 (disable checkpointing outright)
        # was tried and rejected: on this GROMACS 2026.0 build it also
        # silently skips the final "Writing final coordinates" step, so
        # <deffnm>.gro is never written and the next grompp has nothing to
        # chain from -- a much worse failure than the NFS warning itself
        # (confirmed by direct A/B mdrun runs, 2026-07-09). So checkpoints
        # stay on, and both mdrun phases tolerate a code-1 exit as long as
        # their real output landed.
        def _mdrun_output_ok(cmd_list, suffix):
            if "-deffnm" not in cmd_list:
                return False
            deffnm = Path(cmd_list[cmd_list.index("-deffnm") + 1])
            out_path = deffnm.parent / (deffnm.name + suffix)
            return out_path.exists() and out_path.stat().st_size > 0

        def _run_mdrun_tolerant(cmd_lists, phase_name, output_suffix):
            try:
                execute_commands(cmd_lists, phase_name)
            except RuntimeError as _err:
                if "failed with error code: 1" not in str(_err):
                    raise
                if not all(_mdrun_output_ok(cmd, output_suffix) for cmd in cmd_lists):
                    raise
                print(
                    f"WARNING: {phase_name} mdrun exited with code 1 but all "
                    f"'{output_suffix}' outputs are non-empty. Likely NFS "
                    "checkpoint-rename failure — continuing."
                )

        execute_commands(eq_grompp_cmds, "Equilibration binary creation")
        _run_mdrun_tolerant(eq_mdrun_cmds, "Equilibration", ".gro")
        execute_commands(prod_grompp_cmds, "Production binary creation")
        _run_mdrun_tolerant(prod_mdrun_cmds, "Production", ".xtc")

        end_sim = time.time()
        with open(iter_dir / "time.txt", "a+") as handle:
            handle.write(f"Simulation: {end_sim - start_sim}\n")

        start_analysis = time.time()
        if use_ray:
            tasks = []
            for system_name in systems:
                for system_temp in system_temps[system_name]:
                    tasks.append(run_processing_ray.remote(params_subset, system_name, system_temp, iter_dir))
            all_ret_info = ray.get(tasks)

            all_msim_info = {}
            for msim_info, system_name, system_temp in all_ret_info:
                all_msim_info.setdefault(system_name, {})[system_temp] = msim_info
        else:
            all_msim_info = {}
            for system_name in systems:
                for system_temp in system_temps[system_name]:
                    msim_info = process_ff_sim(params_subset, system_name, system_temp, iter_dir, target_info)
                    all_msim_info.setdefault(system_name, {})[system_temp] = msim_info

        end_analysis = time.time()
        with open(iter_dir / "time.txt", "a+") as handle:
            handle.write(f"Analysis: {end_analysis - start_analysis}\n")

        return all_msim_info, iter_dir, {
            "simulation_seconds": end_sim - start_sim,
            "reference_processing_seconds": end_analysis - start_analysis,
        }

    def loss_fn(params_subset, all_msim_info):
        params_full = get_full_params(params_subset)
        group_scale_vector = jnp.asarray(
            [params_full["group_scales"][group_name] for group_name in GROUP_ORDER],
            dtype=jnp.float64,
        )

        n_effs = {system_name: {} for system_name in systems}
        curr_ap_values = {system_name: {} for system_name in systems}
        curr_descriptor_values = {system_name: {} for system_name in systems}
        curr_morphology_values = {system_name: {} for system_name in systems}
        curr_final_sasas = {system_name: {} for system_name in systems}
        curr_losses = {system_name: {} for system_name in systems}

        ap_loss_sum = 0.0
        descriptor_loss_sum = 0.0
        morphology_loss_sum = 0.0
        for system_name in systems:
            for system_temp in system_temps[system_name]:
                msim_info = all_msim_info[system_name][system_temp]
                beta = 1.0 / get_kt(system_temp)

                calc_selected_energies = jnp.dot(msim_info["base_group_energies"], group_scale_vector)
                calc_energies = calc_selected_energies + msim_info["ref_energy_corrections"]

                diffs = calc_energies - msim_info["ref_energies"]
                stable_diffs = diffs - jnp.min(diffs)
                boltzmann = jnp.exp(-beta * stable_diffs)
                weights = self_assembly.normalize_weights(boltzmann)
                n_eff = self_assembly.effective_sample_size(weights)
                n_effs[system_name][system_temp] = n_eff

                ap_target_info = msim_info["target_info"]["AP"]
                tail_start = self_assembly.tail_window_start(
                    msim_info["sasa_values"].shape[0],
                    ap_target_info["tail_fraction"],
                    ap_target_info["min_tail_frames"],
                )
                tail_weights = self_assembly.normalize_weights(weights[tail_start:])
                final_sasa = self_assembly.reweighted_tail_mean_sasa(
                    msim_info["sasa_values"][tail_start:], tail_weights
                )
                ap_value = self_assembly.aggregation_propensity(msim_info["sasa_values"][0], final_sasa)
                curr_ap_values[system_name][system_temp] = ap_value
                curr_final_sasas[system_name][system_temp] = final_sasa

                lower = ap_target_info["lower"]
                upper = ap_target_info["upper"]
                target = ap_target_info["target"]
                if ap_value < lower:
                    ap_pct_dev = percent_deviation(ap_value, lower)
                elif ap_value > upper:
                    ap_pct_dev = percent_deviation(ap_value, upper)
                else:
                    ap_pct_dev = jnp.asarray(0.0, dtype=jnp.float64)

                # Guardrail weight (plan SS1/SS3/SS4): AP no longer splits the loss
                # budget equally with the other targets -- it carries its own
                # (small) explicit weight and must never lead the optimization.
                swarmcg_ap_loss = (
                    args["swarmcg_w1"]
                    + jnp.max(jnp.array([0.0, ap_pct_dev - args["swarmcg_eps"]]))
                ) ** 2
                ap_loss_sum += ap_target_info["weight"] * swarmcg_ap_loss

                descriptor_values = {}
                descriptor_loss_components = {}
                descriptor_target_info = msim_info["target_info"]["Descriptors"]
                for descriptor_name, descriptor_block in descriptor_target_info.items():
                    descriptor_tail_start = self_assembly.tail_window_start(
                        msim_info["descriptor_series"][descriptor_name].shape[0],
                        descriptor_block["tail_fraction"],
                        descriptor_block["min_tail_frames"],
                    )
                    descriptor_tail_weights = self_assembly.normalize_weights(weights[descriptor_tail_start:])
                    descriptor_value = reweighted_tail_mean(
                        msim_info["descriptor_series"][descriptor_name][descriptor_tail_start:],
                        descriptor_tail_weights,
                    )
                    descriptor_values[descriptor_name] = descriptor_value
                    if descriptor_block["target"] is None:
                        descriptor_loss_components[descriptor_name] = {
                            "value": descriptor_value,
                            "pct_dev": None,
                            "loss": None,
                            "target": None,
                            "raw_value": msim_info["raw_descriptors"][descriptor_name],
                            "enabled_for_loss": False,
                        }
                        continue
                    descriptor_pct_dev = safe_percent_deviation(
                        descriptor_value,
                        descriptor_block["target"],
                        min_scale=1.0,
                    )
                    descriptor_loss = (
                        args["swarmcg_w1"]
                        + jnp.max(jnp.array([0.0, descriptor_pct_dev - args["swarmcg_eps"]]))
                    ) ** 2 * descriptor_block["weight"]
                    descriptor_loss_sum += descriptor_loss
                    descriptor_loss_components[descriptor_name] = {
                        "value": descriptor_value,
                        "pct_dev": descriptor_pct_dev,
                        "loss": descriptor_loss,
                        "target": descriptor_block["target"],
                        "raw_value": msim_info["raw_descriptors"][descriptor_name],
                        "enabled_for_loss": True,
                    }

                curr_descriptor_values[system_name][system_temp] = descriptor_values

                # --- Morphology contrast loss (plan SS2/SS4/SS5) -----------------
                # Pass 1: reweight every axis's raw scalar. This must happen BEFORE
                # gating because the curriculum gate g_k(theta) is itself a function
                # of the reweighted ADI_extent axis (f_ADI(theta)), not a per-axis
                # quantity.
                morphology_target_info = msim_info["target_info"]["Morphology"]
                morphology_gate_info = msim_info["target_info"]["MorphologyGate"]
                morphology_axis_values = {}
                for axis_name, axis_block in morphology_target_info.items():
                    axis_series = msim_info["shape_series"][axis_block["series_field"]]
                    axis_tail_start = self_assembly.tail_window_start(
                        axis_series.shape[0], axis_block["tail_fraction"], axis_block["min_tail_frames"]
                    )
                    axis_tail_weights = self_assembly.normalize_weights(weights[axis_tail_start:])
                    morphology_axis_values[axis_name] = reweighted_tail_mean(
                        axis_series[axis_tail_start:], axis_tail_weights
                    )

                # Trust-gauge diagnostic (report SS7): not a loss axis, but logged
                # so an operator can see how much the swm reductions above are
                # dominated by a single aggregate (dominant_fraction -> 1) versus
                # blended across several comparably-sized ones. Reuses ADI_extent's
                # tail window since both describe the same "extent" family.
                extent_block = morphology_target_info["ADI_extent"]
                dominant_tail_start = self_assembly.tail_window_start(
                    msim_info["shape_series"]["dominant_fraction"].shape[0],
                    extent_block["tail_fraction"],
                    extent_block["min_tail_frames"],
                )
                dominant_tail_weights = self_assembly.normalize_weights(weights[dominant_tail_start:])
                morphology_axis_values["dominant_fraction"] = reweighted_tail_mean(
                    msim_info["shape_series"]["dominant_fraction"][dominant_tail_start:], dominant_tail_weights
                )

                f_adi_value = morphology_axis_values["ADI_extent"]
                extent_gate_value = morphology_metrics.curriculum_gate(
                    f_adi_value, morphology_gate_info["f0"], morphology_gate_info["a"]
                )

                # Pass 2: residual -> gated, weighted, normalized-squared term.
                morphology_loss_components = {}
                for axis_name, axis_block in morphology_target_info.items():
                    axis_value = morphology_axis_values[axis_name]
                    axis_residual = morphology_metrics.residual(axis_value, axis_block)
                    axis_gate = extent_gate_value if axis_block["extent_gated"] else jnp.asarray(1.0, dtype=jnp.float64)
                    axis_term = axis_block["weight"] * axis_gate * (axis_residual / axis_block["scale"]) ** 2
                    morphology_loss_sum += axis_term
                    morphology_loss_components[axis_name] = {
                        "value": axis_value,
                        "residual": axis_residual,
                        "gate": axis_gate,
                        "weight": axis_block["weight"],
                        "extent_gated": axis_block["extent_gated"],
                        "term": axis_term,
                        "raw_value": msim_info["raw_shape_values"][axis_name],
                    }

                curr_morphology_values[system_name][system_temp] = morphology_axis_values

                curr_losses[system_name][system_temp] = {
                    "ap_loss": swarmcg_ap_loss,
                    "ap_value": ap_value,
                    "ap_pct_dev": ap_pct_dev,
                    "target_ap": target,
                    "target_ap_lower": lower,
                    "target_ap_upper": upper,
                    "raw_ap": msim_info["raw_ap"],
                    "descriptor_losses": descriptor_loss_components,
                    "morphology_losses": morphology_loss_components,
                    "morphology_extent_gate": extent_gate_value,
                }

        ap_loss = jnp.sqrt(ap_loss_sum)
        descriptor_loss = jnp.sqrt(descriptor_loss_sum)
        morphology_loss = jnp.sqrt(morphology_loss_sum)
        total_loss = jnp.sqrt(ap_loss_sum + descriptor_loss_sum + morphology_loss_sum)
        return total_loss, (
            n_effs,
            curr_ap_values,
            curr_descriptor_values,
            curr_morphology_values,
            curr_final_sasas,
            curr_losses,
            ap_loss,
            descriptor_loss,
            morphology_loss,
            total_loss,
            {group_name: params_full["group_scales"][group_name] for group_name in GROUP_ORDER},
        )

    grad_fn = value_and_grad(loss_fn, has_aux=True)

    if continue_opt:
        with open(loss_path, "r") as handle:
            last_iter_completed = len(handle.readlines()) - 1
        iter_range = range(last_iter_completed + 1, last_iter_completed + 1 + n_iters)
        first_iter_i = last_iter_completed + 1

        for rt_dir in ref_traj_dir.glob("iter*"):
            rt_iter = int(rt_dir.stem.split("iter")[1])
            if rt_iter > last_iter_completed:
                shutil.rmtree(rt_dir)
        for analysis_iter_dir in analysis_dir.glob("iter*"):
            if not analysis_iter_dir.is_dir():
                continue
            iter_suffix = analysis_iter_dir.stem.replace("iter", "", 1)
            if not iter_suffix.isdigit():
                continue
            analysis_iter = int(iter_suffix)
            if analysis_iter > last_iter_completed:
                shutil.rmtree(analysis_iter_dir)
        trim_iteration_csv(optimizer_iteration_timing_path, timing_fieldnames, last_iter_completed)
    else:
        iter_range = range(n_iters)
        first_iter_i = 0

    params = deepcopy(init_params)
    optimizer = choose_optimizer(optimizer_type, learning_rate)
    if continue_opt:
        with open(last_dir / "opt_state.pkl", "rb") as handle:
            opt_state = pickle.load(handle)
    else:
        opt_state = optimizer.init(params)

    ensure_csv_header(optimizer_iteration_timing_path, timing_fieldnames)
    analyzed_reference_iters = discover_analyzed_reference_iters()
    iteration_timing_rows = []
    invocation_start_time = time.time()

    prev_basedir = None
    initial_iter_idx = last_iter_completed + 1 if continue_opt else 0
    start = time.time()
    all_msim_info, prev_basedir, initial_reference_timing = get_ref_states(params, initial_iter_idx, prev_basedir)
    end = time.time()
    initial_reference_timing["wall_seconds"] = end - start
    with open(resample_times_path, "a") as handle:
        handle.write(f"{end - start}\n")
    with open(global_time_path, "a") as handle:
        handle.write(f"Resample: {end - start}\n")

    current_reference_iter_idx = initial_iter_idx

    all_num_resample_iters = {
        system_name: {system_temp: 0 for system_temp in system_temps[system_name]}
        for system_name in systems
    }

    for iter_idx in tqdm(iter_range):
        iteration_start = time.time()
        timing_record = {
            "iteration_index": iter_idx,
            "reference_iter_label": f"iter{current_reference_iter_idx}",
            "had_resample": "no",
            "resample_reason_codes": "",
            "pre_gradient_seconds": 0.0,
            "resample_wall_seconds": 0.0,
            "reference_simulation_seconds": 0.0,
            "reference_processing_seconds": 0.0,
            "post_resample_gradient_seconds": 0.0,
            "parameter_update_and_save_seconds": 0.0,
            "auto_iteration_analysis_seconds": 0.0,
            "iteration_total_seconds": 0.0,
            "analysis_status": "not_requested",
        }
        analysis_result = {
            "success": True,
            "status": "skipped_already_analyzed",
            "elapsed_seconds": 0.0,
            "message": "No new trajectory analysis was needed for this optimizer iteration.",
            "log_path": "",
        }
        low_neff_triggers = []
        max_approx_triggers = []

        jax.clear_caches()

        start = time.time()
        (loss, aux), grads = grad_fn(params, all_msim_info)
        end = time.time()
        timing_record["pre_gradient_seconds"] = end - start

        jax.clear_caches()

        with open(global_time_path, "a") as handle:
            handle.write(f"Gradient: {end - start}\n")

        n_effs = aux[0]
        for system_name in systems:
            for system_temp in system_temps[system_name]:
                all_num_resample_iters[system_name][system_temp] += 1

        should_rerun_any = False
        for system_name in systems:
            for system_temp in system_temps[system_name]:
                should_rerun_sim = n_effs[system_name][system_temp] < min_n_eff
                should_rerun_sim = should_rerun_sim and (iter_idx != first_iter_i)
                if should_rerun_sim:
                    should_rerun_any = True
                    low_neff_triggers.append(
                        f"{system_name} at {system_temp}K had Neff={float(n_effs[system_name][system_temp]):.6f}, below the threshold {min_n_eff}."
                    )
                if all_num_resample_iters[system_name][system_temp] >= max_approx_iters:
                    should_rerun_any = True
                    max_approx_triggers.append(
                        f"{system_name} at {system_temp}K reached {all_num_resample_iters[system_name][system_temp]} reuse iterations (limit {max_approx_iters})."
                    )

        resample_reason_codes = []
        if low_neff_triggers:
            resample_reason_codes.append("low_n_eff")
        if max_approx_triggers:
            resample_reason_codes.append("max_approx_iters")
        timing_record["resample_reason_codes"] = ",".join(resample_reason_codes)

        if should_rerun_any:
            timing_record["had_resample"] = "yes"
            start = time.time()
            resampled_all_msim_info, prev_basedir, resample_timing = get_ref_states(params, iter_idx, prev_basedir)
            end = time.time()
            current_reference_iter_idx = iter_idx
            timing_record["reference_iter_label"] = f"iter{current_reference_iter_idx}"
            timing_record["resample_wall_seconds"] = end - start
            timing_record["reference_simulation_seconds"] = resample_timing["simulation_seconds"]
            timing_record["reference_processing_seconds"] = resample_timing["reference_processing_seconds"]
            with open(resample_times_path, "a") as handle:
                handle.write(f"{end - start}\n")
            with open(global_time_path, "a") as handle:
                handle.write(f"Resample: {end - start}\n")

            for system_name in systems:
                for system_temp in system_temps[system_name]:
                    all_num_resample_iters[system_name][system_temp] = 0
                    all_msim_info[system_name][system_temp] = deepcopy(
                        resampled_all_msim_info[system_name][system_temp]
                    )

            start = time.time()
            (loss, aux), grads = grad_fn(params, all_msim_info)
            end = time.time()
            timing_record["post_resample_gradient_seconds"] = end - start
            with open(global_time_path, "a") as handle:
                handle.write(f"Gradient: {end - start}\n")

        (
            n_effs,
            curr_ap_values,
            curr_descriptor_values,
            curr_morphology_values,
            curr_final_sasas,
            curr_losses,
            curr_ap_loss,
            curr_descriptor_loss,
            curr_morphology_loss,
            curr_total_loss,
            curr_group_scales,
        ) = aux

        with open(n_effs_path, "a") as handle:
            handle.write(f"{pprint.pformat(n_effs)}\n")
        with open(ap_loss_path, "a") as handle:
            handle.write(f"{curr_ap_loss}\n")
        with open(descriptor_loss_path, "a") as handle:
            handle.write(f"{curr_descriptor_loss}\n")
        with open(morphology_loss_path, "a") as handle:
            handle.write(f"{curr_morphology_loss}\n")
        with open(loss_path, "a") as handle:
            handle.write(f"{curr_total_loss}\n")
        with open(all_losses_path, "a") as handle:
            handle.write(f"{pprint.pformat(curr_losses)}\n")
        with open(iter_params_path, "a") as handle:
            handle.write(f"{pprint.pformat(params)}\n")
        with open(grads_path, "a") as handle:
            handle.write(f"{pprint.pformat(grads)}\n")
        with open(aps_path, "a") as handle:
            handle.write(f"\nIteration {iter_idx}:\n")
            for system_name, system_ap_values in curr_ap_values.items():
                for system_temp, ap_value in system_ap_values.items():
                    handle.write(f"- {system_name}, {system_temp}K: {float(ap_value)}\n")
        with open(descriptor_scores_path, "a") as handle:
            handle.write(f"\nIteration {iter_idx}:\n")
            for system_name, system_descriptor_values in curr_descriptor_values.items():
                for system_temp, descriptor_values in system_descriptor_values.items():
                    handle.write(
                        f"- {system_name}, {system_temp}K: {pprint.pformat({name: float(value) for name, value in descriptor_values.items()})}\n"
                    )
        with open(final_sasa_path, "a") as handle:
            handle.write(f"\nIteration {iter_idx}:\n")
            for system_name, system_final_sasas in curr_final_sasas.items():
                for system_temp, final_sasa in system_final_sasas.items():
                    handle.write(f"- {system_name}, {system_temp}K: {float(final_sasa)}\n")
        with open(group_scales_path, "a") as handle:
            handle.write(f"\nIteration {iter_idx}:\n")
            handle.write(
                f"{pprint.pformat({group_name: float(scale) for group_name, scale in curr_group_scales.items()})}\n"
            )
        with open(lockstep_divergence_path, "a") as handle:
            # Lockstep-divergence headline (plan SS4/report SS14): under the AP
            # objective, aromatic_water and backbone_water moved in lockstep
            # (identifiability failure). The morphology contrast is designed to
            # break that lockstep -- this is the before/after evidence.
            lockstep_divergence = float(curr_group_scales["aromatic_water"]) - float(curr_group_scales["backbone_water"])
            handle.write(f"{lockstep_divergence}\n")

        # Per-axis morphology logs (plan Phase 6): reweighted values per iteration,
        # one block per iteration mirroring aps_path/descriptor_scores_path so
        # multi-system target sets stay readable.
        morphology_axis_to_log_path = {
            "TFI_asphericity": asphericity_path,
            "VFI_sphericity": sphericity_path,
            "TFI_radial_std": radial_std_path,
            "ADI_extent": extent_fraction_path,
            "TFI_hollow": hollow_soft_path,
            "dominant_fraction": dominant_fraction_path,
        }
        for axis_name, axis_log_path in morphology_axis_to_log_path.items():
            with open(axis_log_path, "a") as handle:
                handle.write(f"\nIteration {iter_idx}:\n")
                for system_name, system_morphology_values in curr_morphology_values.items():
                    for system_temp, morphology_values in system_morphology_values.items():
                        handle.write(
                            f"- {system_name}, {system_temp}K: {float(morphology_values[axis_name])}\n"
                        )
        with open(morphology_scores_path, "a") as handle:
            handle.write(f"\nIteration {iter_idx}:\n")
            for system_name, system_losses in curr_losses.items():
                for system_temp, loss_components in system_losses.items():
                    morphology_summary = {
                        axis_name: {
                            "value": float(axis_result["value"]),
                            "residual": float(axis_result["residual"]),
                            "gate": float(axis_result["gate"]),
                            "weight": axis_result["weight"],
                            "term": float(axis_result["term"]),
                        }
                        for axis_name, axis_result in loss_components["morphology_losses"].items()
                    }
                    handle.write(f"- {system_name}, {system_temp}K: {pprint.pformat(morphology_summary)}\n")

        update_start = time.time()
        updates, opt_state = optimizer.update(grads, opt_state, params)
        params = optax.apply_updates(params, updates)

        jnp.save(last_dir / "params_subset.npy", params)
        with open(last_dir / "opt_state.pkl", "wb") as handle:
            pickle.dump(opt_state, handle)

        if iter_idx and iter_idx % save_every == 0:
            jnp.save(obj_dir / f"params_subset_iter{iter_idx}.npy", params)
            with open(obj_dir / f"opt_state_iter{iter_idx}.pkl", "wb") as handle:
                pickle.dump(opt_state, handle)
        update_end = time.time()
        timing_record["parameter_update_and_save_seconds"] = update_end - update_start

        if current_reference_iter_idx not in analyzed_reference_iters:
            analysis_result = run_incremental_iteration_analysis(current_reference_iter_idx)
            timing_record["auto_iteration_analysis_seconds"] = analysis_result["elapsed_seconds"]
            timing_record["analysis_status"] = analysis_result["status"]
            if analysis_result["success"]:
                analyzed_reference_iters.add(current_reference_iter_idx)
                plot_result = run_iteration_plotting(current_reference_iter_idx)
                timing_record["auto_iteration_analysis_seconds"] += plot_result["elapsed_seconds"]
        else:
            timing_record["analysis_status"] = analysis_result["status"]

        timing_record["iteration_total_seconds"] = time.time() - iteration_start
        append_csv_row(
            optimizer_iteration_timing_path,
            timing_fieldnames,
            {
                "iteration_index": iter_idx,
                "reference_iter_label": timing_record["reference_iter_label"],
                "had_resample": timing_record["had_resample"],
                "resample_reason_codes": timing_record["resample_reason_codes"],
                "pre_gradient_seconds": f"{timing_record['pre_gradient_seconds']:.12f}",
                "resample_wall_seconds": f"{timing_record['resample_wall_seconds']:.12f}",
                "reference_simulation_seconds": f"{timing_record['reference_simulation_seconds']:.12f}",
                "reference_processing_seconds": f"{timing_record['reference_processing_seconds']:.12f}",
                "post_resample_gradient_seconds": f"{timing_record['post_resample_gradient_seconds']:.12f}",
                "parameter_update_and_save_seconds": f"{timing_record['parameter_update_and_save_seconds']:.12f}",
                "auto_iteration_analysis_seconds": f"{timing_record['auto_iteration_analysis_seconds']:.12f}",
                "iteration_total_seconds": f"{timing_record['iteration_total_seconds']:.12f}",
                "analysis_status": timing_record["analysis_status"],
            },
        )
        iteration_timing_rows.append(dict(timing_record))
        write_iteration_workflow_summary(
            iter_idx,
            current_reference_iter_idx,
            loss,
            n_effs,
            curr_ap_values,
            curr_descriptor_values,
            curr_morphology_values,
            curr_group_scales,
            timing_record,
            low_neff_triggers,
            max_approx_triggers,
            analysis_result,
        )

    overview_result = run_overview_analysis()
    invocation_seconds = time.time() - invocation_start_time
    write_total_timing_summary(initial_reference_timing, iteration_timing_rows, overview_result, invocation_seconds)


def get_parser():
    parser = argparse.ArgumentParser(
        description="Optimize MARTINI-3 FF self-assembly parameters with the original wet-driver outer loop."
    )

    parser.add_argument("--run-name", type=str, help="Run name", required=True)
    parser.add_argument("--seed", type=int, default=0, help="Random seed")
    parser.add_argument("--checkpoint-every", type=int, default=25, help="Checkpoint frequency")

    parser.add_argument("--serial", action="store_true")
    parser.add_argument("--use-ray", action="store_true")

    parser.add_argument(
        "--gromacs-path", type=str, required=True, help="GROMACS executable prefix, e.g. gmx or gmx_mpi"
    )

    parser.add_argument(
        "--n-eq-steps-per-sim",
        type=int,
        default=1000,
        help="# of equilibration steps per production simulation",
    )
    parser.add_argument(
        "--n-steps-per-sim",
        type=int,
        default=1000,
        help="# of steps per production simulation",
    )
    parser.add_argument(
        "--sample-every",
        type=int,
        default=100,
        help="Frequency of sampling conformations",
    )

    parser.add_argument(
        "--optimizer-type",
        type=str,
        default="adagrad",
        choices=["adam", "rmsprop", "lamb", "adagrad", "lbfgs", "lars", "fromage", "yogi", "sgd"],
        help="Type of optimizer",
    )
    parser.add_argument(
        "--min-neff-factor",
        type=float,
        default=0.95,
        help="Factor for determining min Neff",
    )
    parser.add_argument(
        "--max-approx-iters",
        type=int,
        default=5,
        help="Maximum number of iterations before resampling",
    )
    parser.add_argument(
        "--n-iters",
        type=int,
        default=100,
        help="Number of iterations of gradient descent",
    )
    parser.add_argument("--lr", type=float, default=0.01, help="Learning rate")
    parser.add_argument(
        "--targets-dir",
        type=str,
        required=True,
        help="Directory specifying JSON-formatted .yaml files for FF self-assembly targets",
    )
    parser.add_argument("--save-every", type=int, default=5, help="Frequency of saving parameters")
    parser.add_argument("--continue-opt", action="store_true")
    parser.add_argument(
        "--ray-num-cpus",
        type=int,
        default=1,
        help="Optional number of CPUs per ray worker",
    )
    parser.add_argument(
        "--ray-num-gpus",
        type=int,
        default=0,
        help="Optional number of GPUs per ray worker",
    )
    parser.add_argument("--output-dir", type=str, default="output/", help="Directory for output")

    parser.add_argument(
        "--swarmcg-w1",
        type=float,
        default=10.0,
        help="W1 parameter for scaling top-down AP loss",
    )
    parser.add_argument(
        "--swarmcg-eps",
        type=float,
        default=1.5,
        help="Experimental tolerance for AP swarmcg loss, in percent deviation units",
    )

    parser.add_argument(
        "--peptide-selection",
        default="name BB or name SC1 or name SC2 or name SC3",
        help="MDAnalysis selection that isolates peptide beads for the AP workflow",
    )
    parser.add_argument(
        "--descriptors-root",
        type=str,
        default=str(Path(__file__).resolve().parent / "descriptors_vendor"),
        help="Root directory of the external descriptor workflow used to compute ADI/SFI/VFI/TFI/FFI frame series",
    )
    parser.add_argument(
        "--descriptor-conda-env",
        type=str,
        default="descriptors",
        help="Conda environment used to run the descriptor workflow",
    )
    parser.add_argument(
        "--descriptor-python-path",
        type=str,
        default=None,
        help=(
            "Full path to the Python interpreter in the descriptors conda env "
            "(e.g. /home/.../envs/descriptors/bin/python). When given, the "
            "interpreter is invoked directly instead of via 'conda run', which "
            "is required when conda is not on PATH inside Ray workers."
        ),
    )
    parser.add_argument(
        "--descriptor-selection",
        type=str,
        default="protein",
        help="Selection string passed to the descriptor workflow",
    )
    parser.add_argument(
        "--descriptor-first-frame",
        type=int,
        default=0,
        help="First frame index passed to the descriptor workflow",
    )
    parser.add_argument(
        "--descriptor-last-frame",
        type=int,
        default=None,
        help="Last frame index passed to the descriptor workflow; defaults to the full trajectory",
    )
    parser.add_argument(
        "--descriptor-skip-frame",
        type=int,
        default=1,
        help="Stride passed to the descriptor workflow",
    )
    parser.add_argument(
        "--aromatic-selection",
        default="name SC1 or name SC2 or name SC3",
        help="MDAnalysis selection used to identify aromatic FF side-chain beads",
    )
    parser.add_argument(
        "--backbone-selection",
        default="name BB",
        help="MDAnalysis selection used to identify FF backbone beads",
    )
    parser.add_argument(
        "--water-selection",
        default="name W or name SW or name TW or type W or type SW or type TW",
        help="MDAnalysis selection used to identify Martini water beads",
    )
    parser.add_argument(
        "--ap-ndx-command",
        default="a BB SC1 SC2 SC3",
        help="GROMACS make_ndx command used to build the SASA/AP selection",
    )
    parser.add_argument(
        "--tail-fraction",
        type=float,
        default=0.1,
        help="Default fraction of the trajectory tail used in the reweighted AP estimate",
    )
    parser.add_argument(
        "--min-tail-frames",
        type=int,
        default=5,
        help="Default minimum number of tail frames kept in the reweighted AP estimate",
    )
    parser.add_argument(
        "--pair-scope",
        choices=["intermolecular", "all_selected"],
        default="intermolecular",
        help="Which FF-FF contacts are included in the aromatic FF-FF reweighting group",
    )
    parser.add_argument(
        "--aromatic-atom-names",
        type=str,
        default="SC1,SC2,SC3",
        help="Comma-separated peptide atom names that define aromatic side-chain beads in the peptide itp",
    )
    parser.add_argument(
        "--backbone-atom-names",
        type=str,
        default="BB",
        help="Comma-separated peptide atom names that define backbone beads in the peptide itp",
    )
    parser.add_argument(
        "--water-bead-types",
        type=str,
        default="W,SW,TW",
        help="Comma-separated Martini water bead types used when building conservative FF-water masks",
    )
    parser.add_argument(
        "--initial-aromatic-ff-scale",
        type=float,
        default=1.0,
        help="Initial scale for the aromatic FF-FF LJ epsilon group",
    )
    parser.add_argument(
        "--initial-aromatic-water-scale",
        type=float,
        default=1.0,
        help="Initial scale for the aromatic FF-water LJ epsilon group",
    )
    parser.add_argument(
        "--initial-backbone-water-scale",
        type=float,
        default=1.0,
        help="Initial scale for the backbone-water LJ epsilon group",
    )
    parser.add_argument(
        "--lj-cutoff-nm",
        type=float,
        default=1.1,
        help="LJ cutoff in nm used when precomputing the FF-related base energies",
    )

    return parser


if __name__ == "__main__":
    parser = get_parser()
    run(vars(parser.parse_args()))
