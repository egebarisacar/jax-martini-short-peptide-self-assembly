from __future__ import annotations

import csv
import subprocess
from copy import deepcopy
from pathlib import Path

import jax.numpy as jnp
import numpy as onp


DESCRIPTOR_SPECS = {
    "ADI": {
        "folder": "adi_results",
        "csv_glob": "adi_frame_results_*.csv",
        "field": "total_peptides_in_aggregate",
    },
    "SFI": {
        "folder": "sfi_results",
        "csv_glob": "sfi_frame_results_*.csv",
        "field": "total_peptides_in_sheets",
    },
    "VFI": {
        "folder": "vfi_results",
        "csv_glob": "vfi_frame_results_*.csv",
        "field": "total_peptides_in_vesicles",
    },
    "TFI": {
        "folder": "tfi_results",
        "csv_glob": "tfi_frame_results_*.csv",
        "field": "total_peptides_in_tubes",
    },
    "FFI": {
        "folder": "ffi_results",
        "csv_glob": "ffi_frame_results_*.csv",
        "field": "total_peptides_in_fibers",
    },
}


def safe_percent_deviation(measured_value, reference_value, min_scale=1.0):
    measured_value = jnp.asarray(measured_value, dtype=jnp.float64)
    reference_value = jnp.asarray(reference_value, dtype=jnp.float64)
    scale = jnp.maximum(jnp.abs(reference_value), jnp.asarray(min_scale, dtype=jnp.float64))
    return jnp.abs(measured_value - reference_value) / scale * 100.0


def reweighted_tail_mean(values, tail_weights):
    values = jnp.asarray(values, dtype=jnp.float64)
    tail_weights = jnp.asarray(tail_weights, dtype=jnp.float64)
    return jnp.dot(tail_weights, values)


def optional_float(value):
    if value in {None, ""}:
        return None
    return float(value)


def build_descriptor_target_block(raw_target_block, default_tail_fraction, default_min_tail_frames):
    descriptor_target_info = {}
    for descriptor_name, spec in DESCRIPTOR_SPECS.items():
        descriptor_block = dict(raw_target_block.get(descriptor_name, {}))
        descriptor_target_info[descriptor_name] = {
            "field": descriptor_block.get("field", spec["field"]),
            "target": optional_float(descriptor_block.get("target")),
            "tail_fraction": float(descriptor_block.get("tail_fraction", default_tail_fraction)),
            "min_tail_frames": int(descriptor_block.get("min_tail_frames", default_min_tail_frames)),
        }
    return descriptor_target_info


def count_descriptor_targets(target_info):
    return sum(
        sum(
            1
            for descriptor_block in temp_info.get("Descriptors", {}).values()
            if descriptor_block.get("target") is not None
        )
        for system_info in target_info.values()
        for temp_info in system_info.values()
    )


def run_descriptor_suite(
    descriptors_root,
    output_dir,
    topology_path,
    trajectory_path,
    selection,
    conda_env,
    first=0,
    last=None,
    skip=1,
):
    descriptors_root = Path(descriptors_root).resolve()
    output_dir = Path(output_dir).resolve()
    shape_tracker_path = descriptors_root / "shape_tracker.py"
    if not shape_tracker_path.exists():
        raise ValueError(f"Descriptor workflow entrypoint not found: {shape_tracker_path}")

    output_dir.mkdir(parents=True, exist_ok=True)

    cmd = [
        "conda",
        "run",
        "--no-capture-output",
        "-n",
        conda_env,
        "python",
        str(shape_tracker_path),
        "-t",
        str(Path(topology_path).resolve()),
        "-x",
        str(Path(trajectory_path).resolve()),
        "-s",
        selection,
        "-o",
        str(output_dir),
        "--first",
        str(first),
        "--skip",
        str(skip),
    ]
    if last is not None:
        cmd.extend(["--last", str(last)])

    result = subprocess.run(cmd, cwd=str(descriptors_root), check=False)
    if result.returncode != 0:
        raise RuntimeError(
            f"Descriptor suite failed with return code {result.returncode}: {' '.join(cmd)}"
        )


def _latest_frame_results_csv(output_dir, descriptor_name):
    descriptor_spec = DESCRIPTOR_SPECS[descriptor_name]
    descriptor_dir = Path(output_dir) / descriptor_spec["folder"]
    csv_paths = sorted(descriptor_dir.glob(descriptor_spec["csv_glob"]))
    if not csv_paths:
        raise ValueError(f"No descriptor frame-results CSV found for {descriptor_name} in {descriptor_dir}")
    return csv_paths[-1]


def load_descriptor_series(output_dir):
    descriptor_series = {}
    source_paths = {}
    for descriptor_name, descriptor_spec in DESCRIPTOR_SPECS.items():
        csv_path = _latest_frame_results_csv(output_dir, descriptor_name)
        with open(csv_path, "r", newline="") as handle:
            rows = list(csv.DictReader(handle))
        if not rows:
            raise ValueError(f"Descriptor CSV is empty for {descriptor_name}: {csv_path}")
        field_name = descriptor_spec["field"]
        descriptor_series[descriptor_name] = onp.asarray(
            [float(row[field_name]) for row in rows], dtype=onp.float64
        )
        source_paths[descriptor_name] = str(csv_path)
    return descriptor_series, source_paths


def summarize_raw_descriptor_targets(descriptor_target_info):
    return {
        descriptor_name: {
            "field": descriptor_block["field"],
            "target": (
                None if descriptor_block["target"] is None else float(descriptor_block["target"])
            ),
            "tail_fraction": float(descriptor_block["tail_fraction"]),
            "min_tail_frames": int(descriptor_block["min_tail_frames"]),
            "enabled_for_loss": descriptor_block["target"] is not None,
        }
        for descriptor_name, descriptor_block in deepcopy(descriptor_target_info).items()
    }