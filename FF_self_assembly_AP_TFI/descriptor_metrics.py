from __future__ import annotations

import csv
import subprocess
from copy import deepcopy
from pathlib import Path

import jax.numpy as jnp
import numpy as onp


DESCRIPTOR_SPECS = {
    # unit: what the CSV field actually counts.
    # "bead"    → divide by n_peptides * n_beads_per_peptide to get a [0,1] fraction
    # "peptide" → divide by n_peptides to get a [0,1] fraction
    # Despite field names containing "peptides", only SFI uses COM-based clustering and
    # truly counts peptides; all others count individual CG beads.
    "ADI": {
        "folder": "adi_results",
        "csv_glob": "adi_frame_results_*.csv",
        "field": "total_peptides_in_aggregate",
        "unit": "bead",
    },
    "SFI": {
        "folder": "sfi_results",
        "csv_glob": "sfi_frame_results_*.csv",
        "field": "total_peptides_in_sheets",
        "unit": "peptide",
    },
    "VFI": {
        "folder": "vfi_results",
        "csv_glob": "vfi_frame_results_*.csv",
        "field": "total_peptides_in_vesicles",
        "unit": "bead",
    },
    "TFI": {
        "folder": "tfi_results",
        "csv_glob": "tfi_frame_results_*.csv",
        "field": "total_peptides_in_tubes",
        "unit": "bead",
    },
    "FFI": {
        "folder": "ffi_results",
        "csv_glob": "ffi_frame_results_*.csv",
        "field": "total_peptides_in_fibers",
        "unit": "bead",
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
            # Explicit weight (plan_FF_self_assembly_AP_TFI.md SS4 item 3), replacing
            # the old equal-split "/ n_topdown_targets" scheme. Defaults to 1.0.
            "weight": float(descriptor_block.get("weight", 1.0)),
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
    descriptor_python_path=None,
):
    """Run the external descriptor shape_tracker pipeline.

    descriptor_python_path: full path to the Python executable in the descriptors
    conda env (e.g. /home/.../envs/descriptors/bin/python).  When supplied the
    interpreter is called directly, avoiding the need for ``conda`` on PATH inside
    Ray workers.  Falls back to ``conda run -n <conda_env>`` when None.
    """
    descriptors_root = Path(descriptors_root).resolve()
    output_dir = Path(output_dir).resolve()
    shape_tracker_path = descriptors_root / "shape_tracker.py"
    if not shape_tracker_path.exists():
        raise ValueError(f"Descriptor workflow entrypoint not found: {shape_tracker_path}")

    output_dir.mkdir(parents=True, exist_ok=True)

    if descriptor_python_path is not None:
        cmd = [
            str(descriptor_python_path),
            str(shape_tracker_path),
        ]
    else:
        cmd = [
            "conda",
            "run",
            "--no-capture-output",
            "-n",
            conda_env,
            "python",
            str(shape_tracker_path),
        ]

    cmd += [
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


def load_descriptor_series(output_dir, n_peptides=None, n_beads_per_peptide=None):
    """Load per-frame descriptor CSVs and return normalised series in [0, 1].

    When n_peptides and n_beads_per_peptide are supplied each raw count is
    converted to an occupancy fraction using the per-descriptor unit flag:
      * unit="bead"    → raw / (n_peptides * n_beads_per_peptide)
      * unit="peptide" → raw / n_peptides
    When either argument is None the raw counts are returned unchanged (backward
    compatibility for callers that have not yet been updated).

    Reads and reindexes by the CSV's "Frame" column rather than raw row order.
    Some descriptors (observed: ADI, at small system sizes / early-dispersed
    reference trajectories) omit the CSV row entirely for a frame where no
    aggregate meets their internal size gate, instead of writing a zero row like
    TFI/SFI/VFI/FFI do. Reading positionally then silently misaligns that
    descriptor's series against the (frame-complete) positions/energies arrays
    and trips the caller's frame-count check. Reindexing onto the union of frame
    indices seen across all five descriptors and filling any descriptor's
    missing frames with 0.0 (physically correct: no qualifying aggregate) fixes
    this without changing behavior when every descriptor already covers every
    frame (the previously-validated 1200/1600-FF case).
    """
    n_beads = (n_peptides * n_beads_per_peptide) if (n_peptides is not None and n_beads_per_peptide is not None) else None

    raw_by_descriptor = {}
    all_frames = set()
    for descriptor_name, descriptor_spec in DESCRIPTOR_SPECS.items():
        csv_path = _latest_frame_results_csv(output_dir, descriptor_name)
        with open(csv_path, "r", newline="") as handle:
            rows = list(csv.DictReader(handle))
        if not rows:
            raise ValueError(f"Descriptor CSV is empty for {descriptor_name}: {csv_path}")
        field_name = descriptor_spec["field"]
        frame_values = {int(row["Frame"]): float(row[field_name]) for row in rows}
        raw_by_descriptor[descriptor_name] = (frame_values, csv_path)
        all_frames.update(frame_values.keys())
    frame_index = sorted(all_frames)

    descriptor_series = {}
    source_paths = {}
    for descriptor_name, descriptor_spec in DESCRIPTOR_SPECS.items():
        frame_values, csv_path = raw_by_descriptor[descriptor_name]
        raw = onp.asarray([frame_values.get(frame, 0.0) for frame in frame_index], dtype=onp.float64)
        if n_beads is not None:
            unit = descriptor_spec.get("unit", "bead")
            denom = float(n_peptides) if unit == "peptide" else float(n_beads)
            descriptor_series[descriptor_name] = raw / denom
        else:
            descriptor_series[descriptor_name] = raw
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