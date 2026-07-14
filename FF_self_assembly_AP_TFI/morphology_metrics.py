"""morphology_metrics.py

Target-block parsing + penalty helpers for the AP_TFI contrast loss: the
asphericity / sphericity / radial_std / ADI-extent / hollow axes computed by
observables/shape.py. Mirrors descriptor_metrics.py's target-block pattern
(build_descriptor_target_block) but for the in-repo shape series rather than
the external descriptor-suite subprocess bridge.

See plan_FF_self_assembly_AP_TFI.md SS2-SS5 for the loss architecture this
implements: a one-sided residual per axis (direction in {max, min, anti,
band}), a per-term weight/scale, and a single support-triggered curriculum
gate g_k(theta) = sigmoid(a * (f_ADI(theta) - f0)) shared by every
extent-gated axis.
"""

from __future__ import annotations

import jax.numpy as jnp


# Maps each Morphology YAML entry name to the observables.shape series field
# it reweights (see observables/shape.py::SHAPE_SERIES_FIELDS).
MORPHOLOGY_SERIES_FIELD = {
    "TFI_asphericity": "asphericity_swm",
    "VFI_sphericity": "sphericity_swm",
    "TFI_radial_std": "radial_std_swm",
    "ADI_extent": "extent_fraction",
    "TFI_hollow": "hollow_soft",
}

# Default one-sided residual direction per axis (plan SS2); the YAML may
# override via an explicit "direction" key.
DEFAULT_DIRECTION = {
    "TFI_asphericity": "max",
    "VFI_sphericity": "anti",
    "TFI_radial_std": "band",
    "ADI_extent": "min",
    "TFI_hollow": "max",
}


def build_morphology_target_block(raw_morphology_block, raw_gate_block, default_tail_fraction, default_min_tail_frames):
    """Parse the YAML "Morphology" + "MorphologyGate" blocks into plain dicts.

    Every axis in MORPHOLOGY_SERIES_FIELD is always present in the returned
    dict (weight defaults to 0.0 -- present in the log, inert in the loss --
    when the YAML omits it), mirroring the "target: null" => disabled
    convention already used for the Descriptors block.
    """
    morphology_target_info = {}
    for axis_name, series_field in MORPHOLOGY_SERIES_FIELD.items():
        axis_block = dict(raw_morphology_block.get(axis_name, {}))
        direction = axis_block.get("direction", DEFAULT_DIRECTION[axis_name])
        entry = {
            "series_field": series_field,
            "direction": direction,
            "weight": float(axis_block.get("weight", 0.0)),
            "scale": float(axis_block.get("scale", 1.0)),
            "tier": int(axis_block.get("tier", 0)),
            "extent_gated": bool(axis_block.get("extent_gated", False)),
            "tail_fraction": float(axis_block.get("tail_fraction", default_tail_fraction)),
            "min_tail_frames": int(axis_block.get("min_tail_frames", default_min_tail_frames)),
        }
        if direction == "band":
            entry["band_lo"] = float(axis_block.get("band_lo", 0.0))
            entry["band_hi"] = float(axis_block.get("band_hi", 0.0))
        elif direction == "min":
            entry["floor"] = float(axis_block.get("floor", 0.0))
        else:  # "max" or "anti"
            entry["target"] = float(axis_block.get("target", 0.0))
        morphology_target_info[axis_name] = entry

    gate_block = dict(raw_gate_block or {})
    morphology_gate_info = {
        "f0": float(gate_block.get("f0", 0.40)),
        "a": float(gate_block.get("a", 10.0)),
    }
    return morphology_target_info, morphology_gate_info


def residual(value, block):
    """One-sided residual r_k(theta), NOT yet scaled/squared/weighted (plan SS2)."""
    direction = block["direction"]
    if direction == "max":
        return jnp.maximum(0.0, block["target"] - value)
    if direction == "anti":
        return jnp.maximum(0.0, value - block["target"])
    if direction == "min":
        return jnp.maximum(0.0, block["floor"] - value)
    if direction == "band":
        return jnp.maximum(0.0, block["band_lo"] - value) + jnp.maximum(0.0, value - block["band_hi"])
    raise ValueError(f"Unknown morphology direction: {direction}")


def curriculum_gate(f_adi, f0, a):
    """g_k(theta) = sigmoid(a * (f_ADI(theta) - f0)); plan SS4(iii)/SS5."""
    return jnp.asarray(1.0) / (1.0 + jnp.exp(-a * (f_adi - f0)))
