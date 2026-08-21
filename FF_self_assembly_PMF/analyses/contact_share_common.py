#!/usr/bin/env python3
"""contact_share_common.py -- the classification table and the small
MDAnalysis-free helpers shared between contact_share_analysis.py (the
trajectory-reading engine) and plot_pmf_iteration.py (the per-run plotter).
This is "one definition of the classification" (contact_share_analysis.py's
own docstring) taken literally: both callers import the six-pair table from
HERE rather than one of them re-typing it.

This module itself imports nothing beyond the standard library -- no
MDAnalysis, no matplotlib, no numpy. That is good hygiene on its own terms,
but it does NOT make plot_pmf_iteration.py runnable under a bare `python3`:
that file already does `import opt_wet_m3 as _m`, and opt_wet_m3.py imports
MDAnalysis/jax/ray/optax at its own module level, so plot_pmf_iteration.py
has never been import-safe without the project's own conda environment
(measured 2026-08-20 -- see that file's own module docstring). Importing
this module from plot_pmf_iteration.py therefore adds no NEW dependency,
which is the property actually worth having; it does not preserve a
bare-python3 property that was never there. See contact_share_analysis.py's
own module docstring for the classification's full rationale (dipeptide atom
order, the resample-only limitation, the two estimators).
"""
from __future__ import annotations

import collections
from pathlib import Path

CUTOFF_NM = 0.65

# The six site pairs, fixed once (contact_share_analysis.py's own module
# docstring has the full rationale). Values: (left pool, right pool, is this
# a same-pool pair needing the left_idx<right_idx dedup?).
PAIR_TOKENS = ["SC1_SC1", "SC1_SC23", "SC23_SC23", "SC1_BB", "SC23_BB", "BB_BB"]
PAIR_POOLS = {
    "SC1_SC1":   ("SC1", "SC1", True),
    "SC1_SC23":  ("SC1", "SC23", False),
    "SC23_SC23": ("SC23", "SC23", True),
    "SC1_BB":    ("SC1", "BB", False),
    "SC23_BB":   ("SC23", "BB", False),
    "BB_BB":     ("BB", "BB", True),
}
PAIR_WORDS = {
    "SC1_SC1": "inner ring / inner ring",
    "SC1_SC23": "inner ring / outer ring",
    "SC23_SC23": "outer ring / outer ring",
    "SC1_BB": "inner ring / backbone",
    "SC23_BB": "outer ring / backbone",
    "BB_BB": "backbone / backbone",
}
# Coarse rollups. backbone_backbone is already both fine and coarse, so it
# is never listed as a rollup member of itself.
ROLLUP_MEMBERS = {
    "sidechain_sidechain": ["SC1_SC1", "SC1_SC23", "SC23_SC23"],
    "sidechain_backbone": ["SC1_BB", "SC23_BB"],
}
ROLLUP_WORDS = {
    "sidechain_sidechain": "ring / ring (any inner/outer combination)",
    "sidechain_backbone": "ring / backbone (any inner/outer combination) -- the legacy pooled SC<->BB share",
}


def find_itp_near(topology_path):
    topology_path = Path(topology_path)
    candidates = [
        topology_path.parent / "FF_cg.itp",
        topology_path.parent / "inputs" / "FF_cg.itp",
        topology_path.parent.parent / "FF_cg.itp",
        topology_path.parent.parent / "inputs" / "FF_cg.itp",
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return None


def read_bead_types_from_itp(itp_path):
    """Parses the [ atoms ] block of a martinize2-generated peptide .itp.
    Columns (whitespace-separated): nr, type, resnr, residue, atom, cgnr,
    charge[, mass]. Returns {"BB": [...], "SC1": [...], "SC2_SC3": [...]} of
    distinct bead types seen for each site. Pure text parsing -- no
    MDAnalysis needed, which is why this lives here rather than in
    contact_share_analysis.py alone."""
    site_types = {"BB": set(), "SC1": set(), "SC2_SC3": set()}
    in_atoms = False
    for raw_line in Path(itp_path).read_text().splitlines():
        line = raw_line.split(";", 1)[0].strip()
        if not line:
            continue
        if line.startswith("["):
            in_atoms = line.strip("[] ").lower() == "atoms"
            continue
        if not in_atoms:
            continue
        parts = line.split()
        if len(parts) < 5:
            continue
        bead_type, atom_name = parts[1], parts[4]
        if atom_name == "BB":
            site_types["BB"].add(bead_type)
        elif atom_name == "SC1":
            site_types["SC1"].add(bead_type)
        elif atom_name in ("SC2", "SC3"):
            site_types["SC2_SC3"].add(bead_type)
    return {key: sorted(values) for key, values in site_types.items()}


def subtitle_from_bead_types(bead_types):
    if not bead_types or not any(bead_types.values()):
        return "bead types: FF_cg.itp not found near this trajectory -- see provenance"
    bb = "/".join(bead_types.get("BB", [])) or "?"
    sc1 = "/".join(bead_types.get("SC1", [])) or "?"
    sc23 = "/".join(bead_types.get("SC2_SC3", [])) or "?"
    text = f"SC1 = {sc1}, SC2/SC3 = {sc23}, BB = {bb}"
    # Section 7.2: Martini 2.1 gives SC1 and SC2/SC3 the SAME bead type (both
    # SC4) -- say so explicitly rather than leaving the reader to notice two
    # different site pairs share one physical interaction.
    if set(bead_types.get("SC1", [])) and set(bead_types.get("SC1", [])) == set(bead_types.get("SC2_SC3", [])):
        text += " -- SC1 and SC2/SC3 are the SAME bead type here, so SC1_SC1/SC1_SC23/SC23_SC23 are physically identical interactions"
    return text


def two_line_pair_label(token, bead_types):
    """Section 4.4: "bar-chart x-tick labels on two lines: site pair on top,
    bead types beneath." bead_types is read_bead_types_from_itp's own
    {"BB": [...], "SC1": [...], "SC2_SC3": [...]}, so this is force-field
    aware without the classification itself ever depending on it."""
    left_name, right_name, _ = PAIR_POOLS[token]
    type_key = {"SC1": "SC1", "SC23": "SC2_SC3", "BB": "BB"}
    type_str = {
        pool: "/".join(bead_types.get(type_key[pool], [])) or "?" for pool in ("SC1", "SC23", "BB")
    }
    return f"{token}\n({type_str[left_name]}<->{type_str[right_name]})"


def get_pair_or_rollup_share(shares_dict, window_name, token):
    """shares_dict: {window_name: {pair_token: fraction}}. token may be one
    of the six fine PAIR_TOKENS or one of the two ROLLUP_MEMBERS keys."""
    if token in ROLLUP_MEMBERS:
        return sum(shares_dict[window_name][member] for member in ROLLUP_MEMBERS[token])
    return shares_dict[window_name][token]


def load_pooled_csv(pooled_path):
    """{pair: {iteration: pooled_share_fraction}} from a
    contact_share_pooled_<System>.csv written by contact_share_analysis.py's
    --mode optimizer-run. Pure csv-module parsing, no pandas/numpy."""
    import csv

    out = collections.defaultdict(dict)
    pooled_path = Path(pooled_path)
    if not pooled_path.exists():
        return out
    with open(pooled_path, newline="") as handle:
        for row in csv.DictReader(handle):
            if row.get("pooled_share_fraction", "") == "":
                continue
            out[row["pair"]][int(row["iteration"])] = float(row["pooled_share_fraction"])
    return out
