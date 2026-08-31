#!/usr/bin/env python3
"""plot_pmf_iteration.py -- per-run PMF figures (plan_FF_PMF.md SS7.2, Phase 4b.3).

Reads a run's log/ directory and log/params.txt and writes the eleven-figure
set plus iteration_summary.csv into <run_dir>/analysis/overview/. Every
number here comes from files the optimizer already writes -- no new GROMACS
calls, no new simulation.

Multi-system aware (fixed 2026-08-12, after Phase 8's dimer+80mer run showed
this script was hardcoded single-system -- see code_changes.md same date).
Every per-run-log quantity is parsed keyed by (system, temperature); every
grid/fit-range/plateau/umbrella_k/target-reference/external-context value is
read PER SYSTEM from that system's own target YAML via load_system_configs,
never from params.txt's global CLI echo (which load_ff_targets itself only
ever uses as a YAML-absent fallback default). System-specific figures carry
a "_<System>" filename suffix; figures about the shared trainable parameters
(nb_params, gradients) or wall-clock (wall_time) stay global, one per run.

Tier A (the story): pmf_evolution, pmf_depth_band, parameter_plane,
residual_profile.
Tier B (diagnostics): loss_components, neff_per_window, mean_force,
window_quality, gradients, b22, contact_share, wall_time.
Plus (2026-08-22, important.md Q88): update_rule_weighting.png and its
update_rule_weighting.csv -- four panels answering, for THIS run, whether the
loss or the update rule decided how far each group moved. Reads only
log/grads.txt, log/group_scales.txt and log/params.txt. Skips itself, with a
printed reason, on a run too short to have a step distribution or whose logged
group set cannot be lined up with the active GROUP_ORDER.
Plus (2026-08-20 extension, request 1/3/4/8): per-system
contact_share_sidechain_backbone_<System>.png (the legacy pooled figure,
renamed; still reads log/contact_share.txt only),
contact_share_sidechain_sidechain_<System>.png, contact_share_all_pairs_<System>.png
and six contact_share_<pair>_<System>.png fine-pair figures, sourced from
log/contact_share_by_pair.txt (dense, every iteration) with a
contact_share_pooled_<System>.csv fallback (sparse, resample iterations
only, written separately by contact_share_analysis.py) for any run started
before that log file existed. contact_and_b22_FFdimer.png no longer exists;
b22_FFdimer.png is its B22-only replacement.
Plus: iteration_summary.csv.

This file has never actually run under a bare `python3`: it already does
`import opt_wet_m3 as _m` (line ~73, for GROUP_ORDER/GROUP_PAIR_SPECS), and
opt_wet_m3.py imports MDAnalysis/jax/ray/optax at ITS module level --
measured 2026-08-20, `python3 -c "import plot_pmf_iteration"` raises
`ModuleNotFoundError: No module named 'MDAnalysis'` under a plain
interpreter. In practice this file always runs under
`/home/go34rit/miniconda3/envs/jax-martini-gpu/bin/python3`, because
opt_wet_m3.py's own run() sets `FF_PLOT_PYTHON=sys.executable` before
invoking plot_pmf_overview.sh (opt_wet_m3.py lines ~1903/1963/2023);
plot_pmf_overview.sh's bare `python3` default only matters for a human
running it manually outside that environment, which was already broken
before this file existed. None of that changes the design choice actually
worth keeping: all NEW trajectory work (the six-pair contact counting) lives
in contact_share_analysis.py, and this file only reads the text logs and
CSVs that other tools already wrote -- so it adds no NEW dependency beyond
the one it already had.

Degrades gracefully on a run with only one or two iterations, and on a run
whose targets/.../reference/*.npz is missing (pass --no-target, or it is
found and skipped automatically).

Usage: python plot_pmf_iteration.py <run_dir> [--no-target]
"""
from __future__ import annotations

import argparse
import ast
import csv
import json
import re
import sys
from pathlib import Path

import numpy as onp

try:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except ImportError:
    plt = None

# --group-scheme awareness (plan_FF_PMF.md SS15.6, added 2026-08-16). Import
# opt_wet_m3 itself rather than re-typing its group tables here, so this
# script can never silently drift out of sync with the module that actually
# defines them (same reasoning as every checks/*.py script's own bootstrap).
_FORK_DIR = Path(__file__).resolve().parent.parent
if str(_FORK_DIR) not in sys.path:
    sys.path.insert(0, str(_FORK_DIR))
import opt_wet_m3 as _m

# The six-pair contact-share classification (2026-08-20 extension) --
# contact_share_common.py imports nothing beyond
# the standard library, so pulling it in here does not add an MDAnalysis
# dependency this file must otherwise stay free of (all trajectory work
# lives in contact_share_analysis.py; this file only ever reads text logs
# and CSVs).
import contact_share_common as csc

GROUP_ORDER_LUMPED = _m.GROUP_ORDER_LUMPED
GROUP_LABELS_LUMPED = {
    "aromatic_aromatic": "ring<->ring",
    "aromatic_backbone": "ring<->backbone",
    "aromatic_water": "ring<->water",
    "backbone_water": "backbone<->water",
    "backbone_backbone": "backbone<->backbone",
}
GROUP_COLORS_LUMPED = {
    "aromatic_aromatic": "tab:orange",
    "aromatic_backbone": "tab:red",
    "aromatic_water": "tab:blue",
    "backbone_water": "tab:green",
    "backbone_backbone": "tab:purple",
}
GROUP_LINESTYLES_LUMPED = {g: "-" for g in GROUP_ORDER_LUMPED}

# Split scheme (plan SS15.2/SS15.6): S_ring = Small ring bead (SC4, attached
# to the backbone); T_ring = the two Tiny ring beads (TC5, the outer ones).
# Colour by FAMILY (ring<->ring / ring<->backbone / water), dashed line for
# the T_ (tiny) half of each pair, matching the plan's own figure spec.
GROUP_ORDER_SPLIT = _m.GROUP_ORDER_SPLIT
GROUP_LABELS_SPLIT = {
    "S_ring_S_ring": "S_ring<->S_ring",
    "S_ring_T_ring": "S_ring<->T_ring",
    "T_ring_T_ring": "T_ring<->T_ring",
    "S_ring_backbone": "S_ring<->backbone",
    "T_ring_backbone": "T_ring<->backbone",
    "S_ring_water": "S_ring<->water",
    "T_ring_water": "T_ring<->water",
    "backbone_backbone": "backbone<->backbone",
    "backbone_water": "backbone<->water",
    "water_water": "water<->water",
}
GROUP_COLORS_SPLIT = {
    "S_ring_S_ring": "#fdba74",     # ring<->ring family (orange)
    "S_ring_T_ring": "#fb923c",
    "T_ring_T_ring": "black",       # was #c2410c, too close to T_ring_backbone's #b91c1c to tell apart (2026-08-19 user report)
    "S_ring_backbone": "#fca5a5",   # ring<->backbone family (red)
    "T_ring_backbone": "#b91c1c",
    "S_ring_water": "#93c5fd",      # water family (blue)
    "T_ring_water": "#1d4ed8",
    "backbone_backbone": "tab:purple",
    "backbone_water": "tab:green",
    "water_water": "#ec4899",       # 10th group, opt-in via --include-water-water (2026-08-21) -- pink, user request
}
GROUP_LINESTYLES_SPLIT = {
    "S_ring_S_ring": "-", "S_ring_T_ring": "-", "T_ring_T_ring": "--",
    "S_ring_backbone": "-", "T_ring_backbone": "--",
    "S_ring_water": "-", "T_ring_water": "--",
    "backbone_backbone": "-", "backbone_water": "-",
    "water_water": "-",
}

# Module-level "active scheme" globals, rebound once by configure_group_display()
# at the top of main() -- exactly the same rebinding pattern opt_wet_m3.py's
# own configure_group_scheme() uses, and for the same reason: every function
# below already reads these three names from module scope, so this is the
# only call site that needs to know which scheme is active. Default to
# lumped so this file still works if ever imported without main() running.
# ACTIVE_SCHEME is the string form ("lumped"/"split"), tracked separately from
# GROUP_ORDER itself: once --include-water-water appends a 10th entry (below),
# GROUP_ORDER is a freshly-built list and `GROUP_ORDER is GROUP_ORDER_SPLIT`
# would silently go False even though the split scheme is still active, which
# would corrupt every split-vs-lumped display decision in this file (titles,
# figsize, which reference line to draw). Every such check reads ACTIVE_SCHEME
# instead, never object identity against GROUP_ORDER_SPLIT/GROUP_ORDER_LUMPED.
GROUP_ORDER = GROUP_ORDER_LUMPED
GROUP_LABELS = GROUP_LABELS_LUMPED
GROUP_COLORS = GROUP_COLORS_LUMPED
GROUP_LINESTYLES = GROUP_LINESTYLES_LUMPED
ACTIVE_SCHEME = "lumped"


def detect_group_scheme(params):
    """--group-scheme is only logged in params.txt from 2026-08-16 onward;
    every run before that date predates the split scheme entirely and IS
    lumped, so absence means lumped, not an error."""
    return params.get("group_scheme", "lumped")


def detect_include_water_water(params):
    """include_water_water is only logged in params.txt from 2026-08-21
    onward (the --include-water-water flag's own addition date); absence
    means False, not an error -- same "absence means the pre-existing
    default" convention as detect_group_scheme above. Mirrors
    rebuild_optimized_itp.py's read_include_water_water() (important.md
    Q85), which fixed the identical gap in the held-out-test rebuild path;
    this is the same gap in the per-iteration plotting path, found
    2026-08-22 when water_water was missing from nb_params.png/gradients.png
    on a live --include-water-water run (phase21)."""
    return params.get("include_water_water", "False").strip() == "True"


def configure_group_display(scheme, include_water_water=False):
    global GROUP_ORDER, GROUP_LABELS, GROUP_COLORS, GROUP_LINESTYLES, ACTIVE_SCHEME
    _m.configure_group_scheme(scheme, include_water_water)  # keeps _m.GROUP_ORDER/_m.GROUP_PARENT in sync too
    ACTIVE_SCHEME = scheme
    if scheme == "lumped":
        GROUP_ORDER = GROUP_ORDER_LUMPED
        GROUP_LABELS = GROUP_LABELS_LUMPED
        GROUP_COLORS = GROUP_COLORS_LUMPED
        GROUP_LINESTYLES = GROUP_LINESTYLES_LUMPED
    elif scheme == "split":
        # Additive, same convention as opt_wet_m3.configure_group_scheme's own
        # GROUP_ORDER_SPLIT + ["water_water"]: never mutates GROUP_ORDER_SPLIT
        # itself, so a non-water-water split run's GROUP_ORDER stays the same
        # 9-element list object it always was.
        GROUP_ORDER = GROUP_ORDER_SPLIT + ["water_water"] if include_water_water else GROUP_ORDER_SPLIT
        GROUP_LABELS = GROUP_LABELS_SPLIT
        GROUP_COLORS = GROUP_COLORS_SPLIT
        GROUP_LINESTYLES = GROUP_LINESTYLES_SPLIT
    else:
        raise ValueError(f"Unknown group_scheme in params.txt: {scheme!r} (expected 'lumped' or 'split')")
# The dimer's own success band -- DIMER-ONLY. Never draw this on a non-dimer
# system's depth plot (Phase 8's own bug: FF80mer depths ~13-23 kJ/mol plotted
# against this band, which is meaningless for that profile).
# ⚑ 2026-08-13: the floor moved 3.77 -> 5.50.  3.77 was SC3/TC3-Q3, the only
# COMBINED S/T set the paper reports as tube-forming and NOT one of its three
# sets above a 0.4 tube fraction -- i.e. a marginal tube-former.  5.50 +- 0.19
# is the paper's own BEST set, SC4/SC4-Q4, measured with real bead types under
# the identical protocol P* (FINDINGS-2026-08-08 SS13).  Both endpoints of the
# band now have the SAME measured tube fraction, 0.58, one per Martini
# generation.  This is a REPORTING criterion only: it has never entered the
# loss, which fits the full 21-point Martini 2.1-E curve.
SUCCESS_BAND_LO, SUCCESS_BAND_HI = 5.50, 7.24  # kJ/mol
DIMER_SYSTEM_NAME = "FFdimer"  # B22/success-band are physically meaningful for this system only


# ----------------------------------------------------------------------
# Generic log parsing. All of it reads text the optimizer already wrote;
# nothing here re-derives a number GROMACS or JAX did not already compute.
# ----------------------------------------------------------------------

def parse_params(path):
    params = {}
    if not path.exists():
        return params
    for line in path.read_text().splitlines():
        if ":" not in line:
            continue
        key, _, value = line.partition(":")
        params[key.strip()] = value.strip()
    return params


def parse_flat_series(path):
    """One float per line (loss.txt, drift_loss.txt) -- both GLOBAL: total
    loss and the drift term are single scalars shared across every system in
    the run (loss_fn sums pmf_loss over systems before sqrt; drift_loss_sum
    is computed once from the shared log_scales, see code_changes.md
    2026-08-12 Task 4a fix)."""
    if not path.exists():
        return []
    values = []
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            values.append(float(line))
        except ValueError:
            continue
    return values


def _iter_balanced_dicts(text):
    """Yield each top-level {...} block from text with no separators between
    them (n_effs.txt/all_losses.txt/grads.txt: one pprint block per
    iteration, back to back). Braces here only ever nest -- none of these
    files ever put a literal "{" or "}" inside a quoted string."""
    depth = 0
    start = None
    for idx, ch in enumerate(text):
        if ch == "{":
            if depth == 0:
                start = idx
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0 and start is not None:
                yield text[start:idx + 1]
                start = None


def parse_dict_series(path, strip_jax_array=False):
    """One dict per iteration, in file order, with no "Iteration N:" label
    (n_effs.txt, all_losses.txt: {system: {temp: {...}}}; grads.txt: GLOBAL,
    {'lj_groups': {'log_scales': [...]}}, one vector shared by every system
    since there is exactly one trainable parameter set). Use system_series()
    to pull one system's per-iteration values out of the former two."""
    if not path.exists():
        return []
    text = path.read_text()
    if strip_jax_array:
        text = re.sub(r"Array\((\[[^\]]*\]),\s*dtype=\w+\)", r"\1", text)
    out = []
    for block in _iter_balanced_dicts(text):
        try:
            out.append(ast.literal_eval(block))
        except (ValueError, SyntaxError):
            continue
    return out


def system_series(dict_list, system, temp):
    """[{'FFdimer': {'303': {...}}, 'FF80mer': {'303': {...}}}, ...]
    (all_losses.txt / n_effs.txt, one dict per iteration in FILE order,
    i.e. list index == optimizer iteration index) -> [value_or_None, ...],
    same length as dict_list. `temp` must be the plain-digits string these
    dicts key by ("303", not "303K") -- matches the (system, temp) tuples
    parse_iteration_blocks() and parse_contact_share() use, so a caller can
    share one (system, temp) pair across every parsed log."""
    out = []
    for entry in dict_list:
        out.append((entry.get(system) or {}).get(temp))
    return out


def pmf_loss_series(all_losses, system, temp):
    """system_series(all_losses.txt, ...) gives, per iteration, the whole
    {'pmf_loss': x, 'weight': y} dict for that (system, temp) -- this pulls
    out just the scalar pmf_loss, or None where that (system, temp) has no
    entry that iteration (e.g. the run has not reached it yet)."""
    return [
        (entry.get("pmf_loss") if isinstance(entry, dict) else None)
        for entry in system_series(all_losses, system, temp)
    ]


def parse_iteration_dict_blocks(path):
    """"Iteration N: {dict}" or "Iteration N:\\n{dict}" (bounds_hit.txt,
    group_scales.txt) -> {iteration_index: dict}. GLOBAL: both files record
    the shared trainable parameters, not a per-system quantity."""
    if not path.exists():
        return {}
    text = path.read_text()
    out = {}
    for m in re.finditer(r"Iteration (\d+):", text):
        iter_idx = int(m.group(1))
        rest = text[m.end():]
        depth = 0
        start = None
        for idx, ch in enumerate(rest):
            if ch == "{":
                if depth == 0:
                    start = idx
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0 and start is not None:
                    try:
                        out[iter_idx] = ast.literal_eval(rest[start:idx + 1])
                    except (ValueError, SyntaxError):
                        pass
                    break
    return out


def parse_iteration_blocks(path):
    """"\\nIteration N:\\n- system, tempK: value\\n[- system2, tempK: value\\n]"
    (pmf_curve.txt, pmf_depth.txt, pmf_position.txt, pmf_residual_rms.txt,
    b22.txt, window_means.txt, window_vars.txt) -> {iteration_index:
    {(system, temp): value}}. One "- system, tempK: value" line per system
    actually present that iteration -- a single-system run has exactly one;
    Phase 8's dimer+80mer run has two, and the *first* one written is
    FF80mer, not FFdimer (glob() order over targets/phase8/*.yaml is
    alphabetical, "ff_80mer..." < "ff_dimer...") -- the exact ordering
    assumption that made the old single-system leaf_dict()/blocks.setdefault
    silently plot FF80mer's numbers under FFdimer's labels (code_changes.md
    2026-08-12). Use select_system() to recover one system's own series."""
    if not path.exists():
        return {}
    text = path.read_text()
    blocks = {}
    current_iter = None
    for line in text.splitlines():
        m = re.match(r"Iteration (\d+):", line.strip())
        if m:
            current_iter = int(m.group(1))
            continue
        m = re.match(r"- (\S+), (\d+)K: (.+)", line.strip())
        if m and current_iter is not None:
            system_name, temp_str, raw_value = m.groups()
            try:
                value = ast.literal_eval(raw_value)
            except (ValueError, SyntaxError):
                value = raw_value
            blocks.setdefault(current_iter, {})[(system_name, temp_str)] = value
    return blocks


def select_system(blocks, system, temp):
    """{iteration_index: {(system, temp): value}} -> {iteration_index:
    value} for exactly one (system, temp) pair -- the per-system view every
    single-system plot function operates on."""
    out = {}
    for iter_idx, entry in blocks.items():
        if (system, temp) in entry:
            out[iter_idx] = entry[(system, temp)]
    return out


def parse_contact_share(path):
    """contact_share.txt: "\\nIteration N:\\n- system, tempK: {window:
    share}\\n[- system2, tempK: {...}\\n]" (the dict value can wrap across
    lines, unlike parse_iteration_blocks's scalar/list values, so it needs
    its own brace scan) -> {iteration_index: {(system, temp): {window_name:
    share}}}.

    2026-08-19 fix: the previous version's outer re.finditer pattern was
    anchored to "Iteration N:\\n- ..." as one literal match, so it could
    only ever find the FIRST "- system, tempK:" line following each
    Iteration header -- exactly one match per iteration, however many
    systems were actually logged that iteration. A single-system (dimer-only)
    run has exactly one such line, so this never showed up there. A joint
    dimer+80mer run has two, and per parse_iteration_blocks's own docstring
    FF80mer is always written first (alphabetical glob() order); its line
    silently absorbed the only match, and FFdimer's line -- right after it,
    not preceded by its own "Iteration N:" header -- was never reached. That
    is why contact_and_b22_FFdimer.png's left panel (FFdimer's own pooled
    contact share) was empty for every joint dimer+80mer run: not a data
    problem, this parser. Fixed by first locating every "Iteration N:"
    header's span, then scanning *within* each span for every "- system,
    tempK:" line it contains, matching parse_iteration_blocks's own
    multi-system handling."""
    if not path.exists():
        return {}
    text = path.read_text()
    out = {}
    iter_headers = list(re.finditer(r"Iteration (\d+):\s*\n", text))
    for h_idx, header in enumerate(iter_headers):
        iter_idx = int(header.group(1))
        block_start = header.end()
        block_end = iter_headers[h_idx + 1].start() if h_idx + 1 < len(iter_headers) else len(text)
        block = text[block_start:block_end]
        for m in re.finditer(r"^- (\S+), (\d+)K: ", block, re.MULTILINE):
            system_name, temp_str = m.group(1), m.group(2)
            rest = block[m.end():]
            depth = 0
            start = None
            for idx, ch in enumerate(rest):
                if ch == "{":
                    if depth == 0:
                        start = idx
                    depth += 1
                elif ch == "}":
                    depth -= 1
                    if depth == 0 and start is not None:
                        try:
                            out.setdefault(iter_idx, {})[(system_name, temp_str)] = ast.literal_eval(rest[start:idx + 1])
                        except (ValueError, SyntaxError):
                            pass
                        break
    return out


def window_name_to_r0(name):
    """"w0p30" -> 0.30, "w1p75" -> 1.75 (parses format_window_name's output
    back to a float; does not need to replicate its formatting logic)."""
    whole, _, frac = name[1:].partition("p")
    return float(f"{whole}.{frac}")


def fork_root_of(run_dir):
    """The fork a run's targets/ live under is the fork whose optimizer
    produced the run -- this script's own location (_FORK_DIR), not
    anything derived from run_dir. Used to assume run_dir sits at
    "<fork_root>/output/<run_name>" and climb ".parent.parent" from there,
    which broke silently (2026-08-24) the moment a run's own output
    directory was relocated outside output/ entirely: the 9 pstar-* runs
    moved to PMF_prework/pstar_beadswap_validation/optimizer_runs/<name>
    during that day's reorg, a sibling tree with no path back up to
    FF_self_assembly_PMF at all, so ".parent.parent" (and even an
    upward directory search from run_dir) silently landed on the wrong
    directory -- no error, just an empty system config, a "target
    reference found for 0/N" print, and a downstream KeyError in
    generate_tier_c. run_dir is accepted for signature compatibility with
    every existing call site but is intentionally unused now."""
    del run_dir
    return _FORK_DIR


def load_system_configs(run_dir, params, no_target):
    """Reads targets_dir's YAML file(s) directly (JSON-formatted; this
    duplicates a small slice of opt_wet_m3.py::load_ff_targets's own
    parsing rather than importing that module, matching this script's
    existing bare-import-isolation convention -- see find_window_root's
    docstring) to recover, PER (system, temperature): the fit-range grid,
    plateau range, umbrella_k, window r0 grid, and -- unless --no-target --
    the target curve + tolerance + external_context.

    This is the fix for the second half of Phase 8's analysis bug
    (code_changes.md 2026-08-12): load_ff_targets already reads
    fit_range_nm/plateau_range_nm/umbrella_k/window_centres from EACH
    system's own YAML (params.txt's r_min/r_max/window_spacing/pmf_fit_*
    globals are only its fallback defaults for a YAML that omits a field)
    -- but this plotter was reading only the global CLI echo, so FF80mer's
    22-point [2.8,4.9] nm curve got silently truncated onto FFdimer's
    21-point [0.45,1.45] nm grid (the `min(len(grid), len(w_theta))` guard
    this rewrite also deletes, in favour of an assertion, from every
    per-system caller below) and its target/tolerance was never found at
    all (targets/phase8/reference/*.npz does not exist; the real files are
    one directory level down, at <template_dir>/reference/*.npz).

    Returns {system_name: {temp_str: {...}}}, temp_str matching the plain
    digits key ("303") every log file uses.
    """
    targets_dir_raw = params.get("targets_dir")
    if not targets_dir_raw:
        return {}
    fork_root = fork_root_of(run_dir)
    targets_dir = (fork_root / targets_dir_raw).resolve()
    if not targets_dir.is_dir():
        return {}

    configs = {}
    for yaml_path in sorted(targets_dir.glob("**/*.yaml")):
        try:
            data = json.loads(yaml_path.read_text())
        except (OSError, ValueError):
            continue
        system_name = data.get("system")
        if not system_name:
            continue
        base_sim = data.get("Simulation", {})
        for temp_key, temp_data in data.get("Temperature", {}).items():
            dimer_block = temp_data.get("Dimer")
            if dimer_block is None:
                continue
            temp_str = re.sub(r"\D", "", str(temp_key)) or str(temp_key)

            sim_block = dict(base_sim)
            sim_block.update(temp_data.get("Simulation", {}))
            template_dir = (yaml_path.parent / sim_block.get("template_dir", ".")).resolve()

            fit_lo, fit_hi = dimer_block.get("fit_range_nm", [0.45, 1.45])
            fit_lo, fit_hi = float(fit_lo), float(fit_hi)
            grid_spacing = float(dimer_block.get("grid_spacing_nm", 0.05))
            plateau_lo, plateau_hi = dimer_block.get("plateau_range_nm", [1.50, 1.75])
            umbrella_k = float(dimer_block.get("umbrella_k", 1000.0))
            grid_fit = onp.round(onp.arange(fit_lo, fit_hi + 1e-9, grid_spacing), 4)

            if "window_centres" in dimer_block:
                window_r0 = onp.asarray(
                    sorted(round(float(c), 4) for c in dimer_block["window_centres"])
                )
            else:
                r_min = float(params.get("r_min", 0.30))
                r_max = float(params.get("r_max", 1.80))
                n = int(round((r_max - r_min) / grid_spacing)) + 1
                window_r0 = onp.round(r_min + grid_spacing * onp.arange(n), 4)

            reference = None
            if not no_target:
                ref_rel = dimer_block.get("reference")
                if ref_rel:
                    ref_path = (template_dir / ref_rel).resolve()
                    if ref_path.exists():
                        npz = onp.load(ref_path)
                        reference = {key: npz[key] for key in npz.files}

            configs.setdefault(system_name, {})[temp_str] = {
                "fit_lo": fit_lo,
                "fit_hi": fit_hi,
                "grid_spacing": grid_spacing,
                "plateau_lo": float(plateau_lo),
                "plateau_hi": float(plateau_hi),
                "umbrella_k": umbrella_k,
                "grid_fit": grid_fit,
                "window_r0": window_r0,
                "reference": reference,
                # Same default as opt_wet_m3.py/observables/pmf.py; a Phase-11
                # directional-pull target sets "none" and target_force_curve
                # must then skip the 2kT/r term it would otherwise subtract.
                "jacobian": dimer_block.get("jacobian", "radial"),
                "external_context": dimer_block.get("external_context", {}) or {},
            }
    return configs


def trainable_mask_from_params(params):
    """--freeze-groups may name a lumped PARENT (e.g. "aromatic_water") even
    under --group-scheme split, expanding to that parent's children (plan
    SS15.4.4) -- e.g. every phase13 launch command freezes parents, not
    split names directly, so this must do the same expansion opt_wet_m3.py
    itself does at run time, or every split group would misreport as
    trainable. configure_group_display() (called once in main()) already
    keeps _m.GROUP_ORDER/_m.GROUP_PARENT in sync with the active scheme."""
    raw = {g.strip() for g in params.get("freeze_groups", "").split(",") if g.strip()}
    frozen = _m.expand_freeze_group_names(raw) if raw else set()
    return {g: (g not in frozen) for g in GROUP_ORDER}


def system_temp_pairs(configs, log):
    """The (system, temp) pairs this run actually has data for, in a stable
    order (configs' own YAML-glob order if available -- typically puts the
    physically primary system first for a single-system run -- falling back
    to whatever parse_iteration_blocks/system_series already discovered, for
    a --no-target run where load_system_configs found no YAML)."""
    pairs = [(system, temp) for system, temps in configs.items() for temp in temps]
    if pairs:
        return pairs
    seen = []
    for entry in log.get("pmf_depth_blocks", {}).values():
        for key in entry:
            if key not in seen:
                seen.append(key)
    return seen


# ----------------------------------------------------------------------
# iteration_summary.csv
# ----------------------------------------------------------------------

def write_iteration_summary_csv(out_path, log, params, configs, pairs):
    loss = log["loss"]
    drift = log["drift_loss"]
    scales = log["group_scales"]
    timing_by_iter = log["timing_by_iter"]

    n_iters = len(loss)
    if n_iters == 0:
        return

    # Per-(system,temp) precomputed series, so the per-row loop below is a
    # single dict lookup instead of re-parsing per row.
    per_pair = {}
    for system, temp in pairs:
        cfg = (configs.get(system) or {}).get(temp, {})
        n_ref_states = None
        # n_ref_states is per-system since Task 3 (code_changes.md
        # 2026-08-12): params.txt now logs a dict, not one shared int.
        n_ref_states_raw = params.get("n_ref_states")
        if n_ref_states_raw:
            try:
                parsed = ast.literal_eval(n_ref_states_raw)
                n_ref_states = float(parsed[system]) if isinstance(parsed, dict) else float(parsed)
            except (ValueError, SyntaxError, KeyError, TypeError):
                n_ref_states = None

        pmf_loss_series_vals = pmf_loss_series(log["all_losses"], system, temp)
        depth_series = select_system(log["pmf_depth_blocks"], system, temp)
        position_series = select_system(log["pmf_position_blocks"], system, temp)
        b22_series = select_system(log["b22_blocks"], system, temp) if system == DIMER_SYSTEM_NAME else {}
        curve_series = select_system(log["pmf_curve_blocks"], system, temp)
        neff_series = system_series(log["n_effs"], system, temp)
        contact_series = select_system(log["contact_share_blocks"], system, temp)

        target = cfg.get("reference")
        w_target = onp.asarray(target["w_target"]) if target is not None else None
        tol = onp.asarray(target["tolerance_kJ"]) if target is not None else None

        per_pair[(system, temp)] = dict(
            n_ref_states=n_ref_states,
            pmf_loss_series=pmf_loss_series_vals,
            depth_series=depth_series,
            position_series=position_series,
            b22_series=b22_series,
            curve_series=curve_series,
            neff_series=neff_series,
            contact_series=contact_series,
            fit_lo=cfg.get("fit_lo", 0.45),
            fit_hi=cfg.get("fit_hi", 1.45),
            w_target=w_target,
            tol=tol,
        )

    rows = []
    for i in range(n_iters):
        pmf_loss_total = 0.0
        pmf_loss_by_pair = {}
        for system, temp in pairs:
            v = per_pair[(system, temp)]["pmf_loss_series"]
            val = v[i] if i < len(v) else None
            pmf_loss_by_pair[(system, temp)] = val
            if val is not None:
                pmf_loss_total += val

        row = {
            "iteration": i,
            "loss": loss[i],
            "drift_loss": drift[i] if i < len(drift) else None,
            "had_resample": timing_by_iter.get(i, {}).get("had_resample"),
            "wall_seconds": timing_by_iter.get(i, {}).get("iteration_total_seconds"),
        }
        for group_name in GROUP_ORDER:
            row[f"scale_{group_name}"] = scales.get(i, {}).get(group_name)

        for system, temp in pairs:
            info = per_pair[(system, temp)]
            prefix = system
            pmf_loss = pmf_loss_by_pair[(system, temp)]
            depth = info["depth_series"].get(i)
            position = info["position_series"].get(i)
            b22 = info["b22_series"].get(i) if system == DIMER_SYSTEM_NAME else None
            curve = info["curve_series"].get(i)
            neff_map = info["neff_series"][i] if i < len(info["neff_series"]) else None
            n_ref_states = info["n_ref_states"]
            neff_fracs = (
                [v / n_ref_states for v in neff_map.values()]
                if neff_map and n_ref_states else []
            )
            contact_map = info["contact_series"].get(i, {})
            pooled_contact = [
                v for name, v in contact_map.items()
                if info["fit_lo"] <= window_name_to_r0(name) <= info["fit_hi"]
            ]

            resid_rms = resid_max = n_over_tol = None
            if curve is not None and info["w_target"] is not None and info["tol"] is not None:
                w_theta = onp.asarray(curve)
                w_target, tol = info["w_target"], info["tol"]
                n = min(len(w_theta), len(w_target))
                if n == len(w_theta) and n == len(w_target):
                    resid = (w_theta[:n] - w_target[:n]) / tol[:n]
                    resid_rms = float(onp.sqrt(onp.mean(resid ** 2)))
                    resid_max = float(onp.max(onp.abs(resid)))
                    n_over_tol = int(onp.sum(onp.abs(resid) > 1.0))

            row.update({
                f"{prefix}_pmf_loss": pmf_loss,
                f"{prefix}_loss_share": (pmf_loss / pmf_loss_total) if (pmf_loss is not None and pmf_loss_total) else None,
                f"{prefix}_depth": depth,
                f"{prefix}_position": position,
                f"{prefix}_b22": b22,
                f"{prefix}_resid_rms": resid_rms,
                f"{prefix}_resid_max": resid_max,
                f"{prefix}_n_points_over_tol": n_over_tol,
                f"{prefix}_contact_share": (sum(pooled_contact) / len(pooled_contact)) if pooled_contact else None,
                f"{prefix}_min_neff_frac": min(neff_fracs) if neff_fracs else None,
                f"{prefix}_median_neff_frac": float(onp.median(neff_fracs)) if neff_fracs else None,
            })
        rows.append(row)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


# ----------------------------------------------------------------------
# Tier A
# ----------------------------------------------------------------------

def plot_pmf_evolution(overview_dir, system, temp, cfg, curve_blocks):
    curve = select_system(curve_blocks, system, temp)
    if not curve:
        return
    fit_lo, fit_hi = cfg["fit_lo"], cfg["fit_hi"]
    plateau_lo, plateau_hi = cfg["plateau_lo"], cfg["plateau_hi"]
    grid = cfg["grid_fit"]
    target = cfg.get("reference")

    iters = sorted(curve.keys())
    shown = iters if len(iters) <= 8 else sorted(set(
        [iters[0]] + [iters[int(round(f * (len(iters) - 1)))] for f in onp.linspace(0, 1, 7)] + [iters[-1]]
    ))

    fig, ax = plt.subplots(figsize=(8.6, 5.4))
    ax.axvspan(fit_lo, fit_hi, color="#e2e8f0", alpha=0.5, zorder=0, label="fit range")
    ax.axvspan(plateau_lo, plateau_hi, color="#fde68a", alpha=0.4, zorder=0, label="plateau")
    if target is not None:
        r_fit = onp.asarray(target["r_fit"])
        w_target = onp.asarray(target["w_target"])
        tol = onp.asarray(target["tolerance_kJ"])
        ax.fill_between(r_fit, w_target - tol, w_target + tol, color="#16a34a", alpha=0.18, label="target +-s(r)")
        boot = target.get("sigma_bootstrap")
        if boot is not None:
            boot = onp.asarray(boot)
            ax.fill_between(r_fit, w_target - boot, w_target + boot, color="#16a34a", alpha=0.35,
                             label="target bootstrap SE")
        ax.plot(r_fit, w_target, color="#166534", linewidth=2.2,
                 label=f"{target.get('reference_label', 'target')} target")
        depth = float(onp.max(-w_target))
        pos = float(r_fit[onp.argmax(-w_target)])
        ax.scatter([pos], [-depth], marker="*", s=110, color="#166534", zorder=5,
                    label=f"target depth {depth:.2f} @ {pos:.2f} nm")

    if system == DIMER_SYSTEM_NAME:
        ax.axhspan(-SUCCESS_BAND_HI, -SUCCESS_BAND_LO, color="#dcfce7", alpha=0.35, zorder=0)
        ec = cfg.get("external_context", {})
        for label_key, err_key, label in (
            ("charmm36_colleague_kJ", "charmm36_err_kJ", "CHARMM36 (colleague)"),
            ("ff14ipq_anderson2018_kJ", None, "ff14ipq (Anderson 2018)"),
        ):
            if label_key in ec:
                y = -float(ec[label_key])
                ax.axhline(y, color="#94a3b8", linestyle=":", linewidth=1.0, alpha=0.8)
                ax.text(fit_hi, y, f" {label} {ec[label_key]:.1f}", va="center", ha="left",
                        fontsize=6.5, color="#64748b")

    cmap = plt.get_cmap("viridis")
    for i, iter_idx in enumerate(shown):
        w_theta = onp.asarray(curve[iter_idx])
        assert len(w_theta) == len(grid), (
            f"{system}/{temp}K iter {iter_idx}: pmf_curve has {len(w_theta)} points, "
            f"this system's own fit grid has {len(grid)} (fit_range_nm/grid_spacing_nm "
            f"from its YAML) -- a length mismatch here means the wrong system's grid was "
            f"used, not a length to silently truncate to."
        )
        color = cmap(i / max(len(shown) - 1, 1))
        ax.plot(grid, w_theta, color=color, linewidth=1.6,
                label=f"iter {iter_idx}" if len(shown) <= 8 else None, alpha=0.9)

    ax.axhline(0.0, color="gray", linewidth=0.6)
    ax.set_xlabel("r (nm)")
    ax.set_ylabel("w(r) (kJ/mol)")
    ax.set_title(f"{system} PMF evolution vs {target.get('reference_label', 'target') if target else 'target (not found)'}")
    ax.legend(frameon=False, fontsize=8, loc="upper right")
    fig.tight_layout()
    fig.savefig(overview_dir / f"pmf_evolution_{system}.png", dpi=180)
    plt.close(fig)


def plot_pmf_depth_band(overview_dir, system, temp, cfg, depth_blocks, position_blocks):
    depth = select_system(depth_blocks, system, temp)
    if not depth:
        return
    position = select_system(position_blocks, system, temp)
    iters = sorted(depth.keys())
    depths = [depth[i] for i in iters]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(7.6, 6.6), sharex=True)
    if system == DIMER_SYSTEM_NAME:
        # The [5.50, 7.24] kJ/mol success band is DIMER-ONLY (published
        # tube-former / Martini 2.1-E, both measured under this fork's own
        # protocol P*). Never draw it for another system's depth (Phase 8's
        # own bug plotted FF80mer's 13-23 kJ/mol depths against it).
        ax1.axhspan(SUCCESS_BAND_LO, SUCCESS_BAND_HI, color="#dcfce7", alpha=0.8, zorder=0)
        ax1.axhline(SUCCESS_BAND_LO, color="#16a34a", linestyle="--", linewidth=1.0)
        ax1.axhline(SUCCESS_BAND_HI, color="#16a34a", linestyle="--", linewidth=1.0)
        ax1.text(iters[-1], SUCCESS_BAND_LO, " best published set SC4/SC4-Q4  5.50", va="bottom", ha="right", fontsize=8, color="#166534")
        ax1.text(iters[-1], SUCCESS_BAND_HI, " Martini 2.1-E 7.24", va="top", ha="right", fontsize=8, color="#166534")
    else:
        target = cfg.get("reference")
        ec = cfg.get("external_context", {})
        if target is not None:
            w_target = onp.asarray(target["w_target"])
            target_depth = float(onp.max(-w_target))
            ax1.axhline(target_depth, color="#16a34a", linestyle="--", linewidth=1.2,
                        label=f"target depth {target_depth:.2f}")
        if "gmx_wham_depth_kJ" in ec:
            wham_depth = float(ec["gmx_wham_depth_kJ"])
            wham_err = float(ec.get("gmx_wham_err_kJ", 0.0))
            ax1.axhspan(wham_depth - wham_err, wham_depth + wham_err, color="#e0e7ff", alpha=0.6, zorder=0)
            ax1.axhline(wham_depth, color="#4338ca", linestyle=":", linewidth=1.1,
                        label=f"gmx-wham cross-check {wham_depth:.2f}+-{wham_err:.2f} @ {ec.get('gmx_wham_pos_nm', '?')} nm")
        ax1.legend(frameon=False, fontsize=7, loc="best")
    ax1.plot(iters, depths, marker="o", markersize=4, color="tab:blue", label="depth")
    ax1.set_ylabel("well depth (kJ/mol)")
    ax1.set_title(f"{system} PMF well depth vs iteration")

    if position:
        pos_iters = sorted(position.keys())
        positions = [position[i] for i in pos_iters]
        ax2.plot(pos_iters, positions, marker="o", markersize=4, color="tab:purple")
        ax2.set_title("Well position (honesty note: +-0.1 nm, plan SS3.4/SS4.3)")
    ax2.set_xlabel("iteration")
    ax2.set_ylabel("r* (nm)")
    fig.tight_layout()
    fig.savefig(overview_dir / f"pmf_depth_band_{system}.png", dpi=180)
    plt.close(fig)


def plot_nb_params(overview_dir, log):
    """The primary parameter figure, ⚑ 2026-08-10 user request: match the old
    forks' style exactly (FF_self_assembly/analyses/plot_opt_ff_analyses.sh,
    the block that writes nb_params.png) so the two forks' figures sit side
    by side. Four lines here instead of three; a frozen group renders as a
    flat line at 1.0, which is itself a check that freezing works. GLOBAL:
    there is exactly one trainable parameter set, shared by every system.

    --group-scheme split (2026-08-16, plan SS15.6): draws whichever
    GROUP_ORDER is active (5 lumped or 9 split lines) -- module-level
    GROUP_ORDER/GROUP_LABELS/GROUP_COLORS/GROUP_LINESTYLES are already set
    by configure_group_display() before this runs.
    """
    scales = log["group_scales"]
    if not scales:
        return
    iters = sorted(scales.keys())

    fig, ax = plt.subplots(figsize=(9.6, 5.4))
    for group_name in GROUP_ORDER:
        values = [scales[i].get(group_name, float("nan")) for i in iters]
        ax.plot(
            iters, values,
            linewidth=1.8, color=GROUP_COLORS[group_name], linestyle=GROUP_LINESTYLES.get(group_name, "-"),
            label=GROUP_LABELS[group_name], marker="o", markersize=2.5,
        )
    ax.axhline(1.0, color="#94a3b8", linestyle=":", linewidth=1.1, label="scale = 1.0 (Martini 3 base)")
    ax.set_xlabel("Iteration")
    ax.set_ylabel("LJ ε scale factor  (relative to Martini 3 base)")
    title = "Non-bonded LJ ε group scales over iterations\n(>1 = stronger interaction, <1 = weaker)"
    if ACTIVE_SCHEME == "split":
        title += "\nS_ring = Small ring bead (SC4, attached to backbone); T_ring = Tiny ring beads (TC5, outer); dashed = T_ half"
    ax.set_title(title)
    ax.legend(frameon=False, fontsize=8 if ACTIVE_SCHEME == "split" else 10)
    fig.tight_layout()
    fig.savefig(overview_dir / "nb_params.png", dpi=220)
    plt.close(fig)


def plot_nb_params_table(overview_dir, log, params, run_dir):
    """nb_params_table_final.{csv,png} (2026-08-20 extension, task section
    5.3) -- the FINAL sigma/epsilon table (stock Martini 3, this run's own
    optimized set, Martini 2.1-E) for every nonbonded term this run
    trained, sitting next to plot_nb_params's own MULTIPLIER TRAJECTORY
    figure above. Delegates entirely to analyses/nb_params_table.py, which
    already re-reads log/group_scales.txt and log/params.txt itself (a
    self-contained, independently-testable module, not fed through the
    `log`/`params` dicts this function receives) -- see that file's own
    module docstring for the full design.

    Reads only text files (group_scales.txt, params.txt, two shipped .itp
    files) -- no new GROMACS call, no MDAnalysis -- so unlike the
    contact-share ref_traj path this needs no gating and is safe to call on
    every per-iteration hook (task section 5.4's own instruction).
    force=True: the run's own group_scales.txt grows every iteration, so a
    cache keyed on "the output file already exists" would freeze this
    table at its iteration-0 content forever.
    """
    try:
        import nb_params_table as nbt
    except ImportError as exc:
        print(f"WARNING: nb_params_table.py could not be imported ({exc}) -- skipping its table")
        return
    try:
        nbt.generate_run_outputs(run_dir, overview_dir=overview_dir, force=True)
    except Exception as exc:
        print(f"WARNING: nb_params_table.py failed for {run_dir} ({exc}) -- skipping its table")


def plot_residual_profile(overview_dir, system, temp, cfg, curve_blocks):
    target = cfg.get("reference")
    if target is None:
        return
    curve = select_system(curve_blocks, system, temp)
    if not curve:
        return
    r_fit = onp.asarray(target["r_fit"])
    w_target = onp.asarray(target["w_target"])
    tol = onp.asarray(target["tolerance_kJ"])

    iters = sorted(curve.keys())
    shown = iters if len(iters) <= 4 else [iters[0], iters[len(iters) // 2], iters[-1]]

    fig, ax = plt.subplots(figsize=(8.4, 4.8))
    ax.axhspan(-1.0, 1.0, color="#e2e8f0", alpha=0.6, label="+-1 (within tolerance)")
    ax.axhline(0.0, color="gray", linewidth=0.6)
    cmap = plt.get_cmap("plasma")
    for i, iter_idx in enumerate(shown):
        w_theta = onp.asarray(curve[iter_idx])
        assert len(w_theta) == len(r_fit), (
            f"{system}/{temp}K iter {iter_idx}: curve has {len(w_theta)} points, target grid has {len(r_fit)}"
        )
        resid = (w_theta - w_target) / tol
        color = cmap(i / max(len(shown) - 1, 1))
        ax.plot(r_fit, resid, marker=".", color=color, linewidth=1.6, label=f"iter {iter_idx}")
    ax.set_xlabel("r (nm)")
    ax.set_ylabel("(w_theta - w_target) / s(r)")
    ax.set_title(f"{system}: per-grid-point residual, in units of tolerance")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(overview_dir / f"residual_profile_{system}.png", dpi=180)
    plt.close(fig)


# ----------------------------------------------------------------------
# Tier B
# ----------------------------------------------------------------------

def plot_loss_components(overview_dir, log, pairs):
    """Total loss + one pmf_loss line PER SYSTEM + drift, plus a second panel
    showing each system's SHARE of the summed pmf_loss (Phase 8 was 94%
    FF80mer, 6% FFdimer at iter 199 -- the larger-residual profile dominates
    an equal-weight sum; this panel is how that becomes visible instead of
    hiding inside a single blended line, code_changes.md 2026-08-12)."""
    loss = log["loss"]
    if not loss:
        return
    drift = log["drift_loss"]
    xs = list(range(len(loss)))

    per_system_pmf = {}
    for system, temp in pairs:
        per_system_pmf[(system, temp)] = pmf_loss_series(log["all_losses"], system, temp)

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8.0, 7.6), sharex=True)
    ax1.plot(xs, loss, marker="o", markersize=4, linewidth=1.8, color="tab:blue", label="total loss")
    cmap = plt.get_cmap("tab10")
    for idx, (system, temp) in enumerate(pairs):
        series = per_system_pmf[(system, temp)]
        ax1.plot(xs[:len(series)], series, marker="o", markersize=3, linewidth=1.2,
                  linestyle="--", color=cmap(idx), label=f"{system} pmf_loss")
    if drift:
        ax1.plot(xs[:len(drift)], drift, marker="o", markersize=3, linewidth=1.2,
                  linestyle="--", color="tab:green", label="drift term")
    ax1.set_ylabel("loss")
    ax1.set_title("Loss components over iterations")
    ax1.legend(frameon=False, fontsize=8)

    if len(pairs) > 1:
        totals = []
        for i in xs:
            total = sum((per_system_pmf[key][i] or 0.0) for key in pairs if i < len(per_system_pmf[key]))
            totals.append(total)
        for idx, (system, temp) in enumerate(pairs):
            series = per_system_pmf[(system, temp)]
            shares = [
                (series[i] / totals[i]) if i < len(series) and series[i] is not None and totals[i] else float("nan")
                for i in xs
            ]
            ax2.plot(xs, shares, marker="o", markersize=3, linewidth=1.4, color=cmap(idx), label=system)
        ax2.axhline(0.5, color="gray", linestyle=":", linewidth=0.8)
        ax2.set_ylim(0, 1)
        ax2.set_ylabel("share of summed pmf_loss")
        ax2.set_title("Which system's residual is driving the gradient")
        ax2.legend(frameon=False, fontsize=8)
    elif drift:
        # Single-system runs have nothing to put in the "which system
        # dominates" panel above (that question needs >1 system), and it was
        # being left completely blank -- confusing, and it was hiding the one
        # thing worth showing here: the drift term IS moving, it is just 2-3
        # orders of magnitude smaller than pmf_loss on ax1's shared axis
        # (added 2026-08-14, user question: "drift is almost 0 in every run").
        ax2.plot(xs[:len(drift)], drift, marker="o", markersize=3, linewidth=1.4, color="tab:green")
        ax2.set_ylabel("drift term  (Sum_g lambda_g * log(s_g)^2)")
        ax2.set_title("Drift term, zoomed to its own scale (same data as the green line above)")
    ax2.set_xlabel("iteration")
    fig.tight_layout()
    fig.savefig(overview_dir / "loss_components.png", dpi=180)
    plt.close(fig)


def _neff_matrix(n_eff_series, n_ref_states):
    window_names = sorted(
        {name for entry in n_eff_series if entry for name in entry.keys()},
        key=window_name_to_r0,
    )
    matrix = onp.full((len(n_eff_series), len(window_names)), onp.nan)
    for i, entry in enumerate(n_eff_series):
        if not entry:
            continue
        for j, name in enumerate(window_names):
            if name in entry:
                matrix[i, j] = entry[name] / n_ref_states
    return matrix, window_names


def plot_neff_per_window_impl(overview_dir, system, temp, n_effs_list, n_ref_states, min_neff_factor):
    n_eff_series = system_series(n_effs_list, system, temp)
    if not any(v is not None for v in n_eff_series) or not n_ref_states:
        return
    matrix, window_names = _neff_matrix(n_eff_series, n_ref_states)

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9.6, 7.2), gridspec_kw={"height_ratios": [3, 1]})
    im = ax1.imshow(matrix, aspect="auto", cmap="RdYlGn", vmin=0.0, vmax=1.0, origin="lower")
    ax1.set_xlabel("window (ascending r0)")
    ax1.set_ylabel("iteration")
    ax1.set_title(f"{system}: N_eff / N per window (resample threshold = {min_neff_factor:.2f})")
    fig.colorbar(im, ax=ax1, label="N_eff / N")

    xs = list(range(len(n_eff_series)))
    mins = onp.nanmin(matrix, axis=1)
    meds = onp.nanmedian(matrix, axis=1)
    maxs = onp.nanmax(matrix, axis=1)
    ax2.fill_between(xs, mins, maxs, color="#93c5fd", alpha=0.5, label="min-max")
    ax2.plot(xs, meds, marker="o", markersize=3, color="tab:blue", label="median")
    ax2.axhline(min_neff_factor, color="tab:red", linestyle="--", linewidth=1.2, label="resample threshold")
    ax2.set_xlabel("iteration")
    ax2.set_ylabel("N_eff / N")
    ax2.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(overview_dir / f"neff_per_window_{system}.png", dpi=180)
    plt.close(fig)


def target_force_curve(reference, gen_temp=303.0, jacobian="radial"):
    """The target's free-energy GRADIENT dA_target/dr, on the target's own
    r_fit grid -- the quantity the raw per-window signal k(r0-<r>) actually is.

    ⚠️ Sign/Jacobian convention, fixed 2026-08-14. This used to return
    `-dw_target/dr` (the thermodynamic force), which is the NEGATIVE of what
    the run's own curve on this figure plots, so the two were drawn mirrored
    about zero and the wall region looked like a catastrophic mismatch when it
    was in fact the best-fit part of the curve. Two corrections:

      1. Sign. Balancing the umbrella spring against the free-energy gradient
         gives k(r0 - <r>) = +dA/dr at r = <r>, not -dA/dr. This is exactly
         `observables/pmf.py::local_mean_force` evaluated at grid == mu.
      2. Jacobian. The run's raw signal is dA/dr, but the stored target is
         w = A + 2 kT ln r (`observables/pmf.py::jacobian_term`), so the
         matching target quantity is dw/dr - 2 kT / r -- worth 5.0/r
         kJ/mol/nm at 303 K, i.e. +11 at r=0.45 nm, not negligible.

    Measured effect on dimer-2p-200iter-adagrad (formerly phase6-dimer-2p-200iter), iter 199, over the fit range:
    rms(run - this curve) = 6.6 kJ/mol/nm; rms against the old -dw/dr curve was
    23.2. Same fix moves FF80mer's three innermost in-range windows from an
    apparent 46-78 kJ/mol/nm mismatch to 2-4.
    """
    if reference is None:
        return None, None
    r_fit = onp.asarray(reference["r_fit"], dtype=float)
    w_target = onp.asarray(reference["w_target"], dtype=float)
    if len(r_fit) < 2:
        return None, None
    dwdr = onp.gradient(w_target, r_fit)
    if jacobian == "none":
        return r_fit, dwdr
    kT = float(gen_temp) * 0.0083144621
    return r_fit, dwdr - 2.0 * kT / r_fit


def plot_mean_force(overview_dir, system, temp, cfg, means_blocks, vars_blocks=None,
                    n_ref_states=None, gen_temp=303.0):
    means = select_system(means_blocks, system, temp)
    if not means:
        return
    latest_iter = max(means.keys())
    mu = onp.asarray(means[latest_iter])
    r0 = cfg["window_r0"]
    assert len(mu) == len(r0), f"{system}: window_means has {len(mu)} entries, YAML window_centres has {len(r0)}"
    k_umb = cfg["umbrella_k"]
    force = k_umb * (r0 - mu)

    # Per-window statistical error, so the eye can tell a real residual from the
    # resample-to-resample wobble. Measured on dimer-2p-200iter-adagrad (formerly phase6-dimer-2p-200iter): the wobble
    # across 25 resamples is 2.4 kJ/mol/nm at EVERY window, both sides of the
    # well -- it only looks smaller at short r because the signal there is 10x
    # taller. Without this band the flat part of the curve reads as "noisy" and
    # the steep part as "frozen", when neither is true.
    force_se = None
    if vars_blocks is not None and n_ref_states:
        variances = select_system(vars_blocks, system, temp)
        if latest_iter in variances:
            var = onp.asarray(variances[latest_iter])[:len(r0)]
            force_se = k_umb * onp.sqrt(var / float(n_ref_states))

    fig, ax = plt.subplots(figsize=(7.6, 4.6))
    ax.axhline(0.0, color="gray", linewidth=0.6)
    # Shade the fit range. Windows outside it (the dimer's 0.30/0.35/0.40 and
    # 1.50-1.80 nm) are simulated to anchor the integration and the plateau
    # reference, but carry NO residual -- they are not being optimized at all,
    # and unshaded they dominate this figure's y-range.
    ax.axvspan(cfg["fit_lo"], cfg["fit_hi"], color="#eef2ff", zorder=0, label="fit range")
    r_fit, target_force = target_force_curve(cfg.get("reference"), gen_temp,
                                             cfg.get("jacobian", "radial"))
    if r_fit is not None:
        ax.plot(r_fit, target_force, color="#16a34a", linestyle="--", linewidth=1.4,
                label="target: d(A_target)/dr = d(w_target)/dr - 2kT/r (fit range only)")
    if force_se is not None:
        ax.errorbar(r0, force, yerr=force_se, fmt="o-", markersize=4, linewidth=1.2, capsize=2,
                    color="tab:blue", label=f"this run, iter {latest_iter}")
    else:
        ax.plot(r0, force, marker="o", markersize=4, color="tab:blue", label=f"this run, iter {latest_iter}")
    ax.set_xlabel("r0 (nm)")
    ax.set_ylabel("dA/dr = k (r0 - <r>) (kJ/mol/nm)")
    ax.set_title(f"{system}: raw per-window free-energy gradient (pre-integration signal)")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(overview_dir / f"mean_force_{system}.png", dpi=180)
    plt.close(fig)


def plot_window_quality(overview_dir, system, temp, cfg, means_blocks, vars_blocks, gen_temp):
    """window_quality_{system}.png -- a quality check on the umbrella-sampling
    windows behind this system's free-energy curve, not a check on the curve
    itself. Left panel: each window's actual sampled spread against the
    spread its own harmonic bias strength predicts (sqrt(kT/k)) -- a window
    sampling much narrower than predicted may be trapped, and one sampling
    much wider may have too weak a bias to hold it near its target. Right
    panel: each window's mean sampled separation with its spread as an error
    bar, to check that neighbouring windows overlap enough along the
    reaction coordinate for the weighted histogram analysis method (WHAM) to
    stitch them into one continuous curve. Both panels read only the most
    recently completed iteration -- this is a per-run sampling diagnostic,
    not a trend over iterations."""
    means = select_system(means_blocks, system, temp)
    variances = select_system(vars_blocks, system, temp)
    if not means or not variances:
        return
    latest_iter = max(means.keys())
    if latest_iter not in variances:
        return
    mu = onp.asarray(means[latest_iter])
    var = onp.asarray(variances[latest_iter])
    r0 = cfg["window_r0"]
    n = min(len(mu), len(var), len(r0))
    kT = gen_temp * 0.0083144621
    # PER-SYSTEM umbrella_k (Phase 8's own bug: FF80mer's k=600 windows were
    # compared against the dimer's sqrt(kT/k=1000)=0.050 nm reference line
    # instead of its own sqrt(kT/600)=0.0648 nm).
    k_umb = cfg["umbrella_k"]
    ref_width = (kT / k_umb) ** 0.5

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 6.6))
    ax1.plot(r0[:n], onp.sqrt(var[:n]), marker="o", markersize=4, color="tab:blue")
    ax1.axhline(ref_width, color="tab:red", linestyle="--", linewidth=1.2,
                label=f"sqrt(kT/k) = {ref_width:.4f} nm (k={k_umb:.0f})")
    ax1.set_xlabel("window target separation r0 (nm)")
    ax1.set_ylabel("sampled spread, sqrt(var) (nm)")
    ax1.set_title(f"{system}: window width, iter {latest_iter}")
    ax1.legend(frameon=False, fontsize=8)

    ax2.errorbar(range(n), mu[:n], yerr=onp.sqrt(var[:n]), fmt=".", capsize=2, color="tab:purple")
    ax2.set_xlabel("window index")
    ax2.set_ylabel("sampled separation r (nm), mean +- sqrt(var)")
    ax2.set_title(f"{system}: window overlap, iter {latest_iter}")

    caption = (
        f"This is a quality check on the umbrella-sampling windows behind the {system} free-energy "
        f"curve. It uses only the most recently completed iteration, iteration {latest_iter}. "
        "Left: each window's actual sampled spread, compared to the spread predicted by its own "
        "harmonic bias strength (the dashed line). A spread far below the dashed line can mean the "
        "window is trapped. A spread far above it can mean the bias is too weak to hold the window "
        "near its target separation. Right: each window's mean sampled separation r, with its "
        "spread shown as an error bar. Neighbouring windows need to overlap along r for the weighted "
        "histogram analysis method (WHAM) to reconstruct one continuous free-energy curve from them."
    )
    fig.text(0.5, 0.02, caption, ha="center", va="bottom", fontsize=8, wrap=True)
    fig.tight_layout(rect=[0, 0.20, 1, 1])
    fig.savefig(overview_dir / f"window_quality_{system}.png", dpi=180)
    plt.close(fig)


def plot_gradients(overview_dir, log, params):
    """GLOBAL: post-freeze gradient per group. There is one shared trainable
    parameter set, so this is not a per-system quantity even with 2
    systems in the loss (each system's own contribution is already summed
    inside loss_fn before value_and_grad differentiates it)."""
    grads = log["grads"]
    if not grads:
        return
    mask = trainable_mask_from_params(params)
    xs = list(range(len(grads)))
    series = {g: [] for g in GROUP_ORDER}
    for entry in grads:
        try:
            raw = entry["lj_groups"]["log_scales"]
        except (KeyError, TypeError):
            raw = [float("nan")] * len(GROUP_ORDER)
        for idx, group_name in enumerate(GROUP_ORDER):
            value = raw[idx] if idx < len(raw) else float("nan")
            series[group_name].append(value if mask.get(group_name, True) else 0.0)

    fig, ax = plt.subplots(figsize=(8.4, 4.8) if ACTIVE_SCHEME == "split" else (7.6, 4.8))
    for group_name in GROUP_ORDER:
        ax.plot(xs, series[group_name], marker="o", markersize=3, linewidth=1.4,
                color=GROUP_COLORS[group_name], linestyle=GROUP_LINESTYLES.get(group_name, "-"),
                label=GROUP_LABELS[group_name])
    ax.axhline(0.0, color="gray", linewidth=0.6)
    ax.set_xlabel("iteration")
    ax.set_ylabel("d(loss) / d(log_scale)")
    ax.set_title("Post-freeze gradient per group (frozen groups pinned to 0)")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(overview_dir / "gradients.png", dpi=180)
    plt.close(fig)


# ----------------------------------------------------------------------
# Update-rule weighting (important.md Q88, reports/parameter_weighting.pdf).
# Does the LOSS or the UPDATE RULE decide how far each group moves?
# ----------------------------------------------------------------------

# optax's own defaults, transcribed rather than imported. An independent
# transcription is the stronger check: replaying through optax itself would
# only confirm optax against optax, whereas this confirms the run against the
# formula the write-up actually states.
ADAGRAD_INITIAL_ACCUMULATOR = 0.1
ADAGRAD_EPS = 1e-7
REPLAYABLE_OPTIMIZERS = ("adagrad", "sgd")


def replay_update_rule(gradients, learning_rate, start, mask, optimizer_type, lo, hi):
    """The optimizer's own parameter trajectory, recomputed from its logged
    gradients in plain numpy.

    Three details must match opt_wet_m3.run() or the comparison tests nothing.
    grads.txt is written BEFORE --freeze-groups zeroes the frozen columns, so
    the mask is applied here too. A run may start from multipliers other than
    1.0 (the `2ndstart` runs), so the trajectory starts at that run's own
    iteration-0 scales. And the optimizer projects onto [scale_lo, scale_hi]
    after every step, so this does too.

    Returns None for any rule not transcribed here -- the figure then says so
    rather than drawing a wrong line.
    """
    if optimizer_type not in REPLAYABLE_OPTIMIZERS:
        return None
    accumulator = onp.full(gradients.shape[1], ADAGRAD_INITIAL_ACCUMULATOR)
    theta = onp.array(start, dtype=float)
    trajectory = [theta.copy()]
    for gradient in gradients:
        gradient = gradient * mask
        if optimizer_type == "adagrad":
            accumulator = accumulator + gradient * gradient
            theta = theta - learning_rate * gradient / onp.sqrt(accumulator + ADAGRAD_EPS)
        else:  # sgd
            theta = theta - learning_rate * gradient
        theta = onp.clip(theta, lo, hi)
        trajectory.append(theta.copy())
    return onp.array(trajectory)


def update_rule_weighting_series(log, params):
    """Everything the figure and the CSV need, or None if this run has too
    few iterations to say anything (a smoke test, a 1-iteration diagnostic)."""
    grads = log.get("grads") or []
    scales = log.get("group_scales") or {}
    if len(grads) < 2 or len(scales) < 3:
        return None

    iterations = sorted(scales)

    # A run started before a group existed logs only the groups it had --
    # phase6/6b/6c predate backbone_backbone, so their group_scales.txt has
    # four keys against today's five. grads.txt's columns are written in
    # GROUP_ORDER, so the two only line up if the run's own group set is a
    # PREFIX of the current one, which is what appending a group produces.
    # Anything else means the column-to-name mapping is not established, and
    # a wrong mapping would silently pair one group's gradient with another
    # group's step -- so skip rather than guess.
    logged_groups = set(scales[iterations[0]])
    active = [g for g in GROUP_ORDER if g in logged_groups]
    try:
        first_gradient = grads[0]["lj_groups"]["log_scales"]
    except (KeyError, TypeError, IndexError):
        return None
    n_columns = len(first_gradient)
    if len(active) != n_columns or active != list(GROUP_ORDER[:len(active)]):
        print(f"NOTE: skipping update_rule_weighting -- this run logs "
              f"{sorted(logged_groups)} against {n_columns} gradient column(s), which does not "
              f"line up with the active GROUP_ORDER {list(GROUP_ORDER)}")
        return None

    scale_matrix = onp.array([[scales[i].get(g, float("nan")) for g in active]
                              for i in iterations], dtype=float)
    if not onp.isfinite(scale_matrix).all():
        return None
    log_scales = onp.log(scale_matrix)
    steps = onp.diff(log_scales, axis=0)

    gradient_matrix = []
    for entry in grads:
        try:
            raw = entry["lj_groups"]["log_scales"]
        except (KeyError, TypeError):
            raw = [float("nan")] * len(active)
        gradient_matrix.append([raw[j] if j < len(raw) else float("nan")
                                for j in range(len(active))])
    gradient_matrix = onp.array(gradient_matrix, dtype=float)

    n = min(len(gradient_matrix), len(steps))
    if n < 2:
        return None
    gradient_matrix = gradient_matrix[:n]
    steps = steps[:n]

    mask_by_group = trainable_mask_from_params(params)
    mask = onp.array([1.0 if mask_by_group.get(g, True) else 0.0 for g in active])
    trained = [j for j in range(len(active))
               if mask[j] > 0 and not onp.allclose(steps[:, j], 0.0)]
    if len(trained) < 2:
        return None

    learning_rate = float(params.get("lr", "nan"))
    optimizer_type = params.get("optimizer_type", "adagrad")
    lo = onp.log(float(params.get("scale_lo", 0.70)))
    hi = onp.log(float(params.get("scale_hi", 1.60)))
    replay = replay_update_rule(gradient_matrix, learning_rate, log_scales[0],
                                mask, optimizer_type, lo, hi)
    replay_error = None
    if replay is not None:
        overlap = min(len(replay), len(log_scales))
        replay_error = float(onp.max(onp.abs(replay[:overlap, trained]
                                             - log_scales[:overlap, trained])))

    mean_gradient = onp.abs(gradient_matrix).mean(axis=0)
    mean_step = onp.abs(steps).mean(axis=0)
    return {
        "groups": active,
        "iterations": onp.asarray(iterations, dtype=int),
        "log_scales": log_scales,
        "steps": steps,
        "gradients": gradient_matrix,
        "trained": trained,
        "mean_gradient": mean_gradient,
        "mean_step": mean_step,
        "total_move": log_scales[-1] - log_scales[0],
        "learning_rate": learning_rate,
        "optimizer_type": optimizer_type,
        "replay": replay,
        "replay_error": replay_error,
        "gradient_spread": float(mean_gradient[trained].max() / max(mean_gradient[trained].min(), 1e-30)),
        "step_spread": float(mean_step[trained].max() / max(mean_step[trained].min(), 1e-30)),
        "correlation": float(onp.corrcoef(mean_gradient[trained], mean_step[trained])[0, 1])
        if len(trained) > 2 else float("nan"),
    }


def write_update_rule_weighting_csv(overview_dir, data):
    """One row per trained group, so the numbers behind the figure are
    readable without re-running anything."""
    out_path = overview_dir / "update_rule_weighting.csv"
    with out_path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["group", "trained", "mean_abs_gradient", "mean_abs_step_log",
                         "mean_abs_step_over_lr", "total_move_log", "final_multiplier"])
        for j, group_name in enumerate(data["groups"]):
            writer.writerow([
                group_name,
                "yes" if j in data["trained"] else "no",
                f"{data['mean_gradient'][j]:.6f}",
                f"{data['mean_step'][j]:.8f}",
                f"{data['mean_step'][j] / data['learning_rate']:.6f}"
                if data["learning_rate"] == data["learning_rate"] else "",
                f"{data['total_move'][j]:.6f}",
                f"{onp.exp(data['log_scales'][-1, j]):.6f}",
            ])
        writer.writerow([])
        writer.writerow(["optimizer_type", data["optimizer_type"]])
        writer.writerow(["learning_rate", data["learning_rate"]])
        writer.writerow(["gradient_spread_max_over_min", f"{data['gradient_spread']:.4f}"])
        writer.writerow(["step_spread_max_over_min", f"{data['step_spread']:.4f}"])
        writer.writerow(["corr_mean_gradient_mean_step", f"{data['correlation']:.4f}"])
        writer.writerow(["replay_max_abs_difference_log",
                         "" if data["replay_error"] is None else f"{data['replay_error']:.3e}"])
    return out_path


def plot_update_rule_weighting(overview_dir, log, params):
    """GLOBAL, four panels (important.md Q88):

    (a) how sensitive the loss is to each group -- mean |dL/dlog s_g|;
    (b) how far each group actually moved -- mean |dlog s_g| per iteration,
        against the learning rate, which is the ceiling every per-coordinate
        rule saturates at;
    (c) the same per-iteration, so a lockstep is visible over time rather
        than only in the average;
    (d) the run's own parameters recomputed from its own logged gradients,
        which is what makes (b) attributable to the update rule and not to
        the loss, the drift prior or the starting point.

    Reads only log/grads.txt, log/group_scales.txt and log/params.txt.
    """
    data = update_rule_weighting_series(log, params)
    if data is None:
        return
    trained = data["trained"]
    learning_rate = data["learning_rate"]
    names = [data["groups"][j] for j in trained]
    labels = [GROUP_LABELS[g] for g in names]
    colors = [GROUP_COLORS[g] for g in names]
    y = onp.arange(len(trained))

    fig, axes = plt.subplots(2, 2, figsize=(13.0, 9.2))

    ax = axes[0][0]
    ax.barh(y, data["mean_gradient"][trained], color=colors, height=0.66)
    ax.set_xscale("log")
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=8)
    ax.invert_yaxis()
    ax.set_ylim(len(trained) - 0.4, -1.1)  # same padding as panel (b), so the two line up
    ax.set_xlabel("mean |d(loss) / d(log_scale)| over the run")
    ax.set_title(f"(a) how sensitive the loss is to each group\n"
                 f"largest / smallest = {data['gradient_spread']:.2f}x", fontsize=10)

    ax = axes[0][1]
    ax.barh(y, data["mean_step"][trained], color=colors, height=0.66)
    if learning_rate == learning_rate:
        ax.axvline(learning_rate, color="gray", linestyle="--", linewidth=1.1)
        ax.text(learning_rate * 0.97, -0.6, f"the learning rate, {learning_rate:g}",
                fontsize=7.5, color="gray", va="bottom", ha="right")
        ax.set_xlim(0, max(learning_rate * 1.25, float(data["mean_step"][trained].max()) * 1.15))
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=8)
    ax.invert_yaxis()
    # after invert_yaxis, or it flips this back: same top-to-bottom group order
    # as panel (a), plus a strip at the bottom for the learning-rate label.
    ax.set_ylim(len(trained) - 0.4, -1.1)
    ax.set_xlabel("mean |step in log_scale| per iteration")
    ax.set_title(f"(b) how far each group actually moved\n"
                 f"largest / smallest = {data['step_spread']:.2f}x"
                 + (f", correlation with (a) {data['correlation']:+.2f}"
                    if data["correlation"] == data["correlation"] else ""), fontsize=10)

    ax = axes[1][0]
    xs = list(range(1, len(data["steps"]) + 1))
    highest = 0.0
    for j in trained:
        group_name = data["groups"][j]
        series = onp.abs(data["steps"][:, j])
        if learning_rate == learning_rate and learning_rate > 0:
            series = series / learning_rate
        highest = max(highest, float(onp.nanmax(series)) if series.size else 0.0)
        ax.plot(xs, series, linewidth=1.3, color=GROUP_COLORS[group_name],
                linestyle=GROUP_LINESTYLES.get(group_name, "-"), label=GROUP_LABELS[group_name])
    ax.axhline(1.0, color="gray", linestyle="--", linewidth=0.9)
    ax.text(xs[-1], 1.02, "the learning rate", fontsize=7.5, color="gray", ha="right", va="bottom")
    ax.set_xlabel("iteration")
    ax.set_ylabel("|step| as a fraction of the learning rate")
    ax.set_ylim(bottom=0)
    ax.set_title("(c) the same, iteration by iteration", fontsize=10)
    # A per-coordinate rule cannot exceed 1 here, but a magnitude-preserving one
    # (sgd) can and does, so the ceiling has to follow the data or those groups
    # vanish off the top of the panel.
    ax.set_ylim(0, max(1.16, highest * 1.08))
    ax.legend(frameon=False, fontsize=6.6, ncol=3, loc="upper center",
              bbox_to_anchor=(0.5, -0.16), handlelength=1.7, columnspacing=1.2)

    ax = axes[1][1]
    if data["replay"] is not None:
        overlap = min(len(data["replay"]), len(data["log_scales"]))
        replay_x = list(range(overlap))
        for j in trained:
            group_name = data["groups"][j]
            ax.plot(replay_x, data["log_scales"][:overlap, j], linewidth=2.6, alpha=0.35,
                    color=GROUP_COLORS[group_name])
            ax.plot(replay_x, data["replay"][:overlap, j], linewidth=1.0, linestyle=":",
                    color=GROUP_COLORS[group_name])
        ax.set_xlabel("iteration")
        ax.set_ylabel("log_scale")
        ax.set_title("(d) the run recomputed from its own logged gradients", fontsize=10)
        ax.text(0.02, 0.03,
                f"thick = what the run logged\n"
                f"dotted = {data['optimizer_type']} replayed in plain numpy\n"
                f"worst disagreement {data['replay_error']:.1e} in log_scale",
                transform=ax.transAxes, fontsize=7.6, color="#333333", va="bottom")
    else:
        ax.axis("off")
        ax.text(0.5, 0.5, f"(d) replay not available\n\nno plain-numpy transcription of "
                          f"'{data['optimizer_type']}' in this script\n(adagrad and sgd are "
                          f"transcribed;\nsee replay_update_rule)",
                ha="center", va="center", fontsize=9.5, color="gray", transform=ax.transAxes)

    fig.suptitle("Does the loss or the update rule decide how far each group moves? "
                 "(important.md Q88)", fontsize=11)
    fig.tight_layout(rect=(0, 0.02, 1, 0.965))
    fig.savefig(overview_dir / "update_rule_weighting.png", dpi=180)
    plt.close(fig)
    write_update_rule_weighting_csv(overview_dir, data)


def plot_contact_share_reference_lines(ax, cfg):
    """Overlay the M2.1-E / stock-Martini-3 contact-share reference numbers
    (external_context.contact_share_m21e/stockm3 -- context only, never a
    residual, see the target YAML's own note) if this system's target YAML
    carries them. The axes plot PERCENT (0-100, section 4); the label shows
    both units so traceability to the recorded fraction survives, e.g.
    "Martini 2.1-E 26.90 % (0.2690)". Returns True if anything was drawn (so
    callers can decide whether a legend is worth showing)."""
    ec = cfg.get("external_context", {}) or {}
    drawn = False
    if "contact_share_m21e" in ec:
        frac = float(ec["contact_share_m21e"])
        ax.axhline(frac * 100, color="#16a34a", linestyle="--",
                   linewidth=1.2, label=f"Martini 2.1-E {frac * 100:.2f} % ({frac:.4f})")
        drawn = True
    if "contact_share_stockm3" in ec:
        frac = float(ec["contact_share_stockm3"])
        ax.axhline(frac * 100, color="#94a3b8", linestyle=":",
                   linewidth=1.2, label=f"stock Martini 3 {frac * 100:.2f} % ({frac:.4f})")
        drawn = True
    return drawn


def plot_contact_share(overview_dir, system, temp, cfg, contact_blocks):
    """The LEGACY pooled sidechain<->backbone contact share (weight 0
    everywhere -- plan SS3.4/SS7.3 item 8), read from log/contact_share.txt
    -- per system, using THAT system's own fit range to decide which windows
    count as "bound" (Phase 8's own bug: pooling FF80mer's w2p70..w5p00
    windows against the dimer's [0.45,1.45] filter kept zero windows, so the
    panel was silently empty). This is the SAME quantity as the
    "sidechain_backbone" rollup of the new six-pair classification
    (contact_share_common.py's ROLLUP_MEMBERS) -- kept reading this log file
    rather than the new one so every number already recorded under this
    filename's old name survives unchanged (2026-08-20 rename, see
    code_changes.md same date). Units: percent (section 4)."""
    contact = select_system(contact_blocks, system, temp)
    fit_lo, fit_hi = cfg["fit_lo"], cfg["fit_hi"]

    fig, ax = plt.subplots(figsize=(8.6, 4.8))
    if contact:
        iters = sorted(contact.keys())
        pooled = []
        for i in iters:
            vals = [v for name, v in contact[i].items() if fit_lo <= window_name_to_r0(name) <= fit_hi]
            pooled.append(100.0 * sum(vals) / len(vals) if vals else float("nan"))
        ax.plot(iters, pooled, marker="o", markersize=4, color="tab:blue", label="this run")
    drawn_ref = plot_contact_share_reference_lines(ax, cfg)
    if drawn_ref:
        ax.legend(frameon=False, fontsize=8)
    ax.set_xlabel("iteration")
    ax.set_ylabel("sidechain<->backbone contact share (%)\n(intermolecular peptide-peptide pairs within 0.65 nm, weight 0)")
    ax.set_title(f"{system}: pooled sidechain<->backbone contact share, windows in [{fit_lo:.2f}, {fit_hi:.2f}] nm")
    fig.tight_layout(rect=[0.02, 0, 1, 1])
    fig.savefig(overview_dir / f"contact_share_sidechain_backbone_{system}.png", dpi=180)
    plt.close(fig)


def b22_from_target(w_target, r_fit, kT, fit_lo, fit_hi):
    """Plain-numpy transcription of observables/pmf.py::b22_from_pmf (this
    script deliberately never imports jax/observables.pmf -- bare-import
    isolation, see find_window_root's docstring), applied to the TARGET
    curve instead of theta's own w(r), so plot_b22 can draw the target's own
    B22 as a reference line."""
    grid = onp.asarray(r_fit, dtype=float)
    w_target = onp.asarray(w_target, dtype=float)
    mask = (grid >= fit_lo) & (grid <= fit_hi)
    g = grid[mask]
    if len(g) < 2:
        return None
    integrand = (onp.exp(-w_target[mask] / kT) - 1.0) * g**2
    trapz = onp.sum(0.5 * (integrand[1:] + integrand[:-1]) * onp.diff(g))
    return -2.0 * onp.pi * trapz


def plot_b22(overview_dir, cfg, b22_blocks, gen_temp=303.0):
    """B22 is DIMER-ONLY -- it is the second virial coefficient of the
    biased pair-distance profile, which is meaningless integrated over the
    80-mer's puller-vs-aggregate separation coordinate (Phase 8's own bug:
    -1000 to -33000 nm^3 numbers came from exactly this). Split off from the
    combined contact_and_b22_FFdimer.png (2026-08-20, request 3/8) so the
    contact-share half can be produced by the shared plot_contact_share
    instead of a dimer-only duplicate of the same pooling logic; this
    function keeps only the B22 half."""
    b22 = select_system(b22_blocks, DIMER_SYSTEM_NAME, "303")
    fit_lo, fit_hi = cfg["fit_lo"], cfg["fit_hi"]

    fig, ax = plt.subplots(figsize=(7.6, 4.6))
    if b22:
        iters = sorted(b22.keys())
        ax.plot(iters, [b22[i] for i in iters], marker="o", markersize=4, color="tab:purple", label="this run")
    ax.axhline(0.0, color="tab:red", linestyle="--", linewidth=1.2, label="B22 = 0 (repulsion <-> attraction)")
    reference = cfg.get("reference")
    if reference is not None:
        kT = float(gen_temp) * 0.0083144621
        target_b22 = b22_from_target(reference["w_target"], reference["r_fit"], kT, fit_lo, fit_hi)
        if target_b22 is not None:
            ax.axhline(target_b22, color="#16a34a", linestyle="--", linewidth=1.2,
                       label=f"target B22 = {target_b22:.1f} nm^3")
    ax.set_xlabel("iteration")
    ax.set_ylabel("second virial coefficient B22 (nm^3)")
    ax.set_title("FFdimer: second virial coefficient of the biased pair-distance profile (weight 0)")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(overview_dir / "b22_FFdimer.png", dpi=180)
    plt.close(fig)


# ----------------------------------------------------------------------
# Per-pair contact-share figures (2026-08-20 extension, request 1/4/8).
# Reads log/contact_share_by_pair.txt when present (opt_wet_m3.py writes it
# every iteration, reweighted -- so this source is DENSE, one point per
# optimizer iteration, not just resample iterations); falls back to
# contact_share_pooled_<System>.csv (contact_share_analysis.py's own output,
# recomputed from trajectories, valid ONLY at resample iterations) when the
# log file does not exist (every run started before this date). Never
# triggers ref_traj recomputation itself -- section 5.4/5.3's ONLY-the-log-path
# rule; the CSV fallback just READS a file another script may have written.
# ----------------------------------------------------------------------

def pooled_series_from_log_by_pair(by_pair_blocks, system, temp, cfg, token):
    """{iteration: pooled_share_fraction} for one fine pair or rollup token,
    pooled (unweighted mean, same as plot_contact_share's own pooling) over
    windows in [fit_lo, fit_hi] -- applied to log/contact_share_by_pair.txt's
    {iteration: {window: {pair: share}}} shape (parse_contact_share's brace
    scanner already handles the extra nesting level correctly -- it matches
    balanced braces generically, not a fixed schema)."""
    per_iter_window_maps = select_system(by_pair_blocks, system, temp)  # {iter: {window: {pair: share}}}
    fit_lo, fit_hi = cfg["fit_lo"], cfg["fit_hi"]
    out = {}
    for iter_idx, window_map in per_iter_window_maps.items():
        vals = [
            csc.get_pair_or_rollup_share(window_map, window_name, token)
            for window_name in window_map
            if fit_lo <= window_name_to_r0(window_name) <= fit_hi
        ]
        if vals:
            out[iter_idx] = sum(vals) / len(vals)
    return out


def per_pair_pooled_series(run_dir, overview_dir, by_pair_blocks, system, temp, cfg, token):
    """Picks the source: log/contact_share_by_pair.txt (dense, every
    iteration) if it has any data for this (system, temp); otherwise
    contact_share_pooled_<System>.csv (sparse, resample iterations only).
    Returns (series, source_description_for_the_caption)."""
    log_series = pooled_series_from_log_by_pair(by_pair_blocks, system, temp, cfg, token)
    if log_series:
        return log_series, "every optimizer iteration (log/contact_share_by_pair.txt, DiffTRe-reweighted)"
    csv_path = overview_dir / f"contact_share_pooled_{system}.csv"
    pooled = csc.load_pooled_csv(csv_path)
    csv_series = pooled.get(token, {})
    return csv_series, "resample iterations only (contact_share_pooled_{}.csv); between resamples the parameters move but these frames do not".format(system)


def plot_per_pair_contact_share_figures(overview_dir, run_dir, system, temp, cfg, log):
    """Writes contact_share_sidechain_sidechain_<System>.png,
    contact_share_all_pairs_<System>.png and the six
    contact_share_<pair>_<System>.png fine-pair figures (section 4.1)."""
    by_pair_blocks = log.get("contact_share_by_pair_blocks", {})

    def finish(fig, ax, out_name, ylabel, title):
        ax.set_xlabel("optimizer iteration")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        fig.tight_layout()
        fig.savefig(overview_dir / out_name, dpi=180)
        plt.close(fig)

    # contact_share_sidechain_sidechain_<System>.png
    series, _ = per_pair_pooled_series(run_dir, overview_dir, by_pair_blocks, system, temp, cfg, "sidechain_sidechain")
    if series:
        iters = sorted(series.keys())
        fig, ax = plt.subplots(figsize=(7.6, 4.6))
        ax.plot(iters, [series[i] * 100 for i in iters], marker="o", markersize=4, color="tab:orange")
        finish(fig, ax, f"contact_share_sidechain_sidechain_{system}.png",
               "sidechain<->sidechain contact share (%)\n(intermolecular peptide-peptide pairs within 0.65 nm)",
               f"{system}: pooled ring/ring contact share ({csc.ROLLUP_WORDS['sidechain_sidechain']})")

    # contact_share_all_pairs_<System>.png
    all_series = {}
    for token in csc.PAIR_TOKENS:
        series, _ = per_pair_pooled_series(run_dir, overview_dir, by_pair_blocks, system, temp, cfg, token)
        if series:
            all_series[token] = series
    if all_series:
        fig, ax = plt.subplots(figsize=(8.6, 5.0))
        for token, series in all_series.items():
            iters = sorted(series.keys())
            ax.plot(iters, [series[i] * 100 for i in iters], marker="o", markersize=3,
                    label=f"{token} ({csc.PAIR_WORDS[token]})", linewidth=1.1)
        ax.set_xlabel("optimizer iteration")
        ax.set_ylabel("contact share (%)\n(intermolecular peptide-peptide pairs within 0.65 nm)")
        ax.set_title(f"{system}: all six bead-pair contact shares, pooled over fit-range windows")
        ax.legend(frameon=False, fontsize=7, loc="center left", bbox_to_anchor=(1.0, 0.5))
        fig.tight_layout()
        fig.savefig(overview_dir / f"contact_share_all_pairs_{system}.png", dpi=180, bbox_inches="tight")
        plt.close(fig)

    # contact_share_<pair>_<System>.png x6
    for token in csc.PAIR_TOKENS:
        series, _ = per_pair_pooled_series(run_dir, overview_dir, by_pair_blocks, system, temp, cfg, token)
        if not series:
            continue
        iters = sorted(series.keys())
        fig, ax = plt.subplots(figsize=(7.6, 4.6))
        ax.plot(iters, [series[i] * 100 for i in iters], marker="o", markersize=4, color="tab:blue")
        finish(fig, ax, f"contact_share_{token}_{system}.png",
               f"{token} contact share (%)\n(intermolecular peptide-peptide pairs within 0.65 nm)",
               f"{system}: pooled {token} contact share ({csc.PAIR_WORDS[token]})")


def pooled_series_from_log_by_pair_counts(by_pair_blocks, system, temp, cfg, token):
    """The count twin of pooled_series_from_log_by_pair. Identical pooling --
    unweighted mean over the fit-range windows -- applied to
    log/contact_count_by_pair.txt. A rollup token sums its members, which is the
    right operation for a count exactly as it is for a share (they share one
    denominator), so csc.get_pair_or_rollup_share is reused verbatim."""
    per_iter_window_maps = select_system(by_pair_blocks, system, temp)
    fit_lo, fit_hi = cfg["fit_lo"], cfg["fit_hi"]
    out = {}
    for iter_idx, window_map in per_iter_window_maps.items():
        vals = [
            csc.get_pair_or_rollup_share(window_map, window_name, token)
            for window_name in window_map
            if fit_lo <= window_name_to_r0(window_name) <= fit_hi
        ]
        if vals:
            out[iter_idx] = sum(vals) / len(vals)
    return out


def plot_per_pair_contact_count_figures(overview_dir, run_dir, system, temp, cfg, log):
    """The COUNT twin of plot_per_pair_contact_share_figures (2026-08-23, at the
    user's request). Same nine figures per system, same pooling, same layout --
    contact_count_* instead of contact_share_*, raw intermolecular pair counts
    per window instead of the fraction of all such pairs.

    These are SEPARATE figures, never extra curves on the share figures: a share
    is dimensionless and a count is not, so they cannot share an axis.

    Source: log/contact_count_by_pair.txt only. There is NO fallback, because a
    share cannot be turned back into a count -- the six shares sum to 1 by
    construction, so the denominator is gone. A run that finished before
    2026-08-23 therefore gets no count figures until its counts are recovered
    from its own stored reference trajectories."""
    blocks = log.get("contact_count_by_pair_blocks", {})
    if not select_system(blocks, system, temp):
        return 0

    def series_for(token):
        return pooled_series_from_log_by_pair_counts(blocks, system, temp, cfg, token)

    written = 0
    axis_label = ("intermolecular pairs within 0.65 nm\n"
                  "(pooled mean per window over the fit range)")

    def finish(fig, ax, out_name, ylabel, title):
        ax.set_xlabel("optimizer iteration")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        fig.tight_layout()
        fig.savefig(overview_dir / out_name, dpi=180)
        plt.close(fig)

    # contact_count_sidechain_sidechain_<System>.png
    series = series_for("sidechain_sidechain")
    if series:
        iters = sorted(series)
        fig, ax = plt.subplots(figsize=(7.6, 4.6))
        ax.plot(iters, [series[i] for i in iters], marker="o", markersize=4, color="tab:orange")
        finish(fig, ax, f"contact_count_sidechain_sidechain_{system}.png",
               f"sidechain<->sidechain contact count\n{axis_label}",
               f"{system}: pooled ring/ring contact count ({csc.ROLLUP_WORDS['sidechain_sidechain']})")
        written += 1

    # contact_count_sidechain_backbone_<System>.png -- the count twin of the
    # legacy pooled SC<->BB figure, which has no count of its own in
    # contact_share.txt and is rebuilt here from its two member pairs.
    series = series_for("sidechain_backbone")
    if series:
        iters = sorted(series)
        fig, ax = plt.subplots(figsize=(7.6, 4.6))
        ax.plot(iters, [series[i] for i in iters], marker="o", markersize=4, color="tab:green")
        finish(fig, ax, f"contact_count_sidechain_backbone_{system}.png",
               f"sidechain<->backbone contact count\n{axis_label}",
               f"{system}: pooled ring/backbone contact count ({csc.ROLLUP_WORDS['sidechain_backbone']})")
        written += 1

    # contact_count_all_pairs_<System>.png
    all_series = {t: series_for(t) for t in csc.PAIR_TOKENS}
    all_series = {t: v for t, v in all_series.items() if v}
    if all_series:
        fig, ax = plt.subplots(figsize=(8.6, 5.0))
        for token, series in all_series.items():
            iters = sorted(series)
            ax.plot(iters, [series[i] for i in iters], marker="o", markersize=3,
                    label=f"{token} ({csc.PAIR_WORDS[token]})", linewidth=1.1)
        ax.set_xlabel("optimizer iteration")
        ax.set_ylabel(f"contact count\n{axis_label}")
        ax.set_title(f"{system}: all six bead-pair contact counts, pooled over fit-range windows")
        ax.legend(frameon=False, fontsize=7, loc="center left", bbox_to_anchor=(1.0, 0.5))
        fig.tight_layout()
        fig.savefig(overview_dir / f"contact_count_all_pairs_{system}.png", dpi=180, bbox_inches="tight")
        plt.close(fig)
        written += 1

    # contact_count_<pair>_<System>.png x6
    for token in csc.PAIR_TOKENS:
        series = series_for(token)
        if not series:
            continue
        iters = sorted(series)
        fig, ax = plt.subplots(figsize=(7.6, 4.6))
        ax.plot(iters, [series[i] for i in iters], marker="o", markersize=4, color="tab:blue")
        finish(fig, ax, f"contact_count_{token}_{system}.png",
               f"{token} contact count\n{axis_label}",
               f"{system}: pooled {token} contact count ({csc.PAIR_WORDS[token]})")
        written += 1
    return written


def plot_wall_time(overview_dir, log):
    """GLOBAL: one optimizer iteration runs every system's windows together
    (get_ref_states loops over all systems before a single GROMACS batch),
    so per-iteration wall time is not separable by system."""
    timing_rows = log["timing_rows"]
    if not timing_rows:
        return

    def f(row, key):
        raw = row.get(key, "")
        try:
            return float(raw)
        except (TypeError, ValueError):
            return 0.0

    xs = [int(row["iteration_index"]) for row in timing_rows]
    resample = [f(row, "resample_wall_seconds") for row in timing_rows]
    gradient = [f(row, "pre_gradient_seconds") + f(row, "post_resample_gradient_seconds") for row in timing_rows]
    analysis = [f(row, "auto_iteration_analysis_seconds") for row in timing_rows]
    other = [
        max(f(row, "iteration_total_seconds") - resample[i] - gradient[i] - analysis[i], 0.0)
        for i, row in enumerate(timing_rows)
    ]

    fig, ax = plt.subplots(figsize=(8.2, 4.8))
    ax.bar(xs, resample, label="resample (MD)", color="tab:orange")
    ax.bar(xs, gradient, bottom=resample, label="gradient", color="tab:green")
    ax.bar(xs, analysis, bottom=[r + g for r, g in zip(resample, gradient)], label="analysis", color="tab:red")
    bottom3 = [r + g + a for r, g, a in zip(resample, gradient, analysis)]
    ax.bar(xs, other, bottom=bottom3, label="other", color="#94a3b8")
    ax.set_xlabel("iteration")
    ax.set_ylabel("wall seconds")
    ax.set_title("Per-iteration wall time, stacked (catches a 4b.1-style regression)")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(overview_dir / "wall_time.png", dpi=180)
    plt.close(fig)


# ----------------------------------------------------------------------
# Tier C -- per-iteration figures (plan SS4b.3 Tier C). One directory per
# REFERENCE iteration (per resample, not per gradient step), written to
# analysis/iterations/iter{N}/. Everything still comes from logs and the small
# per-window pull files GROMACS already writes (md_pullx.xvg) -- never from
# re-reading a trajectory. Every output here is per-system (filename- or
# in-file-section-suffixed with "_<System>"), for the same reason as the
# Tier A/B figures above.
# ----------------------------------------------------------------------

def discover_reference_iterations(run_dir):
    """List reference iterations from ref_traj/ directly, not from
    optimizer_iteration_timing.csv. The CSV row for iteration N cannot be
    finalized until N's own auto_iteration_analysis_seconds is known, which
    requires this very analysis pass to have already returned -- so at the
    moment Tier C is asked to plot a brand-new reference iteration (via
    run_iteration_plotting -> plot_pmf_overview.sh -> this script), the CSV
    on disk never yet has that iteration's row, and the run's own Tier C
    plots lagged one full resample behind (found 2026-08-10, live during
    Phase 6: iter7's own analysis call reported "Tier C for iter0" only).
    ref_traj/{label}/ is written by the resample itself, which necessarily
    completes before analysis is invoked, so it carries no such lag. The
    fork writes labels as f"iter{opt_idx}" (opt_wet_m3.py), so opt_idx is
    recovered directly from the label's numeric suffix -- no CSV needed."""
    ref_traj_dir = run_dir / "ref_traj"
    if not ref_traj_dir.is_dir():
        return []
    labels = [p.name for p in ref_traj_dir.iterdir() if p.is_dir() and re.match(r"iter\d+$", p.name)]
    labels.sort(key=lambda s: int(s[4:]))
    return [(label, int(label[4:])) for label in labels]


def find_window_root(run_dir, reference_label, system):
    """ref_traj/{reference_label}/{system}/{temp_label}/ -- system is now an
    explicit argument (previously guessed as system_dirs[0], which is
    exactly the same "first in glob/iterdir order" trap that made the old
    single-system code read FF80mer under FFdimer's own directory listing
    for Phase 8). Still discovered rather than reconstructed from
    format_temperature_label, since this script does not import
    opt_wet_m3.py (Q32-style bare-import isolation)."""
    system_dir = run_dir / "ref_traj" / reference_label / system
    if not system_dir.is_dir():
        return None
    temp_dirs = sorted(p for p in system_dir.iterdir() if p.is_dir())
    if not temp_dirs:
        return None
    return temp_dirs[0]


def load_xvg_two_column(path):
    """Standard GROMACS xvg: comment/legend lines start with # or @, data
    lines are "time value ...". Returns (times, values) as numpy arrays."""
    if not path.exists():
        return onp.array([]), onp.array([])
    times, values = [], []
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line[0] in "#@":
            continue
        parts = line.split()
        if len(parts) >= 2:
            try:
                times.append(float(parts[0]))
                values.append(float(parts[1]))
            except ValueError:
                continue
    return onp.asarray(times), onp.asarray(values)


def propagated_pmf_se(mu, var, n_eff, centres, grid, k_umb, kT):
    """A diagnostic error band on w(r), built with the SAME per-window
    density weighting umbrella_integration_pmf uses (observables/pmf.py::
    local_mean_force), but propagating each window's force standard error
    k*sqrt(var/n_eff) instead of the force itself -- combined in quadrature
    (independent per-window contributions) and integrated the same way
    (cumulative trapezoid, in quadrature). Not a rigorous error propagation
    through the full nonlinear estimator; a visual diagnostic of where
    sampling is thin."""
    mu = onp.asarray(mu, dtype=float)
    var = onp.asarray(var, dtype=float)
    n_eff = onp.asarray(n_eff, dtype=float)
    centres = onp.asarray(centres, dtype=float)
    grid = onp.asarray(grid, dtype=float)
    var_floor = (0.2 * (kT / k_umb) ** 0.5) ** 2
    var = onp.maximum(var, var_floor)
    dr = grid[None, :] - mu[:, None]
    p = (
        n_eff[:, None] / onp.sqrt(2 * onp.pi * var[:, None])
        * onp.exp(-(dr ** 2) / (2 * var[:, None]))
    )
    omega = p / onp.maximum(p.sum(axis=0, keepdims=True), 1e-300)
    se_force = k_umb * onp.sqrt(var / onp.maximum(n_eff, 1.0))
    dAdr_var = (omega ** 2 * (se_force[:, None] ** 2)).sum(axis=0)
    increments_var = (0.5 * (dAdr_var[1:] + dAdr_var[:-1]) * onp.diff(grid)) ** 2
    cum_var = onp.concatenate([onp.zeros(1), onp.cumsum(increments_var)])
    return onp.sqrt(cum_var)


def write_iter_summary_txt(iter_out_dir, label, opt_idx, system, temp, cfg, log, n_ref_states):
    fit_lo, fit_hi = cfg["fit_lo"], cfg["fit_hi"]

    scales = log["group_scales"].get(opt_idx, {})
    pmf_loss_vals = pmf_loss_series(log["all_losses"], system, temp)
    pmf_loss = pmf_loss_vals[opt_idx] if opt_idx < len(pmf_loss_vals) else None
    neff_series = system_series(log["n_effs"], system, temp)
    neff_map = neff_series[opt_idx] if opt_idx < len(neff_series) else None
    neff_fracs = [v / n_ref_states for v in neff_map.values()] if (neff_map and n_ref_states) else []
    contact_map = select_system(log["contact_share_blocks"], system, temp).get(opt_idx, {})
    pooled_contact = [v for name, v in contact_map.items() if fit_lo <= window_name_to_r0(name) <= fit_hi]
    timing_row = log["timing_by_iter"].get(opt_idx, {})
    depth = select_system(log["pmf_depth_blocks"], system, temp).get(opt_idx)
    position = select_system(log["pmf_position_blocks"], system, temp).get(opt_idx)
    b22 = select_system(log["b22_blocks"], system, temp).get(opt_idx) if system == DIMER_SYSTEM_NAME else "n/a (dimer-only quantity)"

    lines = [
        f"System: {system} @ {temp}K",
        f"Reference iteration: {label} (optimizer iteration index {opt_idx})",
        f"had_resample: {timing_row.get('had_resample', 'n/a')}",
        f"wall_seconds: {timing_row.get('iteration_total_seconds', 'n/a')} (GLOBAL -- shared across all systems this iteration)",
        "",
        "Group scales (GLOBAL -- one trainable set shared by every system):",
    ]
    for group_name in GROUP_ORDER:
        lines.append(f"  {group_name}: {scales.get(group_name, 'n/a')}")
    lines += [
        "",
        f"loss (total, GLOBAL): {log['loss'][opt_idx] if opt_idx < len(log['loss']) else 'n/a'}",
        f"pmf_loss ({system}): {pmf_loss}",
        f"drift_loss (GLOBAL): {log['drift_loss'][opt_idx] if opt_idx < len(log['drift_loss']) else 'n/a'}",
        f"depth_kJ_mol: {depth if depth is not None else 'n/a'}",
        f"position_nm: {position if position is not None else 'n/a'}",
        f"b22_nm3: {b22}",
        f"contact_share_bound_pooled: {(sum(pooled_contact) / len(pooled_contact)) if pooled_contact else 'n/a'}",
        f"min_neff_frac: {min(neff_fracs) if neff_fracs else 'n/a'}",
        f"median_neff_frac: {float(onp.median(neff_fracs)) if neff_fracs else 'n/a'}",
    ]
    (iter_out_dir / f"iter_summary_{system}.txt").write_text("\n".join(lines) + "\n")


def plot_pmf_this_iter(iter_out_dir, label, opt_idx, system, temp, cfg, log):
    curve = select_system(log["pmf_curve_blocks"], system, temp).get(opt_idx)
    if curve is None:
        return
    fit_lo, fit_hi = cfg["fit_lo"], cfg["fit_hi"]
    plateau_lo, plateau_hi = cfg["plateau_lo"], cfg["plateau_hi"]
    grid = cfg["grid_fit"]
    target = cfg.get("reference")
    w_theta = onp.asarray(curve)
    assert len(w_theta) == len(grid), f"{system} iter {opt_idx}: curve/grid length mismatch"

    fig, ax = plt.subplots(figsize=(8.0, 5.0))
    ax.axvspan(fit_lo, fit_hi, color="#e2e8f0", alpha=0.5, zorder=0, label="fit range")
    ax.axvspan(plateau_lo, plateau_hi, color="#fde68a", alpha=0.4, zorder=0, label="plateau")
    if target is not None:
        r_fit = onp.asarray(target["r_fit"])
        w_target = onp.asarray(target["w_target"])
        tol = onp.asarray(target["tolerance_kJ"])
        ax.fill_between(r_fit, w_target - tol, w_target + tol, color="#16a34a", alpha=0.18, label="target +-s(r)")
        ax.plot(r_fit, w_target, color="#166534", linewidth=2.0,
                 label=f"{target.get('reference_label', 'target')} target")

    means = select_system(log["window_means_blocks"], system, temp).get(opt_idx)
    variances = select_system(log["window_vars_blocks"], system, temp).get(opt_idx)
    neff_series = system_series(log["n_effs"], system, temp)
    neff_map = neff_series[opt_idx] if opt_idx < len(neff_series) else None
    if means is not None and variances is not None and neff_map:
        r0 = cfg["window_r0"]
        n_eff_positional = onp.asarray([
            neff_map.get(name, float("nan")) for name in
            sorted(neff_map.keys(), key=window_name_to_r0)
        ])
        m = min(len(means), len(variances), len(r0), len(n_eff_positional))
        kT = float(cfg.get("gen_temp", 303)) * 0.0083144621
        k_umb = cfg["umbrella_k"]
        se_band = propagated_pmf_se(
            means[:m], variances[:m], n_eff_positional[:m], r0[:m], grid, k_umb, kT
        )
        ax.fill_between(grid, w_theta - se_band, w_theta + se_band,
                         color="tab:blue", alpha=0.25, label="propagated SE (diagnostic)")

    ax.plot(grid, w_theta, color="tab:blue", linewidth=2.0, marker=".", label=f"this run ({label})")
    ax.axhline(0.0, color="gray", linewidth=0.6)
    depth = select_system(log["pmf_depth_blocks"], system, temp).get(opt_idx)
    position = select_system(log["pmf_position_blocks"], system, temp).get(opt_idx)
    if depth is not None and position is not None:
        ax.annotate(f"depth {depth:.2f} kJ/mol\nposition {position:.2f} nm",
                     xy=(position, -depth), xytext=(0.15, 0.1), textcoords="axes fraction",
                     fontsize=9, arrowprops=dict(arrowstyle="->", color="black", lw=0.8))
    ax.set_xlabel("r (nm)")
    ax.set_ylabel("w(r) (kJ/mol)")
    ax.set_title(f"{system} PMF at {label} -- what the force field looks like right now")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(iter_out_dir / f"pmf_this_iter_{system}.png", dpi=180)
    plt.close(fig)


def plot_windows_this_iter(iter_out_dir, label, opt_idx, system, temp, cfg, log, min_neff_factor, n_ref_states):
    means = select_system(log["window_means_blocks"], system, temp).get(opt_idx)
    variances = select_system(log["window_vars_blocks"], system, temp).get(opt_idx)
    if means is None or variances is None:
        return
    r0 = cfg["window_r0"]
    n = min(len(means), len(variances), len(r0))
    mu = onp.asarray(means[:n])
    var = onp.asarray(variances[:n])
    r0 = r0[:n]
    k_umb = cfg["umbrella_k"]
    kT = float(cfg.get("gen_temp", 303)) * 0.0083144621
    ref_width = (kT / k_umb) ** 0.5

    neff_by_r0 = None
    neff_series = system_series(log["n_effs"], system, temp)
    neff_map = neff_series[opt_idx] if opt_idx < len(neff_series) else None
    if neff_map:
        ordered_names = sorted(neff_map.keys(), key=window_name_to_r0)
        neff_by_r0 = onp.asarray([neff_map[name] for name in ordered_names])[:n]

    fig, axes = plt.subplots(3, 1, figsize=(8.4, 9.6), sharex=True)
    axes[0].axhline(0.0, color="gray", linewidth=0.6)
    axes[0].plot(r0, mu - r0, marker="o", markersize=4, color="tab:blue")
    axes[0].set_ylabel("<r> - r0 (nm)\n(spring stretch)")
    axes[0].set_title(f"{system}: per-window health check, {label}")

    axes[1].plot(r0, onp.sqrt(var), marker="o", markersize=4, color="tab:green")
    axes[1].axhline(ref_width, color="tab:red", linestyle="--", linewidth=1.1,
                     label=f"sqrt(kT/k) = {ref_width:.4f} nm (k={k_umb:.0f})")
    axes[1].set_ylabel("sqrt(var) (nm)")
    axes[1].legend(frameon=False, fontsize=8)

    if neff_by_r0 is not None and n_ref_states:
        axes[2].plot(r0, neff_by_r0 / n_ref_states, marker="o", markersize=4, color="tab:purple")
        axes[2].axhline(min_neff_factor, color="tab:red", linestyle="--", linewidth=1.1, label="resample threshold")
        axes[2].legend(frameon=False, fontsize=8)
    axes[2].set_ylabel("N_eff / N")
    axes[2].set_xlabel("window centre r0 (nm)")
    fig.tight_layout()
    fig.savefig(iter_out_dir / f"windows_this_iter_{system}.png", dpi=180)
    plt.close(fig)


def plot_window_histograms(iter_out_dir, label, run_dir, reference_label, system):
    window_root = find_window_root(run_dir, reference_label, system)
    if window_root is None:
        return
    window_dirs = sorted(
        (p for p in window_root.iterdir() if p.is_dir() and (p / "md_pullx.xvg").exists()),
        key=lambda p: window_name_to_r0(p.name),
    )
    if not window_dirs:
        return

    fig, ax = plt.subplots(figsize=(8.6, 4.8))
    cmap = plt.get_cmap("viridis")
    for i, wdir in enumerate(window_dirs):
        _, values = load_xvg_two_column(wdir / "md_pullx.xvg")
        if values.size == 0:
            continue
        color = cmap(i / max(len(window_dirs) - 1, 1))
        ax.hist(values, bins=30, histtype="step", color=color, linewidth=1.0)
    ax.set_xlabel("r (nm)")
    ax.set_ylabel("frame count")
    ax.set_title(f"{system}: window overlap (raw pull-coordinate histograms), {label}\n"
                 "gaps here invalidate the profile")
    fig.tight_layout()
    fig.savefig(iter_out_dir / f"window_histograms_{system}.png", dpi=180)
    plt.close(fig)


def plot_mean_force_this_iter(iter_out_dir, label, opt_idx, system, temp, cfg, log):
    means = select_system(log["window_means_blocks"], system, temp).get(opt_idx)
    variances = select_system(log["window_vars_blocks"], system, temp).get(opt_idx)
    curve = select_system(log["pmf_curve_blocks"], system, temp).get(opt_idx)
    if means is None or variances is None:
        return
    r0 = cfg["window_r0"]
    n = min(len(means), len(variances), len(r0))
    mu = onp.asarray(means[:n])
    var = onp.asarray(variances[:n])
    r0 = r0[:n]
    k_umb = cfg["umbrella_k"]
    force = k_umb * (r0 - mu)

    neff_by_r0 = None
    neff_series = system_series(log["n_effs"], system, temp)
    neff_map = neff_series[opt_idx] if opt_idx < len(neff_series) else None
    if neff_map:
        ordered_names = sorted(neff_map.keys(), key=window_name_to_r0)
        neff_by_r0 = onp.asarray([neff_map[name] for name in ordered_names])[:n]
    force_se = (
        k_umb * onp.sqrt(var / onp.maximum(neff_by_r0, 1.0)) if neff_by_r0 is not None
        else onp.zeros(n)
    )

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.6, 4.8))
    ax1.axhline(0.0, color="gray", linewidth=0.6)
    ax1.errorbar(r0, force, yerr=force_se, fmt="o", markersize=4, capsize=2, color="tab:blue")
    ax1.set_xlabel("r0 (nm)")
    ax1.set_ylabel("dA/dr = k (r0 - <r>) (kJ/mol/nm)")
    ax1.set_title(f"{system}: raw free-energy gradient, {label}")

    if curve is not None:
        grid = cfg["grid_fit"]
        w_theta = onp.asarray(curve)
        ax2.plot(grid, w_theta, marker=".", color="tab:blue")
        ax2.axhline(0.0, color="gray", linewidth=0.6)
    ax2.set_xlabel("r (nm)")
    ax2.set_ylabel("w(r) (kJ/mol)")
    ax2.set_title(f"{system}: integrated curve")
    fig.tight_layout()
    fig.savefig(iter_out_dir / f"mean_force_this_iter_{system}.png", dpi=180)
    plt.close(fig)


def plot_residual_this_iter(iter_out_dir, label, opt_idx, system, temp, cfg, log):
    target = cfg.get("reference")
    if target is None:
        return
    curve = select_system(log["pmf_curve_blocks"], system, temp).get(opt_idx)
    if curve is None:
        return
    r_fit = onp.asarray(target["r_fit"])
    w_target = onp.asarray(target["w_target"])
    tol = onp.asarray(target["tolerance_kJ"])
    w_theta = onp.asarray(curve)
    assert len(w_theta) == len(r_fit), f"{system} iter {opt_idx}: curve/target length mismatch"
    resid = (w_theta - w_target) / tol

    fig, ax = plt.subplots(figsize=(8.0, 4.4))
    ax.axhspan(-1.0, 1.0, color="#e2e8f0", alpha=0.6, label="+-1 (within tolerance)")
    ax.axhline(0.0, color="gray", linewidth=0.6)
    ax.plot(r_fit, resid, marker=".", color="tab:red", linewidth=1.6)
    ax.set_xlabel("r (nm)")
    ax.set_ylabel("(w_theta - w_target) / s(r)")
    ax.set_title(f"{system}: residual profile, {label}")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(iter_out_dir / f"residual_this_iter_{system}.png", dpi=180)
    plt.close(fig)


def plot_contact_this_iter(iter_out_dir, label, opt_idx, system, temp, cfg, log):
    contact_map = select_system(log["contact_share_blocks"], system, temp).get(opt_idx)
    if not contact_map:
        return
    fit_lo, fit_hi = cfg["fit_lo"], cfg["fit_hi"]
    names = sorted(contact_map.keys(), key=window_name_to_r0)
    r0 = onp.asarray([window_name_to_r0(name) for name in names])
    shares = onp.asarray([contact_map[name] for name in names])
    bound_mask = (r0 >= fit_lo) & (r0 <= fit_hi)
    pooled = float(shares[bound_mask].mean()) if bound_mask.any() else float("nan")

    fig, ax = plt.subplots(figsize=(7.6, 4.6))
    ax.scatter(r0[~bound_mask], shares[~bound_mask], color="#94a3b8", s=30, label="unbound window")
    ax.scatter(r0[bound_mask], shares[bound_mask], color="tab:blue", s=40, label="bound window (in fit range)")
    ax.axhline(pooled, color="tab:blue", linestyle="--", linewidth=1.1, label=f"pooled = {pooled:.4f}")
    ax.set_xlabel("window centre r0 (nm)")
    ax.set_ylabel("SC<->BB contact share (weight 0)")
    ax.set_title(f"{system}: contact share per window, {label}")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(iter_out_dir / f"contact_this_iter_{system}.png", dpi=180)
    plt.close(fig)


def generate_tier_c(run_dir, analysis_dir, log, configs, pairs, params_dict):
    """One analysis/iterations/{label}/ directory per reference iteration (per
    resample). Requirement (i) of SS4b.3 Tier C: every reference iteration,
    including iteration 0. Loops over every (system, temp) pair inside each
    reference iteration -- the one new nesting level this fix adds.

    analysis/iterations/ sits alongside analysis/overview/ (2026-08-24 reorg --
    iterN folders used to sit flat in analysis/, sibling to overview/; see
    update.md 2026-08-24 cont. 8)."""
    reference_iters = discover_reference_iterations(run_dir)
    if not reference_iters:
        return
    min_neff_factor = float(params_dict.get("min_neff_factor", 0.5))
    n_ref_states_by_system = params_dict.get("_n_ref_states_by_system", {})
    for label, opt_idx in reference_iters:
        iter_out_dir = analysis_dir / "iterations" / label
        iter_out_dir.mkdir(parents=True, exist_ok=True)
        for system, temp in pairs:
            cfg = (configs.get(system) or {}).get(temp, {})
            n_ref_states = n_ref_states_by_system.get(system)
            write_iter_summary_txt(iter_out_dir, label, opt_idx, system, temp, cfg, log, n_ref_states)
            if plt is None:
                continue
            plot_pmf_this_iter(iter_out_dir, label, opt_idx, system, temp, cfg, log)
            plot_windows_this_iter(iter_out_dir, label, opt_idx, system, temp, cfg, log, min_neff_factor, n_ref_states)
            plot_window_histograms(iter_out_dir, label, run_dir, label, system)
            plot_mean_force_this_iter(iter_out_dir, label, opt_idx, system, temp, cfg, log)
            plot_residual_this_iter(iter_out_dir, label, opt_idx, system, temp, cfg, log)
            plot_contact_this_iter(iter_out_dir, label, opt_idx, system, temp, cfg, log)
    print(f"Wrote Tier C figures for {len(reference_iters)} reference iteration(s) x {len(pairs)} system(s): "
          f"{', '.join(label for label, _ in reference_iters)}")


# ----------------------------------------------------------------------

def load_all_logs(log_dir):
    return {
        "loss": parse_flat_series(log_dir / "loss.txt"),
        "drift_loss": parse_flat_series(log_dir / "drift_loss.txt"),
        "all_losses": parse_dict_series(log_dir / "all_losses.txt"),
        "grads": parse_dict_series(log_dir / "grads.txt", strip_jax_array=True),
        "n_effs": parse_dict_series(log_dir / "n_effs.txt"),
        "group_scales": parse_iteration_dict_blocks(log_dir / "group_scales.txt"),
        "bounds_hit": parse_iteration_dict_blocks(log_dir / "bounds_hit.txt"),
        "pmf_curve_blocks": parse_iteration_blocks(log_dir / "pmf_curve.txt"),
        "pmf_depth_blocks": parse_iteration_blocks(log_dir / "pmf_depth.txt"),
        "pmf_position_blocks": parse_iteration_blocks(log_dir / "pmf_position.txt"),
        "b22_blocks": parse_iteration_blocks(log_dir / "b22.txt"),
        "pmf_residual_rms_blocks": parse_iteration_blocks(log_dir / "pmf_residual_rms.txt"),
        "window_means_blocks": parse_iteration_blocks(log_dir / "window_means.txt"),
        "window_vars_blocks": parse_iteration_blocks(log_dir / "window_vars.txt"),
        "contact_share_blocks": parse_contact_share(log_dir / "contact_share.txt"),
        # 2026-08-20 extension: {window: {pair: share}} instead of
        # {window: share} -- parse_contact_share's brace scanner handles the
        # extra nesting level unchanged (see pooled_series_from_log_by_pair).
        # Absent for every run started before this date -- {} then, and
        # plot_per_pair_contact_share_figures falls back to the CSV.
        "contact_share_by_pair_blocks": parse_contact_share(log_dir / "contact_share_by_pair.txt"),
        # Raw six-pair COUNTS (2026-08-23), identical shape to the line above.
        # opt_wet_m3.py writes it from the same reweighting; runs that finished
        # before that date have no such file and parse_contact_share returns {},
        # which plot_per_pair_contact_count_figures treats as "nothing to draw".
        "contact_count_by_pair_blocks": parse_contact_share(log_dir / "contact_count_by_pair.txt"),
    }


def load_timing(log_dir):
    timing_csv = log_dir / "optimizer_iteration_timing.csv"
    rows = []
    if timing_csv.exists():
        with timing_csv.open() as handle:
            rows = list(csv.DictReader(handle))
    by_iter = {int(row["iteration_index"]): row for row in rows if row.get("iteration_index", "").isdigit()}
    return rows, by_iter


def parse_n_ref_states(params):
    """params.txt's "n_ref_states:" value is now EITHER a single int
    (single-system run, or a run predating Task 3's per-system window
    lengths) or a Python-dict literal "{'FFdimer': 1000, 'FF80mer': 1250}"
    (code_changes.md 2026-08-12). Returns {system: n_ref_states} either way
    -- a single-int run has one entry per system it actually has, all
    pointing at the same shared value."""
    raw = params.get("n_ref_states")
    if not raw:
        return {}
    try:
        parsed = ast.literal_eval(raw)
    except (ValueError, SyntaxError):
        return {}
    if isinstance(parsed, dict):
        return {k: float(v) for k, v in parsed.items()}
    return {"__scalar__": float(parsed)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("run_dir", type=str)
    parser.add_argument("--no-target", action="store_true",
                         help="Skip loading targets/.../reference/*.npz even if present")
    args = parser.parse_args()

    run_dir = Path(args.run_dir)
    log_dir = run_dir / "log"
    overview_dir = run_dir / "analysis" / "overview"
    overview_dir.mkdir(parents=True, exist_ok=True)

    params = parse_params(log_dir / "params.txt")
    scheme = detect_group_scheme(params)
    include_water_water = detect_include_water_water(params)
    configure_group_display(scheme, include_water_water)  # rebinds GROUP_ORDER/LABELS/COLORS/LINESTYLES/ACTIVE_SCHEME module-wide
    print(f"group_scheme: {scheme} ({len(GROUP_ORDER)} groups" + (", incl. water_water)" if include_water_water else ")"))

    log = load_all_logs(log_dir)
    timing_rows, timing_by_iter = load_timing(log_dir)
    log["timing_rows"] = timing_rows
    log["timing_by_iter"] = timing_by_iter

    configs = load_system_configs(run_dir, params, args.no_target)
    pairs = system_temp_pairs(configs, log)
    n_ref_states_by_system_raw = parse_n_ref_states(params)
    if "__scalar__" in n_ref_states_by_system_raw:
        n_ref_states_by_system = {system: n_ref_states_by_system_raw["__scalar__"] for system, _ in pairs}
    else:
        n_ref_states_by_system = n_ref_states_by_system_raw
    params["_n_ref_states_by_system"] = n_ref_states_by_system

    n_targets_found = sum(1 for system, temp in pairs if (configs.get(system) or {}).get(temp, {}).get("reference") is not None)
    print(
        f"Parsed: {len(log['loss'])} loss values, {len(log['n_effs'])} n_eff records, "
        f"{len(pairs)} (system, temperature) pair(s): {pairs}; "
        f"target reference found for {n_targets_found}/{len(pairs)} of them"
        + (" (--no-target)" if args.no_target else "")
    )

    csv_path = overview_dir / "iteration_summary.csv"
    write_iteration_summary_csv(csv_path, log, params, configs, pairs)
    print(f"Wrote {csv_path}")

    analysis_dir = run_dir / "analysis"
    generate_tier_c(run_dir, analysis_dir, log, configs, pairs, params)

    if plt is None:
        print("matplotlib not available -- skipping figure generation, logs parsed OK")
        return

    for system, temp in pairs:
        cfg = (configs.get(system) or {}).get(temp, {})
        if not cfg:
            print(f"WARNING: no YAML config found for {system}/{temp}K -- skipping its figures "
                  f"(check --targets-dir / params.txt targets_dir points at the run's real targets)")
            continue
        plot_pmf_evolution(overview_dir, system, temp, cfg, log["pmf_curve_blocks"])
        plot_pmf_depth_band(overview_dir, system, temp, cfg, log["pmf_depth_blocks"], log["pmf_position_blocks"])
        plot_residual_profile(overview_dir, system, temp, cfg, log["pmf_curve_blocks"])
        plot_neff_per_window_impl(overview_dir, system, temp, log["n_effs"],
                                   n_ref_states_by_system.get(system), float(params.get("min_neff_factor", 0.5)))
        plot_mean_force(overview_dir, system, temp, cfg, log["window_means_blocks"],
                        log["window_vars_blocks"], n_ref_states_by_system.get(system),
                        float(params.get("gen_temp", 303)))
        plot_window_quality(overview_dir, system, temp, cfg, log["window_means_blocks"], log["window_vars_blocks"],
                             float(params.get("gen_temp", 303)))
        plot_contact_share(overview_dir, system, temp, cfg, log["contact_share_blocks"])
        if system == DIMER_SYSTEM_NAME:
            plot_b22(overview_dir, cfg, log["b22_blocks"], float(params.get("gen_temp", 303)))
        plot_per_pair_contact_share_figures(overview_dir, run_dir, system, temp, cfg, log)
        # The count twin, same nine figures per system (2026-08-23). Silently
        # draws nothing for a run with no log/contact_count_by_pair.txt.
        plot_per_pair_contact_count_figures(overview_dir, run_dir, system, temp, cfg, log)

    plot_nb_params(overview_dir, log)
    plot_nb_params_table(overview_dir, log, params, run_dir)
    plot_loss_components(overview_dir, log, pairs)
    plot_gradients(overview_dir, log, params)
    plot_update_rule_weighting(overview_dir, log, params)
    plot_wall_time(overview_dir, log)

    print(f"Wrote figures to {overview_dir}")


if __name__ == "__main__":
    main()
