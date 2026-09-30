from pathlib import Path
import argparse
import csv
import hashlib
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
from observables import pmf as pmf_obs


# Renamed from "aromatic_ff_ff" for symmetry with the other three groups
# (plan_FF_PMF.md SS5.1). "aromatic_backbone" is new -- the group three
# independent lines of evidence (reachability, the paper's own prose, the
# measured 24% SC<->BB contact deficit) name as the missing one.
# "backbone_backbone" added 2026-08-14 -- the 5th group, previously only a
# diagnostic contact-count stat ("bb_bb" in compute_contact_share_series, a
# DIFFERENT quantity: 0.65 nm contact count, not this 1.1 nm LJ-epsilon
# group). Never trained before now despite being flagged three times
# (plan_FF_PMF.md SS5.1 Stage-B candidate; important.md Q35.8 "NEW
# GAP" -- the deepest LJ well in the system, 6.450 kJ/mol = 2.56 kT, 21% of
# total Sigma(eps_pp), +22% M2.1->M3, every published tube-forming route
# lowers it x0.845-0.922; Phase 11 Part B identifiability group). No
# document argues against training it -- the omission was scope, not
# physics.
#
# 2026-08-16 (plan_FF_PMF.md SS15, Part Two): the ring-containing groups can
# now optionally be split by bead SIZE -- the FF ring is one Small bead
# (SC1 = SC4) plus two Tiny beads (SC2/SC3 = TC5), and today's 5 groups lump
# S and T together into one shared epsilon multiplier each. --group-scheme
# {lumped,split} chooses between them; "lumped" (default) is byte-identical
# to every run before this date. See configure_group_scheme() below, which
# is the ONLY place that reads args["group_scheme"] -- every function past
# this point reads GROUP_ORDER/GROUP_INITIAL_SCALE_ATTRS/GROUP_PAIR_SPECS/
# GROUP_PARENT from module scope exactly as before, so no other call site
# changes at all (that is the whole point of doing it this way -- see the
# "wrong-science failure" this was designed to prevent, plan SS15.4.1).
GROUP_ORDER_LUMPED = ["aromatic_aromatic", "aromatic_backbone", "aromatic_water", "backbone_water", "backbone_backbone"]
GROUP_INITIAL_SCALE_ATTRS_LUMPED = {
    "aromatic_aromatic": "initial_aromatic_aromatic_scale",
    "aromatic_backbone": "initial_aromatic_backbone_scale",
    "aromatic_water": "initial_aromatic_water_scale",
    "backbone_water": "initial_backbone_water_scale",
    "backbone_backbone": "initial_backbone_backbone_scale",
}
# (left pool, right pool, is this a peptide-peptide pair that needs the
# --pair-scope intermolecular filter?) -- plan SS15.4.2. Pool names are
# resolved to atom-index arrays via POOL_SELECTION_KEY (selection_info) and
# to bead-type-name lists via build_pool_type_names() (build_group_masks).
GROUP_PAIR_SPECS_LUMPED = {
    "aromatic_aromatic": ("aromatic", "aromatic", True),
    "aromatic_backbone": ("aromatic", "backbone", True),
    "aromatic_water":    ("aromatic", "water", False),
    "backbone_water":    ("backbone", "water", False),
    "backbone_backbone": ("backbone", "backbone", True),
}
# Under "lumped" every group is its own parent (trivial, k=1 child each) --
# this is what makes compute_drift_lambda_defaults() reduce to today's exact
# five values when the split scheme is not in use.
GROUP_PARENT_LUMPED = {name: name for name in GROUP_ORDER_LUMPED}

# The nine-group bead-size split (plan SS15.2). S_ring = the Small ring bead
# SC4 (the one bonded to the backbone); T_ring = the two Tiny ring beads TC5
# (the outer ones). Names deliberately do not embed their parent's name
# (user's choice, 2026-08-16), so GROUP_PARENT_SPLIT below is a written-out
# dictionary rather than something recovered by stripping a suffix.
GROUP_ORDER_SPLIT = [
    "S_ring_S_ring",
    "S_ring_T_ring",
    "T_ring_T_ring",
    "S_ring_backbone",
    "T_ring_backbone",
    "S_ring_water",
    "T_ring_water",
    "backbone_backbone",
    "backbone_water",
]
GROUP_INITIAL_SCALE_ATTRS_SPLIT = {
    "S_ring_S_ring": "initial_s_ring_s_ring_scale",
    "S_ring_T_ring": "initial_s_ring_t_ring_scale",
    "T_ring_T_ring": "initial_t_ring_t_ring_scale",
    "S_ring_backbone": "initial_s_ring_backbone_scale",
    "T_ring_backbone": "initial_t_ring_backbone_scale",
    "S_ring_water": "initial_s_ring_water_scale",
    "T_ring_water": "initial_t_ring_water_scale",
    "backbone_backbone": "initial_backbone_backbone_scale",
    "backbone_water": "initial_backbone_water_scale",
}
GROUP_PAIR_SPECS_SPLIT = {
    "S_ring_S_ring":     ("S_ring",   "S_ring",   True),
    "S_ring_T_ring":     ("S_ring",   "T_ring",   True),
    "T_ring_T_ring":     ("T_ring",   "T_ring",   True),
    "S_ring_backbone":   ("S_ring",   "backbone", True),
    "T_ring_backbone":   ("T_ring",   "backbone", True),
    "S_ring_water":      ("S_ring",   "water",    False),
    "T_ring_water":      ("T_ring",   "water",    False),
    "backbone_backbone": ("backbone", "backbone", True),
    "backbone_water":    ("backbone", "water",    False),
}
GROUP_PARENT_SPLIT = {
    "S_ring_S_ring":    "aromatic_aromatic",
    "S_ring_T_ring":    "aromatic_aromatic",
    "T_ring_T_ring":    "aromatic_aromatic",
    "S_ring_backbone":  "aromatic_backbone",
    "T_ring_backbone":  "aromatic_backbone",
    "S_ring_water":     "aromatic_water",
    "T_ring_water":     "aromatic_water",
    "backbone_backbone": "backbone_backbone",   # not split
    "backbone_water":    "backbone_water",      # not split
}

# Pool name -> selection_info key holding that pool's local atom indices.
# S_ring_indices/T_ring_indices only get populated when the active
# GROUP_PAIR_SPECS actually references them (see load_selected_reference_data),
# so a "lumped"-scheme run never requires the peptide's ring beads to carry
# an S/T size prefix at all.
POOL_SELECTION_KEY = {
    "aromatic": "aromatic_indices",
    "backbone": "backbone_indices",
    "water": "water_indices",
    "S_ring": "S_ring_indices",
    "T_ring": "T_ring_indices",
}

# Active scheme -- rebound by configure_group_scheme(), called once at the
# very top of run(), before anything else (including ray.init()) touches it.
# Defaults to "lumped" so importing this module without calling run() (e.g.
# from a standalone script) reproduces today's exact 5-group behaviour.
GROUP_ORDER = GROUP_ORDER_LUMPED
GROUP_INITIAL_SCALE_ATTRS = GROUP_INITIAL_SCALE_ATTRS_LUMPED
GROUP_PAIR_SPECS = GROUP_PAIR_SPECS_LUMPED
GROUP_PARENT = GROUP_PARENT_LUMPED


def configure_group_scheme(scheme_name, include_water_water=False):
    """Deliberate module-level global rebinding (plan SS15.4.1) -- the ONLY
    function that should ever reassign GROUP_ORDER/GROUP_INITIAL_SCALE_ATTRS/
    GROUP_PAIR_SPECS/GROUP_PARENT. Call this exactly once, as the first thing
    run() does, before ray.init() and before any target/mask/parameter setup.

    include_water_water (2026-08-21, plan_FF_PMF.md sec29 items 5-6, important.md
    Q67/Q69): opt-in, split-scheme-only 10th group, "water_water" -- same-pool
    pair exactly like backbone_backbone (("water", "water", False)). Deliberately
    NOT baked into GROUP_ORDER_SPLIT itself so every split-scheme run before and
    after this flag exists stays byte-identical unless explicitly requested --
    same guarantee configure_group_scheme's own docstring already makes for
    "lumped" vs "split". Raises if requested under "lumped": water_water was
    reopened for the split-scheme water-water campaigns specifically (Q67), not
    as a general-purpose addition to every scheme.

    Why global rebinding rather than threading a "scheme" argument through
    every function: every existing function already reads GROUP_ORDER (and,
    after this change, GROUP_PAIR_SPECS/GROUP_PARENT) from module scope, so
    this keeps every one of those call sites completely unchanged -- the
    alternative (a bare rename of GROUP_ORDER to the 9-group list) would have
    silently broken --continue-opt, the plotting layer, and
    rebuild_optimized_itp.py on every pre-existing lumped-scheme run (plan
    SS15.4.1's "wrong-science failure" this design avoids).

    Ray workers: process_ff_sim (and everything it calls) is dispatched via
    run_processing_ray.remote() further down in run(), which cloudpickles a
    fresh closure over the CURRENT module globals on every .remote() call --
    exactly like this module's other already-relied-upon globals
    (NONBONDED_FILE_NAME, FF_M3_PULL_WEIGHTS), just set once here instead of
    at import time. Because this function runs before ray.init(), every
    worker sees whatever scheme was configured.
    """
    global GROUP_ORDER, GROUP_INITIAL_SCALE_ATTRS, GROUP_PAIR_SPECS, GROUP_PARENT
    if scheme_name == "lumped":
        if include_water_water:
            raise ValueError(
                "--include-water-water requires --group-scheme split (water_water was reopened "
                "for the split-scheme water-water campaigns specifically, important.md Q67 -- "
                "not a general addition to every scheme)"
            )
        GROUP_ORDER = GROUP_ORDER_LUMPED
        GROUP_INITIAL_SCALE_ATTRS = GROUP_INITIAL_SCALE_ATTRS_LUMPED
        GROUP_PAIR_SPECS = GROUP_PAIR_SPECS_LUMPED
        GROUP_PARENT = GROUP_PARENT_LUMPED
    elif scheme_name == "split":
        if include_water_water:
            # Additive copies, never mutate the *_SPLIT module globals themselves
            # (plan_FF_PMF.md sec29's own byte-identical-unless-requested guarantee).
            GROUP_ORDER = GROUP_ORDER_SPLIT + ["water_water"]
            GROUP_INITIAL_SCALE_ATTRS = {**GROUP_INITIAL_SCALE_ATTRS_SPLIT, "water_water": "initial_water_water_scale"}
            GROUP_PAIR_SPECS = {**GROUP_PAIR_SPECS_SPLIT, "water_water": ("water", "water", False)}
            GROUP_PARENT = {**GROUP_PARENT_SPLIT, "water_water": "water_water"}  # not split, own parent
        else:
            GROUP_ORDER = GROUP_ORDER_SPLIT
            GROUP_INITIAL_SCALE_ATTRS = GROUP_INITIAL_SCALE_ATTRS_SPLIT
            GROUP_PAIR_SPECS = GROUP_PAIR_SPECS_SPLIT
            GROUP_PARENT = GROUP_PARENT_SPLIT
    else:
        raise ValueError(f"Unknown --group-scheme: {scheme_name!r} (expected 'lumped' or 'split')")


def expand_freeze_group_names(raw_names):
    """--freeze-groups accepts either a literal (active-scheme) group name,
    or -- new, plan SS15.4.4 -- a LUMPED PARENT name, which expands to that
    parent's children under the active scheme. Under "lumped" every group is
    its own parent, so a parent name and a literal name are the same string
    and this is a no-op; under "split" it lets a parent run's
    "aromatic_water,backbone_water" translate mechanically into
    "S_ring_water,T_ring_water,backbone_water" instead of being hand-typed.
    """
    parent_to_children = {}
    for group_name in GROUP_ORDER:
        parent_to_children.setdefault(GROUP_PARENT[group_name], []).append(group_name)

    expanded = set()
    for name in raw_names:
        if name in GROUP_ORDER:
            expanded.add(name)
        elif name in parent_to_children:
            expanded.update(parent_to_children[name])
        else:
            raise ValueError(
                f"--freeze-groups names an unknown group or parent: {name!r} "
                f"(known groups: {GROUP_ORDER}; known parents: {sorted(parent_to_children)})"
            )
    return expanded


def parse_pmf_gamma_boost(spec):
    """Parse --pmf-gamma-boost into {system_name: (lo, hi, factor)}.

    Format: SYSTEM:LO:HI:FACTOR, comma-separated for several systems, LO/HI in NANOMETRES.

    ⚑ THE SYSTEM NAME IS REQUIRED, and the first version of this flag omitted it. A joint
    run fits a dimer curve over 0.45-1.45 nm AND an 80-mer curve over 2.80-4.90 nm through
    the same code path, so a bare "0.75:1.05:3" written for the dimer selects no point in
    the 80-mer grid and the run died at setup -- on exactly the dimer+80mer configuration
    the flag was built for.
    """
    out = {}
    if not spec:
        return out
    for part in str(spec).split(","):
        part = part.strip()
        if not part:
            continue
        fields = part.split(":")
        if len(fields) != 4:
            raise ValueError(
                f"--pmf-gamma-boost entry {part!r} must be SYSTEM:LO:HI:FACTOR "
                "(LO and HI in nm), e.g. FFdimer:0.75:1.05:3"
            )
        name = fields[0].strip()
        try:
            lo, hi, factor = (float(v) for v in fields[1:])
        except ValueError:
            raise ValueError(f"--pmf-gamma-boost entry {part!r}: LO, HI and FACTOR must be numbers")
        if not name:
            raise ValueError(f"--pmf-gamma-boost entry {part!r}: system name is empty")
        if hi < lo:
            raise ValueError(f"--pmf-gamma-boost entry {part!r}: HI ({hi}) is below LO ({lo})")
        if factor <= 0:
            raise ValueError(f"--pmf-gamma-boost entry {part!r}: FACTOR must be positive")
        if name in out:
            raise ValueError(f"--pmf-gamma-boost names {name!r} more than once")
        out[name] = (lo, hi, factor)
    return out


# =====================================================================================
#  DETERMINISTIC RANDOM-NUMBER SEEDS FOR THE RESAMPLE WINDOWS (added 2026-09-12)
#
#  WHAT WAS WRONG. templates/ff_{eq,md}.mdp ship `gen_seed = -1` and set no `ld_seed` at
#  all, so GROMACS drew BOTH from the system clock: the initial Maxwell-Boltzmann
#  velocities, and the v-rescale thermostat's own stochastic stream. About 55 windows x
#  21 resamples = 1150 simulations per training, none of them repeatable. The drawn
#  velocity seed survives only in grompp's mdout.mdp, and measurement on a finished run
#  found it present in 24 of 24 windows of the NEWEST reference bank and 0 of 24 in every
#  earlier one. (The .tpr files are all kept and carry the generated velocities, so a bank
#  can still be re-run from its own .tpr -- what could not be done is rebuilding a
#  training from scratch and getting the same trajectories.)
#
#  ⭐ THIS CHANGES NO PHYSICS. A seed indexes a pseudo-random stream; every value draws
#  from the same distribution, so no integer is more correct than another. The project
#  already settled exactly this point for the held-out tests -- campaigns/campaign_tests.sh
#  says so in its own header -- and moved them off `gen_seed = -1` for the same reason.
#  The trainings simply never followed.
#
#  ⚑⚑ WHY NOT ONE FIXED SEED FOR EVERY RESAMPLE. That would make successive reference
#  banks CORRELATED, and the effective-sample-size diagnostic measures within-bank overlap
#  only -- between-bank correlation would be completely invisible to it while quietly
#  shrinking the independent sampling the whole training rests on. The iteration label is
#  therefore part of the key, so every bank draws its own independent stream.
#
#  ⚑⚑ WHY NOT Python's built-in hash(). It is SALTED PER PROCESS for str (PYTHONHASHSEED),
#  so it is not reproducible across runs -- which is the one property this function exists
#  to provide. blake2b is deterministic everywhere.
#
#  ⭐ WHY THE RUN NAME IS DELIBERATELY NOT IN THE KEY. Every unit of the four-shape
#  campaign trains against the SAME two-molecule system, FFdimer. Leaving the run name out
#  means that system draws identical velocity streams in every unit, so the dimer half of
#  the loss is literally the same function in all of them and any difference in the trained
#  parameters comes from the 80-molecule half alone. ⚑ The synchronisation is exact only at
#  iteration 0, where every run resamples; later resamples are triggered by each run's own
#  effective sample size and do not line up.
#
#  RANGE. [0, 2147483646], i.e. a non-negative 31-bit integer, so it can never collide with
#  GROMACS's own -1 sentinel meaning "draw one for me".
# =====================================================================================
def derive_mdp_seed(*parts, tag="gen"):
    """A reproducible replacement for GROMACS's `gen_seed = -1`, from the window's identity."""
    key = "|".join(str(part) for part in parts) + "|" + str(tag)
    digest = hashlib.blake2b(key.encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, "big") % 2147483647


def resolve_pmf_gamma(grid_fit, dimer_block, args, system_name):
    """Per-point weights for the PMF residual: gamma_m in L = sum_m gamma_m * huber(r_m).

    Uniform by default, byte-identical to the hardcoded behaviour every run before
    2026-08-28 used. Two ways to change it, in priority order:

      1. a `gamma` LIST in that system's target YAML, one weight per fit point;
      2. --pmf-gamma-boost "SYSTEM:LO:HI:FACTOR", which touches only the named system and
         leaves every other system uniform.

    Either way the result is renormalised to sum to 1, so the drift term keeps the same
    relative strength. Without that, boosting a region would silently rescale the whole
    PMF term against the drift prior.

    WHY THIS EXISTS. Measured 2026-08-28: although gamma is uniform, the dimer well region
    (4.5-7.0 A, 6 of 21 points) absorbs 68-94 % of the Huber residual, because the errors
    concentrate where the curve is steep. The shoulder gets 5-15 %.
    """
    n = len(grid_fit)
    uniform = onp.full((n,), 1.0 / n, dtype=float)

    yaml_gamma = dimer_block.get("gamma", "uniform")
    if isinstance(yaml_gamma, (list, tuple)):
        if len(yaml_gamma) != n:
            raise ValueError(
                f"{system_name}: gamma list has {len(yaml_gamma)} entries but its fit grid has "
                f"{n} points; give one weight per fit point, or the string 'uniform'"
            )
        w = onp.asarray([float(v) for v in yaml_gamma], dtype=float)
        if onp.any(w < 0) or w.sum() <= 0:
            raise ValueError(f"{system_name}: gamma list must be non-negative and not all zero")
        return jnp.asarray(w / w.sum(), dtype=jnp.float64), f"yaml list, {n} entries"

    boosts = parse_pmf_gamma_boost((args or {}).get("pmf_gamma_boost", ""))
    if system_name not in boosts:
        return jnp.asarray(uniform, dtype=jnp.float64), "uniform"

    lo, hi, factor = boosts[system_name]
    g = onp.asarray(grid_fit, dtype=float)
    mask = (g >= lo - 1e-9) & (g <= hi + 1e-9)
    if not mask.any():
        raise ValueError(
            f"--pmf-gamma-boost selects no fit point for {system_name}: its fit grid runs "
            f"{g.min():.3f}-{g.max():.3f} nm and the boost asks for {lo:.3f}-{hi:.3f} nm"
        )
    w = uniform.copy()
    w[mask] *= factor
    return (jnp.asarray(w / w.sum(), dtype=jnp.float64),
            f"{system_name}: boost x{factor:g} over {lo:.3f}-{hi:.3f} nm "
            f"({int(mask.sum())} of {n} points)")


def compute_drift_lambda_defaults(args):
    """Per-group drift-lambda CLI defaults for the ACTIVE GROUP_ORDER.

    L_drift = sum_g lambda_g * (log s_g)^2. If a parent group with weight
    lambda is split into k children that all carry lambda unchanged, a
    coherent joint move of all k children is penalised k times as hard as
    the parent move was -- the prior silently gets k times stronger, purely
    as a side effect of the split (same bug class as the Phase 8 drift
    doubling, code_changes.md 2026-08-12 Task 4c). --drift-split-normalize
    (default on, plan SS15.5) divides each child's lambda by its parent's
    child count so a coherent move reproduces the parent run's penalty
    exactly. Under "lumped" every parent has exactly one child (itself), so
    this reduces to today's exact five values regardless of the flag.
    """
    parent_lambda_cli = {
        "aromatic_aromatic": args.get("drift_lambda_aromatic_aromatic", 0.20),
        "aromatic_backbone": args.get("drift_lambda_aromatic_backbone", 0.02),
        "aromatic_water": args.get("drift_lambda_water", 0.50),
        "backbone_water": args.get("drift_lambda_water", 0.50),
        "backbone_backbone": args.get("drift_lambda_backbone_backbone", 0.20),
        # water_water (2026-08-21, --include-water-water, plan sec29 items 5-6):
        # its own parent (not split), so needs its own entry here regardless of
        # whether this run actually uses it -- a plain dict lookup, unused if
        # "water_water" is absent from the active GROUP_ORDER. Defaults to the
        # same 0.50 as the other water groups: no basis yet for a different
        # prior strength, and Q67 found no observable constrains this parameter
        # at all, so a strong-ish default regularizer toward its stock value is
        # the conservative choice.
        "water_water": args.get("drift_lambda_water_water", 0.50),
    }
    normalize = args.get("drift_split_normalize", True)

    parent_child_counts = {}
    for group_name in GROUP_ORDER:
        parent = GROUP_PARENT[group_name]
        parent_child_counts[parent] = parent_child_counts.get(parent, 0) + 1

    defaults = {}
    for group_name in GROUP_ORDER:
        parent = GROUP_PARENT[group_name]
        k = parent_child_counts[parent] if normalize else 1
        defaults[group_name] = parent_lambda_cli[parent] / k
    return defaults


def split_indices_by_bead_size_prefix(pool_indices, atom_type_indices, pool_label):
    """pool_indices (local indices into atom_type_indices) -> (S-half,
    T-half), classified by whether the atom's Martini bead-type name starts
    with "S" (Small) or "T" (Tiny) -- plan SS15.4.2/15.4.3. Fails loudly
    rather than guessing (plan's own instruction): every atom in the pool
    must classify to exactly one half, and both halves must be non-empty, or
    --group-scheme split cannot be used on this peptide.
    """
    pool_indices = onp.asarray(pool_indices, dtype=onp.int32)
    type_names = onp.asarray([utils.bead_types[t] for t in atom_type_indices[pool_indices]])
    s_mask = onp.asarray([name.startswith("S") for name in type_names])
    t_mask = onp.asarray([name.startswith("T") for name in type_names])
    unclassified_mask = ~(s_mask | t_mask)
    if unclassified_mask.any():
        offending = sorted(set(type_names[unclassified_mask].tolist()))
        raise ValueError(
            f"{pool_label}: bead type(s) {offending} have neither an 'S' (small) nor a 'T' (tiny) "
            "size prefix, so --group-scheme split cannot classify them into S_ring/T_ring. Every "
            "bead type in this pool must be handled explicitly before the split scheme can be used."
        )
    s_half = pool_indices[s_mask]
    t_half = pool_indices[t_mask]
    if len(s_half) == 0 or len(t_half) == 0:
        raise ValueError(
            f"{pool_label}: the S/T split produced an empty half (S={len(s_half)}, T={len(t_half)}); "
            "both must be non-empty for --group-scheme split."
        )
    return s_half, t_half


def build_pool_type_names(aromatic_types, backbone_types, water_types):
    """All the (pool name -> list of Martini bead-type strings) that any
    GROUP_PAIR_SPECS entry might reference. S_ring/T_ring are only built --
    and only required to exist -- when the ACTIVE scheme's GROUP_PAIR_SPECS
    actually names them, so a "lumped"-scheme run never needs the peptide's
    ring beads to carry an S/T prefix (plan SS15.4.1's byte-identical
    guarantee for existing runs, extended to future peptides too).
    """
    pool_type_names = {
        "aromatic": list(aromatic_types),
        "backbone": list(backbone_types),
        "water": list(water_types),
    }
    referenced_pools = {pool for spec in GROUP_PAIR_SPECS.values() for pool in spec[:2]}
    if "S_ring" in referenced_pools or "T_ring" in referenced_pools:
        s_types = sorted(t for t in aromatic_types if t.startswith("S"))
        t_types = sorted(t for t in aromatic_types if t.startswith("T"))
        unclassified = sorted(set(aromatic_types) - set(s_types) - set(t_types))
        if unclassified:
            raise ValueError(
                f"aromatic (ring) bead type(s) {unclassified} have neither an 'S' nor a 'T' size "
                "prefix; --group-scheme split cannot classify them into S_ring/T_ring."
            )
        if not s_types or not t_types:
            raise ValueError(
                f"aromatic (ring) bead types {sorted(aromatic_types)} do not contain both an "
                "S-prefixed and a T-prefixed type; --group-scheme split needs both halves present."
            )
        pool_type_names["S_ring"] = s_types
        pool_type_names["T_ring"] = t_types
    return pool_type_names


# Stage 1 default (plan SS5.1b): the dimer PMF alone determines ~one
# combination of the four groups (singular values 84.3/4.6/2.7/0.61,
# preflight SS6). Only the two peptide-peptide groups train; both water
# groups -- the externally-anchored, experimentally-calibrated part of the
# model -- are held at stock Martini 3 via --freeze-groups.
NONBONDED_FILE_NAME = "martini_v3.0.0.itp"

# Geometric-centre pull weights for Martini 3 FF (BB/SC1/SC2/SC3 masses
# 72/54/36/36 g/mol, normalized to BB=1): pull-group-weights = 1/m_i so
# GROMACS's mass-weighted COM machinery collapses to a plain geometric
# centroid (plan_FF_PMF.md SS6.2/SS9(b)). Verified byte-identical to
# PMF_prework/before_the_optimizer/published_bead_swaps/umbrella_windows/stock/windows/w0p60/umb.mdp.
FF_M3_PULL_WEIGHTS = "1.000000 1.333333 2.000000 2.000000 1.000000 1.333333 2.000000 2.000000"


def expand_pull_weights(n_molecules, per_molecule_weights=FF_M3_PULL_WEIGHTS):
    """GROMACS pull-group-weights need one entry per atom in the index group.
    A pull group spanning several identical FF molecules (e.g. Phase 8's
    79-molecule 'aggregate' group) is just per_molecule_weights repeated once
    per molecule, in index order -- n_molecules=1 reproduces
    per_molecule_weights exactly, so the dimer's molA/molB call sites are
    unaffected."""
    return " ".join([per_molecule_weights] * int(n_molecules))


def read_atomtype_masses(matrix_path):
    """{bead type: mass} from an interaction matrix's [ atomtypes ] block."""
    masses, in_block = {}, False
    for line in Path(matrix_path).read_text(errors="ignore").splitlines():
        stripped = line.strip()
        if stripped.startswith("["):
            in_block = stripped.replace(" ", "").lower().startswith("[atomtypes]")
            continue
        if not in_block or not stripped or stripped.startswith(";"):
            continue
        fields = stripped.split()
        if len(fields) >= 2:
            try:
                masses[fields[0]] = float(fields[1])
            except ValueError:
                pass
    return masses


def first_molecule_bead_types(itp_path):
    """The bead types of ONE molecule, from the first [ atoms ] block of a
    peptide topology. Phase 8's `FF_split.itp` carries two moleculetypes
    (`FF_pull` and `FF_agg`) whose atom lists are identical, so the first is
    representative; a topology where they differ would need a per-group call
    and is not one this project has."""
    types, in_block = [], False
    for line in Path(itp_path).read_text(errors="ignore").splitlines():
        stripped = line.strip()
        if stripped.startswith("["):
            if in_block:
                break
            in_block = stripped.replace(" ", "").lower().startswith("[atoms]")
            continue
        if not in_block or not stripped or stripped.startswith(";"):
            continue
        fields = stripped.split()
        if len(fields) >= 6 and fields[0].isdigit():
            types.append(fields[1])
    return types


def geometric_centre_pull_weights(peptide_itp_path, matrix_path):
    """The `pull-group-weights` string that makes GROMACS's mass-weighted
    centre collapse to a plain geometric centroid, DERIVED FROM THIS TARGET'S
    OWN TOPOLOGY rather than assumed.

    ⚑ WHY THIS EXISTS. GROMACS computes a pull group's centre as
    sum(w_i m_i x_i) / sum(w_i m_i), so w_i proportional to 1/m_i is what turns
    it into an unweighted centroid -- and `compute_pull_coordinate` below
    computes exactly that unweighted centroid, on the stated assumption that it
    is "the same quantity GROMACS's pull-group-weights = 1/m_i biases".

    That assumption is a property of the TOPOLOGY, not of the code.
    `FF_M3_PULL_WEIGHTS` is 1/m for the stock Martini 3 masses 72/54/36/36. A
    bead-swapped topology turns the two outer ring beads from Tiny (36 g/mol)
    into Small (54 g/mol), so the stock string is no longer 1/m, the restrained
    coordinate is no longer the geometric centre, and umbrella integration then
    subtracts a bias force that was never applied. **Nothing raises.** Measured
    2026-08-24 on the nine `pstar-*` runs: the two coordinates differ by up to
    0.044 nm, which is 0.9 of a window width, and the reported well depth of
    SC4/SC4-Q4 came out at 0.06 kJ/mol against a true 5.6 (important.md Q99).

    Both paths are the ones the target's own YAML declares (`peptide_itp` and
    the interaction matrix beside it), so this reads what the run will actually
    grompp rather than guessing at a directory layout.

    Returns None when either file cannot be read or a bead type is missing from
    the matrix, so the caller can fall back to the stock constant with a loud
    warning rather than crash a target that is laid out differently.
    """
    peptide_itp_path, matrix_path = Path(peptide_itp_path), Path(matrix_path)
    if not peptide_itp_path.exists() or not matrix_path.exists():
        return None
    types = first_molecule_bead_types(peptide_itp_path)
    if not types:
        return None
    masses = read_atomtype_masses(matrix_path)
    try:
        m = [masses[bead_type] for bead_type in types]
    except KeyError:
        return None
    if min(m) <= 0:
        return None
    return " ".join(f"{m[0] / mass:.6f}" for mass in m)


def resolve_pull_weights(peptide_itp_path, matrix_path, label=""):
    """geometric_centre_pull_weights with the stock constant as a fallback, and
    a printed line whenever the topology is not stock, so the choice reaches the
    run log instead of staying implicit. For every target that existed before
    2026-08-24 the derived string equals `FF_M3_PULL_WEIGHTS` exactly, so this
    changes nothing that has already run."""
    derived = geometric_centre_pull_weights(peptide_itp_path, matrix_path)
    if derived is None:
        print(f"[pull-weights] {label}: could not derive weights from "
              f"{peptide_itp_path} and {matrix_path} -- falling back to the stock "
              f"Martini 3 weights. VERIFY THIS IS A STOCK-BEAD TOPOLOGY.", flush=True)
        return FF_M3_PULL_WEIGHTS
    if derived != FF_M3_PULL_WEIGHTS:
        print(f"[pull-weights] {label}: this topology is NOT stock Martini 3 beads. "
              f"Geometric-centre weights derived from its own masses: {derived} "
              f"(the stock string would be {FF_M3_PULL_WEIGHTS}).", flush=True)
    return derived

# 2026-08-09 (plan_FF_PMF.md Phase 4b.1, report.pdf SS10.4): bare
# "mpirun -n 1" pins every independent launch to the same core by default.
# Measured: an identical eq.tpr took 277s wall inside the optimizer running
# 31 concurrent windows vs 0.26s run alone -- thread contention, not
# physics (8 concurrent windows: 15.5s/window with bare mpirun -n 1 vs
# 0.3s/window calling gmx_mpi directly). Kept False (call gmx_mpi directly
# with -pin off, no mpirun) to match the already-validated
# PMF_prework/binding_free_energy/two_molecule_umbrella/run_dimer_pmf.py::mdrun_cmd. A
# module-level constant so this cannot silently regress back to mpirun.
MDRUN_USE_MPIRUN_WRAPPER = False


def get_kt(t_kelvin):
    return t_kelvin * 0.0083144621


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
    """One record per atom in the peptide's FIRST [ atoms ] block only.

    2026-08-16 -- REAL BUG FOUND AND FIXED. Some peptide itp files define
    more than one [ moleculetype ] block in the same file (e.g.
    targets/ff_80mer_303K/FF_split.itp defines "FF_pull" AND "FF_agg" as two
    separate moleculetype blocks, each with its own [ atoms ] section, so
    the puller molecule and the other 79 aggregate molecules can be
    addressed separately by GROMACS -- both blocks have byte-identical
    bonded topology). This function used to have no logic to stop at the
    end of the FIRST such block, so `in_atoms` would flip back on at the
    SECOND block's own "[ atoms ]" header and silently double the record
    count: 16 instead of 8 for the 80-mer target. Every direct caller of
    len(read_peptide_atom_records(...)) as "atoms per molecule" was
    therefore wrong for that target -- most visibly
    build_peptide_molecule_ids's `// atoms_per_molecule` floor-division,
    which paired every TWO real 80-mer molecules into one fake molecule id
    (40 fake ids instead of 80, verified directly: onp.arange(640)//16
    gives 40 unique values). That silently made the intermolecular filter
    treat contacts BETWEEN those wrongly-paired real molecules as
    intramolecular, and therefore excluded them entirely from the
    aromatic_aromatic/aromatic_backbone/backbone_backbone group energies --
    for every 80-mer run to date (phase8, phase8b, phase9, phase9b). Water
    groups are unaffected (they never use the intermolecular filter). The
    dimer target's FF_cg.itp has only one [ moleculetype ] block, so dimer-
    only campaigns were never affected by this specific bug.

    Fixed by stopping the moment the first [ atoms ] block ends (the next
    "[" section header after having already collected at least one record) --
    a second moleculetype block's own [ atoms ] section, if any, is never
    reached. Every peptide itp in this fork's targets has byte-identical
    bonded topology across any repeated moleculetype blocks (verified: the
    80-mer's FF_pull and FF_agg blocks diff to nothing but the name and the
    position-restraints section, which does not affect atom records), so
    using only the first block is correct, not merely convenient.
    """
    records = []
    in_atoms = False
    with open(peptide_itp, "r") as handle:
        for line in handle:
            stripped = line.strip()
            if not stripped or stripped[0] == ";":
                continue
            if stripped.startswith("["):
                if in_atoms:
                    # We were inside the (first) [ atoms ] block and just hit
                    # the next section header -- stop here, unconditionally.
                    # A second moleculetype block's own [ atoms ] section, if
                    # the file has one, is never reached.
                    break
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


def parse_itp_topology_graph(peptide_itp, defined_symbols=frozenset()):
    """Parse the FIRST moleculetype block of a peptide itp into
    (n_atoms, nrexcl, graph_edges, explicit_exclusion_pairs), where
    graph_edges/explicit_exclusion_pairs are sets of frozenset({i, j}), 0-indexed.

    2026-08-16 (plan_FF_PMF.md Part XIII "S0", report SS13.5): the correct
    nonbonded-exclusion rule for a pair of beads in the SAME molecule is
    neither "same residue" (catastrophically wrong for backbone_backbone,
    fixed 2026-08-14) nor "same molecule" (over-broad -- silently drops real,
    non-excluded cross-residue pairs like this peptide's SC1-of-residue-1 vs
    BB-of-residue-2, which GROMACS itself does NOT exclude and does include
    in the real simulated energy). The correct rule is GROMACS's own: two
    atoms are excluded if they are connected by nrexcl or fewer bonds/
    constraints, OR are named together in an explicit [ exclusions ] entry.
    Verified byte-for-byte against `gmx dump`'s own excls[] output on a real
    production .tpr before this was ever wired into production code (see
    update.md 2026-08-16).

    Respects #ifdef/#ifndef/#else/#endif against defined_symbols. This
    fork's grompp calls never pass any -D flag (verified: no "define" line
    in any .mdp, no -D anywhere in execute_commands), so defined_symbols is
    empty by default -- #ifdef FLEXIBLE blocks are inactive (this itp's
    flexible-bond alternative to its default rigid [ constraints ] side
    chain), #ifndef FLEXIBLE blocks are active, matching what grompp itself
    actually builds.

    Stops at the end of the FIRST moleculetype block, same reasoning and
    same real-bug fix as read_peptide_atom_records just above: a peptide
    itp may define more than one moleculetype (e.g. the 80-mer's "FF_pull"
    and "FF_agg"), and every repeated block in this fork's targets has
    byte-identical bonded topology, so reading only the first is correct.
    """
    lines = Path(peptide_itp).read_text().splitlines()

    n_atoms = 0
    nrexcl = None
    graph_edges = set()
    explicit_exclusion_pairs = set()

    section = None
    active_stack = []  # stack of (condition_active_here, symbol)
    finished = False

    def currently_active():
        return all(cond for cond, _ in active_stack)

    for raw_line in lines:
        if finished:
            break
        line = raw_line.split(";", 1)[0].strip()
        if not line:
            continue

        if line.startswith("#ifdef"):
            sym = line.split()[1]
            active_stack.append((sym in defined_symbols, sym))
            continue
        if line.startswith("#ifndef"):
            sym = line.split()[1]
            active_stack.append((sym not in defined_symbols, sym))
            continue
        if line.startswith("#else"):
            cond, sym = active_stack.pop()
            active_stack.append((not cond, sym))
            continue
        if line.startswith("#endif"):
            active_stack.pop()
            continue
        if not currently_active():
            continue

        if line.startswith("["):
            new_section = line.strip("[] ").strip()
            if section == "atoms" and n_atoms > 0:
                # Leaving the first (and only, for our purposes) atoms
                # block -- once we've also captured nrexcl, bonds,
                # constraints and exclusions for this same molecule, a
                # second moleculetype block is never reached. We do NOT
                # stop immediately here (bonds/constraints/exclusions come
                # AFTER [ atoms ] in every itp this fork uses), only once a
                # SECOND [ moleculetype ] appears -- see below.
                pass
            if new_section == "moleculetype" and nrexcl is not None:
                # A second moleculetype block starting -- stop, everything
                # needed (atoms, nrexcl, bonds, constraints, exclusions) was
                # already collected from the first one.
                finished = True
                break
            section = new_section
            continue

        tokens = line.split()

        if section == "moleculetype":
            nrexcl = int(tokens[1])
            continue

        if section == "atoms":
            n_atoms += 1
            continue

        if section == "bonds":
            i, j = int(tokens[0]) - 1, int(tokens[1]) - 1
            graph_edges.add(frozenset((i, j)))
            continue

        if section == "constraints":
            i, j = int(tokens[0]) - 1, int(tokens[1]) - 1
            funct = int(tokens[2]) if len(tokens) > 2 else 1
            # GROMACS manual: constraint funct 1 generates exclusions like a
            # bond; funct 2 does not. This itp only ever uses funct 1 (its
            # side-chain ring constraints), but handle both correctly.
            if funct == 1:
                graph_edges.add(frozenset((i, j)))
            continue

        if section == "exclusions":
            atoms = [int(t) - 1 for t in tokens]
            anchor = atoms[0]
            for other in atoms[1:]:
                explicit_exclusion_pairs.add(frozenset((anchor, other)))
            continue

        # Any other section ([ angles ], [ dihedrals ], [ position_restraints ],
        # ...) is irrelevant to exclusions -- ignored.

    if nrexcl is None:
        raise ValueError(f"{peptide_itp}: no [ moleculetype ] nrexcl found")
    if n_atoms == 0:
        raise ValueError(f"{peptide_itp}: no [ atoms ] found")

    return n_atoms, nrexcl, graph_edges, explicit_exclusion_pairs


def build_local_exclusion_matrix(peptide_itp, defined_symbols=frozenset()):
    """(n_atoms x n_atoms) boolean matrix, True where GROMACS itself would
    exclude that pair's nonbonded LJ interaction (including the diagonal,
    for completeness -- self-pairs never arise in compute_group_base_energies
    anyway). BFS out to nrexcl bonds/constraints away, unioned with the
    itp's explicit [ exclusions ] entries. See parse_itp_topology_graph for
    the full derivation and its gmx-dump verification.
    """
    n_atoms, nrexcl, graph_edges, explicit_pairs = parse_itp_topology_graph(
        peptide_itp, defined_symbols=defined_symbols
    )

    adjacency = [set() for _ in range(n_atoms)]
    for edge in graph_edges:
        i, j = tuple(edge)
        adjacency[i].add(j)
        adjacency[j].add(i)

    excluded = onp.zeros((n_atoms, n_atoms), dtype=bool)
    for i in range(n_atoms):
        excluded[i, i] = True
        frontier = {i}
        visited = {i}
        for _ in range(nrexcl):
            next_frontier = set()
            for node in frontier:
                for neighbor in adjacency[node]:
                    if neighbor not in visited:
                        next_frontier.add(neighbor)
                        visited.add(neighbor)
            if not next_frontier:
                break
            for node in next_frontier:
                excluded[i, node] = True
                excluded[node, i] = True
            frontier = next_frontier

    for pair in explicit_pairs:
        i, j = tuple(pair)
        excluded[i, j] = True
        excluded[j, i] = True

    return excluded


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


def build_peptide_molecule_ids(peptide_atoms, peptide_itp):
    """Molecule index (0-based) for each atom in peptide_atoms, in peptide_atoms'
    own iteration order. Relies on GROMACS's standard convention that a repeated
    molecule type's N copies are laid out as N consecutive, identically-sized
    blocks in .gro/.tpr atom order (guaranteed by grompp's [molecules] section)
    -- the SAME assumption build_system_atom_type_indices above already makes
    and validates (its "ordering does not match the peptide .itp" check), so
    this isn't a new risk, just the same fact used for a second purpose.

    Added 2026-08-14 while wiring up the backbone_backbone group: get_fragment_ids
    above only has bonds/molnums/resindices to fall back on, and a bare .gro
    topology (no bonds, no molnums) forces it down to per-RESIDUE granularity.
    For a single-residue peptide that's still per-molecule and harmless; for a
    multi-residue one (FF is a Phe-Phe dipeptide, 2 residues/molecule) it cannot
    tell a same-molecule cross-residue pair (e.g. the two backbone beads of one
    molecule, directly bonded) from a genuine intermolecular one. Caught via a
    direct check against real data: the wrongly-included same-molecule BB-BB
    pair (bonded, ~0.34 nm) alone moved backbone_backbone's mean energy to
    +2942 kJ/mol, versus -14 to -212 kJ/mol for the four existing groups.
    """
    atoms_per_molecule = len(read_peptide_atom_records(peptide_itp))
    n_peptide_atoms = peptide_atoms.n_atoms
    if atoms_per_molecule == 0 or n_peptide_atoms % atoms_per_molecule != 0:
        return None
    return onp.arange(n_peptide_atoms, dtype=onp.int32) // atoms_per_molecule


def build_peptide_local_index_within_molecule(peptide_atoms, peptide_itp):
    """Companion to build_peptide_molecule_ids: each atom's position (0-based)
    WITHIN its own molecule, in peptide_atoms' own iteration order -- e.g. for
    an 8-atom-per-molecule peptide, [0,1,...,7, 0,1,...,7, ...]. Used to index
    into the (n_atoms_per_molecule x n_atoms_per_molecule) local exclusion
    matrix from build_local_exclusion_matrix (plan_FF_PMF.md Part XIII "S0").
    Same layout assumption as build_peptide_molecule_ids (consecutive,
    identically-sized per-molecule blocks); returns None under the same
    condition, for the same reason.
    """
    atoms_per_molecule = len(read_peptide_atom_records(peptide_itp))
    n_peptide_atoms = peptide_atoms.n_atoms
    if atoms_per_molecule == 0 or n_peptide_atoms % atoms_per_molecule != 0:
        return None
    return onp.arange(n_peptide_atoms, dtype=onp.int32) % atoms_per_molecule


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

    # get_fragment_ids falls back to per-RESIDUE ids when the analysis topology
    # (a bare .gro) has neither bonds nor molnums -- correct for a one-residue
    # peptide, wrong for a multi-residue one (FF's 2 residues/molecule), where
    # it cannot tell a same-molecule cross-residue pair from a genuine
    # intermolecular one. Override with proper per-molecule ids wherever the
    # peptide's own repeat-block structure lets us derive them (see
    # build_peptide_molecule_ids); fall back to the residue-level ids
    # otherwise, with a loud warning rather than a silent wrong answer.
    fragment_ids = get_fragment_ids(system_atoms)
    peptide_molecule_ids = build_peptide_molecule_ids(peptide_atoms, peptide_itp)
    peptide_local_index_within_molecule = build_peptide_local_index_within_molecule(peptide_atoms, peptide_itp)
    if peptide_molecule_ids is not None:
        peptide_local_indices = get_local_indices(system_atoms, peptide_atoms)
        fragment_ids = fragment_ids.copy()
        fragment_ids[peptide_local_indices] = peptide_molecule_ids + int(fragment_ids.max()) + 1
    else:
        print(
            f"WARNING: could not derive per-molecule peptide fragment ids from {peptide_itp} "
            "(peptide atom count does not divide evenly by the .itp's atom count) -- falling back "
            "to get_fragment_ids's residue-level grouping, which misclassifies same-molecule "
            "cross-residue pairs as intermolecular for any multi-residue peptide."
        )

    # Topology-exact intramolecular exclusion (plan_FF_PMF.md Part XIII "S0",
    # 2026-08-16). local_exclusion_matrix[a, b] is True iff GROMACS itself
    # would exclude the nonbonded LJ interaction between local positions a
    # and b WITHIN one molecule (bonds/constraints out to nrexcl, plus the
    # itp's explicit [ exclusions ]) -- verified byte-for-byte against
    # `gmx dump`'s own excls[] output before this was wired in. Only
    # meaningful together with local_index_within_molecule, which maps a
    # system_atoms-local peptide atom index to its 0..(n_atoms_per_molecule-1)
    # position; -1 for non-peptide (water) atoms, since exclusions never
    # apply across a peptide-water pair and this value is only ever looked
    # up when both sides of a pair are already known to be peptide atoms
    # (compute_group_base_energies's is_peptide_peptide groups).
    local_exclusion_matrix = build_local_exclusion_matrix(peptide_itp)
    local_index_within_molecule = onp.full(system_atoms.n_atoms, -1, dtype=onp.int32)
    if peptide_local_index_within_molecule is not None:
        peptide_local_indices_for_excl = get_local_indices(system_atoms, peptide_atoms)
        local_index_within_molecule[peptide_local_indices_for_excl] = peptide_local_index_within_molecule
    else:
        raise ValueError(
            f"Could not derive per-molecule local atom indices from {peptide_itp} for the "
            "topology-exact exclusion filter (peptide atom count does not divide evenly by the "
            "itp's atom count) -- this must succeed whenever build_peptide_molecule_ids does "
            "(same underlying computation), so this indicates a real, unexplained inconsistency."
        )

    selection_info = {
        "aromatic_indices": get_local_indices(system_atoms, aromatic_atoms),
        # Aligned element-wise with aromatic_indices (get_local_indices
        # iterates aromatic_atoms in aromatic_atoms's OWN order, same order
        # aromatic_atoms.names comes in) -- lets compute_contact_share_series
        # split the aromatic pool into SC1 / SC2,SC3 by NAME without ever
        # touching S_ring_indices/T_ring_indices (2026-08-20 extension).
        "aromatic_names": onp.asarray(aromatic_atoms.names),
        "backbone_indices": get_local_indices(system_atoms, backbone_atoms),
        "peptide_indices": get_local_indices(system_atoms, peptide_atoms),
        "water_indices": get_local_indices(system_atoms, water_atoms),
        "fragment_ids": fragment_ids,
        "local_exclusion_matrix": local_exclusion_matrix,
        "local_index_within_molecule": local_index_within_molecule,
        "n_peptide_atoms": int(peptide_atoms.n_atoms),
        "n_water_atoms": int(water_atoms.n_atoms),
        "analysis_topology": str(analysis_topology),
    }

    # --group-scheme split (plan SS15.4.2): only build S_ring_indices/
    # T_ring_indices -- and only require the peptide's ring beads to carry
    # an S/T size prefix -- when the ACTIVE scheme's GROUP_PAIR_SPECS
    # actually references them. A "lumped"-scheme run never touches this.
    referenced_pools = {pool for spec in GROUP_PAIR_SPECS.values() for pool in spec[:2]}
    if "S_ring" in referenced_pools or "T_ring" in referenced_pools:
        s_ring_local, t_ring_local = split_indices_by_bead_size_prefix(
            selection_info["aromatic_indices"], atom_type_indices, "aromatic (ring)"
        )
        selection_info["S_ring_indices"] = s_ring_local
        selection_info["T_ring_indices"] = t_ring_local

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


def _pull_coordinate_masked_prev_centroid(positions, box_dimensions, mol_a_indices, mol_b_indices, keep,
                                          group2_pbc_reference_atom):
    """The restrained coordinate for a non-default pull-coord1-dim (compute_pull_coordinate's dim)."""
    start_b = 0
    if group2_pbc_reference_atom is not None:
        hits = onp.where(onp.asarray(mol_b_indices) == int(group2_pbc_reference_atom) - 1)[0]
        if hits.size != 1:
            raise ValueError(
                f"pull_group2_pbcatom {group2_pbc_reference_atom} is not an atom of pull group 2 in these frames"
            )
        start_b = int(hits[0])
    n_frames = positions.shape[0]
    r_values = onp.empty(n_frames, dtype=onp.float64)
    previous_a = previous_b = None
    for frame_idx in range(n_frames):
        box = onp.asarray(box_dimensions[frame_idx, :3], dtype=onp.float64)
        pos = onp.asarray(positions[frame_idx], dtype=onp.float64)

        def centroid(atom_indices, previous, start):
            atom_positions = pos[atom_indices]
            reference = atom_positions[start] if previous is None else previous
            displacement = atom_positions - reference
            displacement -= box * onp.round(displacement / box)
            return reference + displacement.mean(axis=0)

        previous_a = centroid(mol_a_indices, previous_a, 0)
        previous_b = centroid(mol_b_indices, previous_b, start_b)
        delta = previous_b - previous_a
        delta -= box * onp.round(delta / box)
        r_values[frame_idx] = onp.linalg.norm(delta[keep]) / 10.0
    return r_values


def compute_pull_coordinate(positions, box_dimensions, selection_info, group1_n_molecules=1, group2_n_molecules=1,
                             group1_molecule_indices=None, group2_molecule_indices=None, axis_projection=None,
                             dim=None, group2_pbc_reference_atom=None):
    """r_i per frame: the geometric-centre (unweighted) distance between the
    two pull groups -- the same quantity GROMACS's pull-group-weights = 1/m_i
    biases (plan_FF_PMF.md SS6.4). Computed from the SAME position
    frames that carry the group energies, never read from pullx.xvg and
    zipped afterwards (a frame-alignment bug of exactly this kind was found
    in descriptor_metrics.py::load_descriptor_series, 2026-07-14 -- see
    update.md). Units: nm (positions/box are Angstrom).

    Every FF molecule (peptide) is the same size and written sequentially by
    martinize2/topol.top, so molecule identity is taken directly from atom
    order rather than MDAnalysis fragment/molnum detection (a .gro+.xtc
    Universe carries no bonds, so that falls back to per-RESIDUE grouping --
    wrong here, FF is a 2-residue dipeptide). group1_n_molecules/
    group2_n_molecules default to (1, 1) -- the dimer's original "first half
    is molA, second half is molB" split, reproduced exactly. Phase 8's
    80-mer target overrides them (1 puller molecule, 79 aggregate molecules)
    via the YAML's Dimer block, read in load_ff_targets and threaded through
    process_ff_sim.

    group1_molecule_indices/group2_molecule_indices (Phase 11, crystal-growth
    PMF): optional explicit lists of 0-indexed molecule ordinals (within the
    peptide selection, molecule size inferred the same way as above) that
    belong to each group -- for when group2 is ONE SPECIFIC named molecule
    rather than "everything after group1" (the dimer/80-mer's "first N
    molecules vs the rest" split cannot express "molecule to one specific
    lattice neighbour, ignoring the other 70 molecules in between"). When
    given, both must be given; group1_n_molecules/group2_n_molecules are
    still used to determine the total molecule count (and hence
    n_atoms_per_molecule), but no longer decide which atoms go in which
    group.

    axis_projection (Phase 11, crystal-growth PMF): default None reproduces
    the existing behaviour exactly -- the full 3-D minimum-image distance
    between centroids, |delta|. Phase 11's own umbrella coordinate is NOT
    this: it was built with GROMACS's pull-coord1-geometry = direction,
    vec = 0 0 1, pull-coord1-dim = N N Y (report.pdf Part VII), i.e. only the
    z-component of the (PBC-corrected) centroid displacement, signed, lateral
    motion excluded from the coordinate entirely. Passing axis_projection=2
    (the z-axis index) reproduces that exactly; only Phase 11 callers should
    ever pass it. Every existing caller (dimer, 80-mer) omits this argument
    and is therefore completely unaffected.

    dim (2026-09-15, the torus): GROMACS's pull-coord1-dim. None or "Y Y Y" leaves the
    path above byte-identical. Any other value drops the components flagged N AND unwraps
    each group against its previous frame's centroid, as pull-pbc-ref-prev-step-com does,
    starting group 2 from group2_pbc_reference_atom (GROMACS's 1-based pbcatom). The
    first-atom unwrap put up to 15 % of a torus window's frames on the wrong image.
    """
    peptide_indices = selection_info["peptide_indices"]
    n_molecules_total = group1_n_molecules + group2_n_molecules
    if peptide_indices.shape[0] % n_molecules_total != 0:
        raise ValueError(
            f"Expected peptide atom count divisible by group1_n_molecules+group2_n_molecules "
            f"({n_molecules_total}), got {peptide_indices.shape[0]}"
        )
    n_atoms_per_molecule = peptide_indices.shape[0] // n_molecules_total

    if group1_molecule_indices is not None or group2_molecule_indices is not None:
        assert group1_molecule_indices is not None and group2_molecule_indices is not None, (
            "group1_molecule_indices and group2_molecule_indices must both be given, or both omitted"
        )

        def gather(molecule_indices):
            molecule_indices = onp.asarray(molecule_indices, dtype=onp.int64)
            atom_offsets = (
                molecule_indices[:, None] * n_atoms_per_molecule
                + onp.arange(n_atoms_per_molecule)[None, :]
            ).reshape(-1)
            return peptide_indices[atom_offsets]

        mol_a_indices = gather(group1_molecule_indices)
        mol_b_indices = gather(group2_molecule_indices)
    else:
        n_group1_atoms = n_atoms_per_molecule * group1_n_molecules
        mol_a_indices = peptide_indices[:n_group1_atoms]
        mol_b_indices = peptide_indices[n_group1_atoms:]

    if dim is not None:
        dim_flags = str(dim).split()
        if len(dim_flags) != 3 or any(flag not in ("Y", "N") for flag in dim_flags):
            raise ValueError(f"dim must be three of Y/N, got {dim!r}")
        if dim_flags != ["Y", "Y", "Y"]:
            if axis_projection is not None:
                raise ValueError("dim and axis_projection cannot both be given")
            return _pull_coordinate_masked_prev_centroid(
                positions, box_dimensions, mol_a_indices, mol_b_indices,
                onp.array([flag == "Y" for flag in dim_flags]), group2_pbc_reference_atom,
            )

    n_frames = positions.shape[0]
    r_values = onp.empty(n_frames, dtype=onp.float64)
    for frame_idx in range(n_frames):
        box = onp.asarray(box_dimensions[frame_idx, :3], dtype=onp.float64)
        pos = onp.asarray(positions[frame_idx], dtype=onp.float64)

        def whole_centroid(atom_indices, pos=pos, box=box):
            atom_positions = pos[atom_indices]
            reference = atom_positions[0]
            displacement = atom_positions - reference
            displacement -= box * onp.round(displacement / box)
            return reference + displacement.mean(axis=0)

        centroid_a = whole_centroid(mol_a_indices)
        centroid_b = whole_centroid(mol_b_indices)
        delta = centroid_b - centroid_a
        delta -= box * onp.round(delta / box)
        if axis_projection is None:
            r_values[frame_idx] = onp.linalg.norm(delta) / 10.0
        else:
            r_values[frame_idx] = delta[axis_projection] / 10.0

    return r_values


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
    """Generic (pool, pool, is_peptide_peptide) pair-energy sum, driven by
    GROUP_PAIR_SPECS -- replaces the old hardcoded if/elif-per-group chain
    (plan SS15.4.2, report Part XIII S2). Behaviourally IDENTICAL to the
    pre-split code for every one of today's five groups: two rules only --
    (1) same pool on both sides (aromatic_aromatic, backbone_backbone, and
    under the split scheme S_ring_S_ring/T_ring_T_ring) dedupes with
    left < right, exactly like the old aromatic_aromatic/backbone_backbone
    branches; (2) different pools need no dedup at all, since the two index
    arrays are disjoint atom sets and capped_distance returns each pair once
    -- exactly like the old aromatic_backbone/aromatic_water/backbone_water
    branches. is_peptide_peptide groups additionally get a filter when
    --pair-scope intermolecular; water groups never do, exactly as before.

    2026-08-16 (plan_FF_PMF.md Part XIII "S0", report SS13.5) -- that filter
    is now the topology's own exclusion list, not "same molecule -> always
    excluded". A pair in DIFFERENT molecules is always kept (unchanged). A
    pair in the SAME molecule is now excluded only if GROMACS's own bonded
    topology (nrexcl bonds/constraints away, or an explicit [ exclusions ]
    entry) actually excludes it -- verified byte-for-byte against `gmx
    dump`'s own excls[] output before this was wired in (update.md
    2026-08-16). The OLD "same molecule -> always excluded" rule was
    provably too broad: for this fork's own FF dipeptide, GROMACS does NOT
    exclude every intramolecular pair -- e.g. residue 1's side-chain bead
    against residue 2's backbone bead is a real, non-excluded, non-bonded
    contact that GROMACS includes in the actual simulated energy every
    frame, whether the molecule is isolated or in a crowd. The old rule
    silently dropped that contribution from the aromatic_backbone group
    entirely (never counted anywhere, not even in the "everything else"
    correction term as a properly theta-scaling quantity), which is exactly
    the "over-correction" report Part XIII measured (~10.85 kJ/mol
    discarded on average across the 39-window dimer dataset).

    Distances are recomputed via calc_bonds AFTER capped_distance's neighbor
    search, rather than trusting capped_distance's own returned distances
    directly. Found while validating V1 additivity (plan SS15.7) --
    MDAnalysis's capped_distance gives distances for the SAME physical pair
    that differ at the ~1e-6 relative level depending on whether the pair
    was found via a self-array search (e.g. the old single aromatic_aromatic
    call) or a smaller sub-pool/cross-pool search (e.g. the split scheme's
    S_ring-T_ring call) -- not floating-point roundoff (~1e-15), a real
    difference between its internal self- and bipartite-search code paths.
    Because LJ's r^-12 term amplifies a relative distance error by roughly
    12x, this alone broke split/lumped additivity at ~2e-6 relative, well
    outside V1's 1e-9 tolerance. calc_bonds is a single deterministic
    function of (position_i, position_j, box) -- calling it uniformly after
    neighbor detection, for every group under every scheme, guarantees the
    energy of a given physical pair no longer depends on which pool search
    happened to find it. Verified this recovers exact (<1e-9) additivity;
    negligible effect on already-completed lumped-scheme runs (only their
    two self-pair groups, aromatic_aromatic and backbone_backbone, are
    touched at all, and only at the ~1e-6 relative level in individual pair
    distances -- undetectable in any reported PMF depth or loss value).
    """
    from MDAnalysis.lib.distances import capped_distance, calc_bonds

    cutoff_angstrom = 10.0 * args["lj_cutoff_nm"]
    atom_type_indices = onp.asarray(atom_type_indices, dtype=onp.int32)
    fragment_ids = onp.asarray(selection_info["fragment_ids"], dtype=onp.int32)
    local_exclusion_matrix = onp.asarray(selection_info["local_exclusion_matrix"], dtype=bool)
    local_index_within_molecule = onp.asarray(selection_info["local_index_within_molecule"], dtype=onp.int32)

    group_energy_columns = []
    contact_stats = {}

    for group_name in GROUP_ORDER:
        left_pool_name, right_pool_name, is_peptide_peptide = GROUP_PAIR_SPECS[group_name]
        left_pool_indices = selection_info[POOL_SELECTION_KEY[left_pool_name]]
        right_pool_indices = selection_info[POOL_SELECTION_KEY[right_pool_name]]
        same_pool = left_pool_name == right_pool_name

        frame_energies = []
        frame_contacts = []

        for frame_idx in range(positions.shape[0]):
            frame_positions = onp.asarray(positions[frame_idx], dtype=onp.float64)
            box = onp.asarray(box_dimensions[frame_idx], dtype=onp.float64)

            rel_pairs, distances = capped_distance(
                frame_positions[left_pool_indices],
                frame_positions[right_pool_indices],
                max_cutoff=cutoff_angstrom,
                box=box,
                return_distances=True,
            )
            if len(rel_pairs) == 0:
                left_indices = onp.asarray([], dtype=onp.int32)
                right_indices = onp.asarray([], dtype=onp.int32)
                distances = onp.asarray([], dtype=onp.float64)
            else:
                left_indices = left_pool_indices[rel_pairs[:, 0]]
                right_indices = right_pool_indices[rel_pairs[:, 1]]
                if same_pool:
                    keep_mask = left_indices < right_indices
                else:
                    keep_mask = onp.ones(len(left_indices), dtype=onp.bool_)
                if is_peptide_peptide and args["pair_scope"] == "intermolecular":
                    # Topology-exact exclusion (Part XIII "S0"): keep a pair
                    # unless it is in the SAME molecule AND that molecule's
                    # own bonded topology excludes it. A different-molecule
                    # pair is always kept, exactly as before.
                    same_molecule = fragment_ids[left_indices] == fragment_ids[right_indices]
                    local_i = local_index_within_molecule[left_indices]
                    local_j = local_index_within_molecule[right_indices]
                    topologically_excluded = same_molecule & local_exclusion_matrix[local_i, local_j]
                    keep_mask &= ~topologically_excluded
                left_indices = left_indices[keep_mask]
                right_indices = right_indices[keep_mask]
                if len(left_indices) > 0:
                    # Canonical recomputation -- see the docstring above.
                    distances = calc_bonds(
                        frame_positions[left_indices], frame_positions[right_indices], box=box
                    )
                else:
                    distances = onp.asarray([], dtype=onp.float64)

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
    """Boolean (n_bead_types x n_bead_types) epsilon-scaling mask per group in
    GROUP_ORDER, driven generically by GROUP_PAIR_SPECS (plan SS15.4.3) --
    behaviourally identical to the pre-split hardcoded version for all five
    lumped groups. Nearly free either way, since these are bead-TYPE x
    bead-TYPE matrices (<= a few hundred entries), not per-atom.
    """
    n_bead_types = len(utils.bead_types)
    water_types = [type_name for type_name in water_types if type_name in utils.bead_type_to_idx]
    if not water_types:
        raise ValueError("No valid water bead types were found for the selected force field")

    pool_type_names = build_pool_type_names(aromatic_types, backbone_types, water_types)
    pool_indices = {
        pool: [utils.bead_type_to_idx[type_name] for type_name in names]
        for pool, names in pool_type_names.items()
    }

    masks = {}
    for group_name in GROUP_ORDER:
        left_pool_name, right_pool_name, _ = GROUP_PAIR_SPECS[group_name]
        mask = onp.zeros((n_bead_types, n_bead_types), dtype=onp.bool_)
        left_idx = pool_indices[left_pool_name]
        right_idx = pool_indices[right_pool_name]
        mask[onp.ix_(left_idx, right_idx)] = True
        mask[onp.ix_(right_idx, left_idx)] = True
        masks[group_name] = mask

    # V2 gate (plan SS15.4.3/SS15.7): the masks MUST be pairwise disjoint --
    # apply_group_scales_to_epsilons applies them in sequence with
    # jnp.where, so an overlap would silently let the later group overwrite
    # (not multiply with) the earlier one's scaling.
    group_names = list(masks.keys())
    for i in range(len(group_names)):
        for j in range(i + 1, len(group_names)):
            if (masks[group_names[i]] & masks[group_names[j]]).any():
                raise AssertionError(
                    f"Group masks {group_names[i]!r} and {group_names[j]!r} overlap -- every pair of "
                    "group masks must be pairwise disjoint (see apply_group_scales_to_epsilons)."
                )
    return masks


def compute_contact_share_series(positions, box_dimensions, selection_info, args, cutoff_nm=0.65):
    """Intermolecular SC<->BB contact share, logged every iteration at WEIGHT
    ZERO (plan_FF_PMF.md SS3.4/SS7.3 item 8). Measured and rejected as a
    dimer-stage loss term (FINDINGS-2026-08-08-dimer-pmf-preflight.md SS7):
    Martini 2.1-E and stock Martini 3 have the same dimer contact composition
    (0.2690 vs 0.2712), so there is no target to fit at this scale. Kept as a
    diagnostic and the bridge to the many-body (monomer-detachment) stage.

    Classification follows the campaign's own definition (RESULTS.md Task
    D-matched): any intermolecular bead pair within 0.65 nm, SC-SC / SC-BB /
    BB-BB. NOT the same cutoff as the LJ group energies (1.1 nm).

    2026-08-20 extension (analyses/contact_share_analysis.py, code_changes.md
    same date): also returns the SAME six site-pair counts that engine
    computes (SC1_SC1, SC1_SC23, SC23_SC23, SC1_BB, SC23_BB, BB_BB) as a
    second diagnostic, at weight zero exactly like sc_sc/sc_bb/bb_bb above --
    these are DIAGNOSTICS ONLY, never read by loss_fn. sc_sc/sc_bb/bb_bb and
    sc_bb_share are computed by the ORIGINAL, UNCHANGED code above (still the
    only thing loss_fn's caller ever touches) so they stay byte-identical;
    the six-pair split is a set of ADDITIONAL, independent capped_distance
    calls below, not a refactor of the original ones -- this avoids even the
    hypothetical risk of the sub-pool-vs-whole-pool capped_distance floating
    point difference (compute_group_base_energies's own docstring, Part XIII)
    ever flipping a boundary-case inclusion and silently moving the logged
    sc_bb_share. The SC1 / SC2,SC3 pools are built FROM ATOM NAMES
    (selection_info["aromatic_names"], aligned with aromatic_indices by
    load_selected_reference_data) -- NOT from selection_info["S_ring_indices"]/
    ["T_ring_indices"], which are only populated when the active
    GROUP_PAIR_SPECS references them (see the comment at this module's
    POOL_SELECTION_KEY, ~line 145), so a --group-scheme lumped run would
    silently log nothing for this diagnostic if it relied on those.
    """
    from MDAnalysis.lib.distances import capped_distance

    cutoff_angstrom = 10.0 * cutoff_nm
    aromatic_indices = selection_info["aromatic_indices"]
    backbone_indices = selection_info["backbone_indices"]
    fragment_ids = onp.asarray(selection_info["fragment_ids"], dtype=onp.int32)

    def intermolecular_pair_count(left_pool, right_pool, self_pair):
        rel_pairs = capped_distance(
            frame_positions[left_pool],
            frame_positions[right_pool],
            max_cutoff=cutoff_angstrom,
            box=box,
            return_distances=False,
        )
        if len(rel_pairs) == 0:
            return 0
        left_idx = left_pool[rel_pairs[:, 0]]
        right_idx = right_pool[rel_pairs[:, 1]]
        keep = fragment_ids[left_idx] != fragment_ids[right_idx]
        if self_pair:
            keep &= left_idx < right_idx
        return int(keep.sum())

    aromatic_names = onp.asarray(selection_info["aromatic_names"])
    s_ring_indices = aromatic_indices[aromatic_names == "SC1"]
    t_ring_indices = aromatic_indices[(aromatic_names == "SC2") | (aromatic_names == "SC3")]
    six_pair_pools = {
        "SC1_SC1":   (s_ring_indices, s_ring_indices, True),
        "SC1_SC23":  (s_ring_indices, t_ring_indices, False),
        "SC23_SC23": (t_ring_indices, t_ring_indices, True),
        "SC1_BB":    (s_ring_indices, backbone_indices, False),
        "SC23_BB":   (t_ring_indices, backbone_indices, False),
        "BB_BB":     (backbone_indices, backbone_indices, True),
    }

    sc_sc, sc_bb, bb_bb = [], [], []
    six_pair_series = {token: [] for token in six_pair_pools}
    for frame_idx in range(positions.shape[0]):
        frame_positions = onp.asarray(positions[frame_idx], dtype=onp.float64)
        box = onp.asarray(box_dimensions[frame_idx], dtype=onp.float64)
        sc_sc.append(intermolecular_pair_count(aromatic_indices, aromatic_indices, self_pair=True))
        sc_bb.append(intermolecular_pair_count(aromatic_indices, backbone_indices, self_pair=False))
        bb_bb.append(intermolecular_pair_count(backbone_indices, backbone_indices, self_pair=True))
        for token, (left_pool, right_pool, self_pair) in six_pair_pools.items():
            six_pair_series[token].append(intermolecular_pair_count(left_pool, right_pool, self_pair))

    sc_sc = onp.asarray(sc_sc, dtype=onp.float64)
    sc_bb = onp.asarray(sc_bb, dtype=onp.float64)
    bb_bb = onp.asarray(bb_bb, dtype=onp.float64)
    total = sc_sc + sc_bb + bb_bb
    share = onp.where(total > 0, sc_bb / onp.maximum(total, 1.0), 0.0)

    six_pair_series = {token: onp.asarray(v, dtype=onp.float64) for token, v in six_pair_series.items()}
    six_pair_total = sum(six_pair_series.values())
    six_pair_share = {
        token: onp.where(six_pair_total > 0, counts / onp.maximum(six_pair_total, 1.0), 0.0)
        for token, counts in six_pair_series.items()
    }

    return {
        "sc_sc": sc_sc, "sc_bb": sc_bb, "bb_bb": bb_bb, "sc_bb_share": share,
        "six_pair_counts": six_pair_series, "six_pair_share": six_pair_share,
    }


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
    # 'lm' never reaches here: run() builds no optax transformation for it and takes
    # its own lm_step() branch instead (the Gauss-Newton step needs the residual
    # JACOBIAN, which optax's (grads, state, params) interface cannot carry).
    # Guarded explicitly so a future caller that forgets gets a clear error rather
    # than a silent fallback to some other rule.
    if optimizer_type == "lm":
        raise ValueError(
            "optimizer_type 'lm' is handled by run()'s own lm_step(), not by optax; "
            "choose_optimizer must not be called for it."
        )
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


def format_window_name(centre):
    """0.30 -> "w0p30", 1.05 -> "w1p05" -- matches the frozen-bank naming in
    PMF_prework/before_the_optimizer/published_bead_swaps/umbrella_windows/*/windows/_frames/.
    """
    return "w" + f"{centre:.2f}".replace(".", "p")


def load_dimer_reference(reference_path, grid_fit):
    """Load the target w(r) curve + per-bin tolerance from the .npz built by
    build_dimer_target.py (Phase 2). Schema: r_fit, w_target, tolerance_kJ,
    all on the SAME grid the loss is evaluated on (plan SS4.1/SS7.4).
    """
    data = onp.load(reference_path)
    r_fit = onp.asarray(data["r_fit"], dtype=onp.float64)
    if r_fit.shape != grid_fit.shape or not onp.allclose(r_fit, grid_fit, atol=1e-6):
        raise ValueError(
            f"Reference grid in {reference_path} does not match the configured fit grid "
            f"({r_fit.tolist()} vs {grid_fit.tolist()})"
        )
    return {
        "w_target": jnp.asarray(data["w_target"], dtype=jnp.float64),
        "tolerance": jnp.asarray(data["tolerance_kJ"], dtype=jnp.float64),
    }


def resolve_scale_bounds(scale_lo, scale_hi, previous_params_path=None):
    """The optional hard bounds on every multiplier s_g: (lo, hi, log_lo, log_hi, inherited).

    ⚑ No bound by default since 2026-09-14 (user; important.md Q147). The [0.70, 1.60] box of
    plan_FF_PMF.md SS5.2 was one published bead set widened by judgment, and it was never
    re-derived for the nine-group split. None means no bound on that side, and so do
    --scale-lo 0 and --scale-hi inf. The clip then runs against -inf/+inf, which returns every
    finite value unchanged, and bounds_hit.txt stays all False.

    A --continue-opt run keeps the bounds it was started with: a flag that is not given takes
    the value recorded in the run's own log/params.txt. An explicit flag always wins.
    """
    inherited = []
    if previous_params_path is not None and Path(previous_params_path).is_file():
        recorded = {}
        for line in Path(previous_params_path).read_text().splitlines():
            key, sep, value = line.partition(": ")
            if sep and key in ("scale_lo", "scale_hi"):
                recorded[key] = value.strip()
        if scale_lo is None and recorded.get("scale_lo", "None") != "None":
            scale_lo = float(recorded["scale_lo"])
            inherited.append("scale_lo")
        if scale_hi is None and recorded.get("scale_hi", "None") != "None":
            scale_hi = float(recorded["scale_hi"])
            inherited.append("scale_hi")
    scale_lo = None if scale_lo is None else float(scale_lo)
    scale_hi = None if scale_hi is None else float(scale_hi)
    log_scale_lo = float(onp.log(scale_lo)) if scale_lo is not None and scale_lo > 0.0 else float("-inf")
    log_scale_hi = float(onp.log(scale_hi)) if scale_hi is not None and onp.isfinite(scale_hi) else float("inf")
    if not log_scale_lo < log_scale_hi:
        raise ValueError(f"--scale-lo {scale_lo} must be below --scale-hi {scale_hi}")
    return scale_lo, scale_hi, log_scale_lo, log_scale_hi, inherited


def load_ff_targets(targets_dir, args):
    target_fpaths = [fpath for fpath in Path(targets_dir).glob("**/*") if fpath.suffix == ".yaml"]
    if not target_fpaths:
        raise ValueError(f"No .yaml target files were found in {targets_dir}")

    n_dimer_targets = 0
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
            dimer_block = temp_data.get("Dimer")
            if dimer_block is None:
                raise ValueError(f"Missing Dimer target block for {system_name} at {temp_key} in {target_fpath}")

            sim_block = dict(base_sim_block)
            sim_block.update(temp_data.get("Simulation", {}))

            template_dir = resolve_path(target_fpath.parent, sim_block["template_dir"])
            topology_path = resolve_path(template_dir, sim_block["topology"])
            index_path = resolve_path(template_dir, sim_block["index"])
            peptide_itp_path = resolve_path(template_dir, sim_block["peptide_itp"])
            window_bank_dir = resolve_path(template_dir, sim_block["window_bank"])
            window_bank_reverse_dir = None
            if sim_block.get("window_bank_reverse"):
                candidate = resolve_path(template_dir, sim_block["window_bank_reverse"])
                if candidate.is_dir():
                    window_bank_reverse_dir = candidate

            if not template_dir.is_dir():
                raise ValueError(f"Template directory does not exist: {template_dir}")
            for required_path in (topology_path, index_path, peptide_itp_path):
                if not required_path.exists():
                    raise ValueError(f"Required target input does not exist: {required_path}")
            if not window_bank_dir.is_dir():
                raise ValueError(f"Frozen starting-structure bank does not exist: {window_bank_dir}")

            include_files = parse_include_filenames(topology_path)
            for include_name in include_files:
                include_path = resolve_path(template_dir, include_name)
                if not include_path.exists():
                    raise ValueError(f"Topology include does not exist: {include_path}")

            r_min = float(args.get("r_min", 0.30))
            r_max = float(args.get("r_max", 1.80))
            window_spacing = float(args.get("window_spacing", 0.05))
            if "window_centres" in dimer_block:
                window_centres = [round(float(c), 4) for c in dimer_block["window_centres"]]
            else:
                n_windows = int(round((r_max - r_min) / window_spacing)) + 1
                window_centres = [round(r_min + i * window_spacing, 4) for i in range(n_windows)]

            windows = []
            for centre in window_centres:
                window_name = format_window_name(centre)
                start_gro = window_bank_dir / f"{window_name}.gro"
                if not start_gro.exists():
                    raise ValueError(f"Missing frozen starting structure for window {window_name}: {start_gro}")
                reverse_gro = None
                if window_bank_reverse_dir is not None:
                    candidate = window_bank_reverse_dir / f"{window_name}.gro"
                    if candidate.exists():
                        reverse_gro = candidate
                windows.append({"name": window_name, "r0": centre, "start_gro": start_gro, "reverse_gro": reverse_gro})

            fit_lo, fit_hi = dimer_block.get("fit_range_nm", [0.45, 1.45])
            grid_spacing = float(dimer_block.get("grid_spacing_nm", 0.05))
            grid_fit = onp.round(onp.arange(float(fit_lo), float(fit_hi) + 1e-9, grid_spacing), 4)
            plateau_lo, plateau_hi = dimer_block.get("plateau_range_nm", [1.50, 1.75])

            # umbrella_integration_pmf must be evaluated on a grid that covers
            # the plateau reference range as well as the fit range -- its
            # plateau_reference() step averages w_raw over [plateau_lo,
            # plateau_hi] to fix the additive constant, and if the grid never
            # reaches that far (e.g. the fit-only grid_fit, which stops at
            # fit_hi=1.45 while the plateau starts at 1.50) that average is
            # over zero points, i.e. NaN, silently poisoning every downstream
            # quantity. grid_wide spans window_centres/fit/plateau combined;
            # grid_fit is an exact subset of it (same spacing, same origin),
            # so fit_grid_mask below slices the wide result back down to the
            # fit-range points pmf_residual/w_target actually compare against.
            grid_wide_lo = min(float(fit_lo), float(plateau_lo), float(window_centres[0]))
            grid_wide_hi = max(float(fit_hi), float(plateau_hi), float(window_centres[-1]))
            grid_wide = onp.round(onp.arange(grid_wide_lo, grid_wide_hi + 1e-9, grid_spacing), 4)
            fit_grid_mask = (grid_wide >= float(fit_lo) - 1e-9) & (grid_wide <= float(fit_hi) + 1e-9)
            if fit_grid_mask.sum() != len(grid_fit):
                raise ValueError(
                    f"grid_wide's fit-range slice ({fit_grid_mask.sum()} points) does not match "
                    f"grid_fit ({len(grid_fit)} points) -- grid_spacing must divide both fit_range_nm "
                    "and the window/plateau bounds evenly."
                )

            # The geometric-centre pull weights come from THIS target's own
            # topology, not from a constant (see geometric_centre_pull_weights).
            # A per-target YAML override wins over both.
            per_molecule_pull_weights = dimer_block.get("pull_group_weights") or \
                resolve_pull_weights(peptide_itp_path,
                                     template_dir / NONBONDED_FILE_NAME,
                                     label=f"{system_name} {temp_key}")

            reference_path = resolve_path(template_dir, dimer_block["reference"])
            if not reference_path.exists():
                raise ValueError(f"Missing Dimer reference curve: {reference_path}")
            reference_data = load_dimer_reference(reference_path, grid_fit)

            # CLI --drift-lambda-* flags are the fallback default for any group
            # the YAML's Drift block does not name explicitly (plan SS8.2).
            # Under --group-scheme split, compute_drift_lambda_defaults()
            # divides each split group's lambda by its parent's child count
            # (plan SS15.5) -- reduces to exactly this five-entry dict under
            # "lumped" (every parent has exactly one child, itself).
            drift_cli_defaults = compute_drift_lambda_defaults(args)
            drift_block = temp_data.get("Drift", {})
            drift_lambda = {
                group_name: float(drift_block.get(group_name, drift_cli_defaults[group_name]))
                for group_name in GROUP_ORDER
            }
            # ⚑ Informational only. No code has ever enforced a YAML "Bounds" block: the clip in
            # run() reads --scale-lo/--scale-hi alone (resolve_scale_bounds). None when neither names one.
            bounds_block = temp_data.get("Bounds", {"lo": args.get("scale_lo"), "hi": args.get("scale_hi")})

            # Per-system window length (Task 3, code_changes.md 2026-08-12):
            # optional Dimer-block overrides, falling back to the CLI's
            # single global value when a YAML omits them. Before this fix
            # there was exactly one enclosing-scope n_steps_per_sim/
            # n_eq_steps_per_sim/sample_every shared by every system, so
            # Phase 8's 11x-slower 80-mer forced the dimer down to its own
            # 2.5 ns / 126-frame length too (measured: dimer depth
            # resample-to-resample scatter 1.53 kJ/mol there vs 0.13 in
            # dimer-4p-200iter-adagrad's (formerly phase6c-dimer-4p-200iter) own 20 ns / 1001-frame windows).
            system_n_eq_steps = int(dimer_block.get("n_eq_steps_per_sim", args.get("n_eq_steps_per_sim", 100000)))
            system_n_steps = int(dimer_block.get("n_steps_per_sim", args.get("n_steps_per_sim", 1000000)))
            system_sample_every = int(dimer_block.get("sample_every", args.get("sample_every", 1000)))
            if system_n_steps % system_sample_every != 0:
                raise ValueError(
                    f"{system_name} at {temp_key}K: n_steps_per_sim ({system_n_steps}) is not a "
                    f"multiple of sample_every ({system_sample_every})"
                )
            system_n_ref_states = system_n_steps // system_sample_every

            target_info.setdefault(system_name, {})[temperature] = {
                "Dimer": {
                    "windows": windows,
                    "umbrella_k": float(dimer_block.get("umbrella_k", 1000.0)),
                    "n_eq_steps_per_sim": system_n_eq_steps,
                    "n_steps_per_sim": system_n_steps,
                    "sample_every": system_sample_every,
                    "n_ref_states": system_n_ref_states,
                    "grid_fit": jnp.asarray(grid_fit, dtype=jnp.float64),
                    "grid_wide": jnp.asarray(grid_wide, dtype=jnp.float64),
                    "fit_grid_mask": jnp.asarray(fit_grid_mask),
                    "fit_lo": float(fit_lo),
                    "fit_hi": float(fit_hi),
                    "plateau_lo": float(plateau_lo),
                    "plateau_hi": float(plateau_hi),
                    "huber_delta": float(dimer_block.get("huber_delta", 3.0)),
                    "gamma": resolve_pmf_gamma(grid_fit, dimer_block, args, system_name)[0],
                    "w_target": reference_data["w_target"],
                    "tolerance": reference_data["tolerance"],
                    "reference_label": dimer_block.get("reference_label", "martini21E"),
                    "weight": float(dimer_block.get("weight", 1.0)),
                    # Pull-group setup: defaults reproduce the dimer's molA/molB
                    # single-molecule geometry byte-for-byte. Phase 8's 80-mer
                    # target overrides these four keys in its YAML (puller vs
                    # aggregate, an N-molecule weight repeat via
                    # pull_group2_n_molecules, and the POSRES/refcoord-scaling
                    # lines a restrained many-body box needs that a 2-molecule
                    # box does not).
                    "pull_group1_name": dimer_block.get("pull_group1_name", "molA"),
                    "pull_group1_n_molecules": int(dimer_block.get("pull_group1_n_molecules", 1)),
                    "pull_group1_weights": expand_pull_weights(
                        dimer_block.get("pull_group1_n_molecules", 1),
                        per_molecule_pull_weights,
                    ),
                    "pull_group2_name": dimer_block.get("pull_group2_name", "molB"),
                    "pull_group2_n_molecules": int(dimer_block.get("pull_group2_n_molecules", 1)),
                    "pull_group2_weights": expand_pull_weights(
                        dimer_block.get("pull_group2_n_molecules", 1),
                        per_molecule_pull_weights,
                    ),
                    "pull_group1_pbcatom": dimer_block.get("pull_group1_pbcatom"),
                    "pull_group2_pbcatom": dimer_block.get("pull_group2_pbcatom"),
                    "extra_mdp_lines": dimer_block.get("extra_mdp_lines", ""),
                    # Phase 11 (crystal-growth PMF) additions -- all four
                    # default to values that reproduce every pre-existing
                    # target's behaviour byte-for-byte (molecule-index split
                    # by count, "distance" geometry, "radial" jacobian).
                    "pull_group1_molecule_indices": dimer_block.get("pull_group1_molecule_indices"),
                    "pull_group2_molecule_indices": dimer_block.get("pull_group2_molecule_indices"),
                    "pull_geometry": dimer_block.get("pull_geometry", "distance"),
                    "pull_vec": dimer_block.get("pull_vec"),
                    # 2026-09-11, for the torus arm alone. All three defaults reproduce every
                    # pre-existing target byte-for-byte; see build_pull_block's own note for
                    # why a ring needs a ring-radius coordinate AND a flat-bottomed axial
                    # confinement, and for the two measurements that proved each in turn.
                    "pull_coord1_dim": dimer_block.get("pull_coord1_dim", "Y Y Y"),
                    "pull_axial_free": dimer_block.get("pull_axial_free"),
                    "pull_axial_dim": dimer_block.get("pull_axial_dim", "N Y N"),
                    "jacobian": dimer_block.get("jacobian", "radial"),
                },
                "Drift": drift_lambda,
                "Bounds": {side: (None if bounds_block.get(side) is None else float(bounds_block[side]))
                           for side in ("lo", "hi")},
            }
            sim_specs.setdefault(system_name, {})[temperature] = {
                "template_dir": template_dir,
                "topology": topology_path,
                "index": index_path,
                "peptide_itp": peptide_itp_path,
                "include_files": include_files,
                "temperature_label": format_temperature_label(temperature),
                "windows": windows,
            }
            system_temps.setdefault(system_name, []).append(temperature)
            n_dimer_targets += 1

    for system_name in system_temps:
        system_temps[system_name] = sorted(system_temps[system_name])

    # A --pmf-gamma-boost naming a system that does not exist would otherwise do nothing at
    # all, silently: resolve_pmf_gamma leaves every system it does not name uniform, so a
    # typo produces a run that looks fine and trains the weights it was meant to change.
    # Fail here instead, where the real system names are known.
    named = set(parse_pmf_gamma_boost((args or {}).get("pmf_gamma_boost", "")))
    unknown = sorted(named - set(system_temps))
    if unknown:
        raise ValueError(
            f"--pmf-gamma-boost names system(s) {unknown} that this target does not define. "
            f"Known systems: {sorted(system_temps)}"
        )

    return target_info, system_temps, sim_specs, n_dimer_targets


def run(args):
    # Must run before anything else -- including ray.init() a few lines down
    # -- so every module-level consumer of GROUP_ORDER/GROUP_PAIR_SPECS/
    # GROUP_PARENT (in this process and in every Ray worker) sees the
    # requested scheme (plan SS15.4.1, configure_group_scheme's docstring).
    configure_group_scheme(args.get("group_scheme", "lumped"), args.get("include_water_water", False))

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

    if args["contact_weight"] != 0.0:
        # Measured and rejected at the dimer stage (FINDINGS-2026-08-08-dimer-pmf-preflight.md
        # SS7): Martini 2.1-E and stock Martini 3 have the SAME dimer SC<->BB
        # contact share (0.2690 vs 0.2712) -- there is no target to fit, and a
        # nonzero weight would push against the Route-A direction. The
        # observable is still computed and logged every iteration.
        raise ValueError(
            "--contact-weight must stay 0.0 at the dimer stage (measured and rejected, "
            "see FINDINGS-2026-08-08-dimer-pmf-preflight.md SS7); it belongs to the "
            "many-body (monomer-detachment) stage instead."
        )

    target_info, system_temps, sim_specs, n_dimer_targets = load_ff_targets(args["targets_dir"], args)
    if n_dimer_targets <= 0:
        raise ValueError("At least one Dimer target is required")
    systems = list(system_temps.keys())

    # No enclosing-scope n_eq_steps_per_sim/n_steps_per_sim/sample_every/
    # n_ref_states here (Task 3, code_changes.md 2026-08-12): every
    # consumer now reads its own system's values out of
    # target_info[system_name][system_temp]["Dimer"], which load_ff_targets
    # populated from that system's YAML (falling back to the CLI's
    # --n-eq-steps-per-sim/--n-steps-per-sim/--sample-every only for a
    # system whose YAML omits them). A single shared local here is exactly
    # what silently coupled the dimer to the 80-mer's length in Phase 8.

    n_iters = args["n_iters"]
    learning_rate = args["lr"]
    min_neff_factor = args["min_neff_factor"]
    max_approx_iters = args["max_approx_iters"]
    window_concurrency = int(args["window_concurrency"])

    output_dir = Path(args["output_dir"])
    run_dir = output_dir / run_name
    analysis_dir = run_dir / "analysis"
    # Per-iteration Tier-C output (analysis/iterations/iterN/) sits alongside the
    # cross-iteration analysis/overview/ (2026-08-24 reorg -- analysis/ used to hold
    # iterN folders flat, sibling to overview/; see update.md 2026-08-24 cont. 8).
    iterations_dir = analysis_dir / "iterations"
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

    # Optional multiplier bounds (resolve_scale_bounds): none unless a flag gives one, and a resumed
    # run keeps the ones its own log/params.txt recorded. Resolved here, before params.txt is rewritten.
    scale_lo, scale_hi, log_scale_lo, log_scale_hi, inherited_bounds = resolve_scale_bounds(
        args["scale_lo"], args["scale_hi"], (log_dir / "params.txt") if continue_opt else None)
    args["scale_lo"], args["scale_hi"] = scale_lo, scale_hi
    print(f"multiplier bounds: [{'none' if scale_lo is None else scale_lo}, "
          f"{'none' if scale_hi is None else scale_hi}]"
          + (f", kept from this run's own log/params.txt ({', '.join(inherited_bounds)})"
             if inherited_bounds else ""), flush=True)

    loss_path = log_dir / "loss.txt"
    iter_params_path = log_dir / "iter_params.txt"
    resample_times_path = log_dir / "resample_times.txt"
    grads_path = log_dir / "grads.txt"
    all_losses_path = log_dir / "all_losses.txt"
    global_time_path = log_dir / "global_time.txt"
    n_effs_path = log_dir / "n_effs.txt"
    group_scales_path = log_dir / "group_scales.txt"
    # PMF-specific logs (plan_FF_PMF.md SS7.3 item 8), replacing
    # aps.txt/final_sasa.txt/descriptor_*/morphology_*/asphericity.txt/etc.
    pmf_curve_path = log_dir / "pmf_curve.txt"
    pmf_depth_path = log_dir / "pmf_depth.txt"
    pmf_position_path = log_dir / "pmf_position.txt"
    b22_path = log_dir / "b22.txt"
    window_means_path = log_dir / "window_means.txt"
    window_vars_path = log_dir / "window_vars.txt"
    pmf_residual_rms_path = log_dir / "pmf_residual_rms.txt"
    drift_loss_path = log_dir / "drift_loss.txt"
    bounds_hit_path = log_dir / "bounds_hit.txt"
    # Written only by --optimizer-type lm; every other rule leaves this file absent.
    lm_log_path = log_dir / "lm_steps.txt"
    contact_share_path = log_dir / "contact_share.txt"
    # 2026-08-20 extension: the six-pair diagnostic breakdown, same shape as
    # contact_share_path, value {window: {pair: share}} instead of
    # {window: share}. contact_share_path itself is left untouched.
    contact_share_by_pair_path = log_dir / "contact_share_by_pair.txt"
    # Raw six-pair COUNTS (2026-08-23). Same format as contact_share_by_pair.txt,
    # same weight-zero status; the two are read side by side by
    # analyses/plot_pmf_iteration.py to draw the share and the count figures.
    contact_count_by_pair_path = log_dir / "contact_count_by_pair.txt"
    optimizer_iteration_timing_path = log_dir / "optimizer_iteration_timing.csv"
    total_timing_summary_path = log_dir / "total_timing_summary.txt"

    analysis_scripts_dir = Path(__file__).resolve().parent / "analyses"
    run_opt_analysis_script = analysis_scripts_dir / "analysis_pmf.sh"
    plot_opt_analysis_script = analysis_scripts_dir / "plot_pmf_overview.sh"

    # Per-system (Task 3, code_changes.md 2026-08-12): logged as a dict even
    # when every system happens to share one value, so a downstream reader
    # (plot_pmf_iteration.py::parse_n_ref_states) never has to guess whether
    # an older single-int log predates this change or a newer run just has
    # matching per-system lengths.
    system_n_ref_states = {
        system_name: target_info[system_name][system_temp]["Dimer"]["n_ref_states"]
        for system_name in systems
        for system_temp in system_temps[system_name]
    }
    params_str = f"n_ref_states: {system_n_ref_states}\n"
    params_str += f"n_dimer_targets: {n_dimer_targets}\n"
    for key, value in args.items():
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

    # Stage 1 default (plan SS5.1b/SS8.2): the two water groups are held at
    # stock Martini 3. Frozen groups get a zero gradient mask, so Adagrad's
    # per-parameter accumulator stays at 0 and the scale never moves.
    # expand_freeze_group_names (plan SS15.4.4) also accepts a lumped PARENT
    # name and expands it to that parent's children under the active scheme
    # -- under "lumped" this is a no-op (every group is its own parent).
    freeze_group_names = (
        expand_freeze_group_names(parse_csv_names(args["freeze_groups"])) if args["freeze_groups"] else set()
    )
    trainable_mask = jnp.asarray(
        [0.0 if group_name in freeze_group_names else 1.0 for group_name in GROUP_ORDER],
        dtype=jnp.float64,
    )
    # scale_lo, scale_hi, log_scale_lo and log_scale_hi were resolved above, before params.txt.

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

        for iter_dir in iterations_dir.glob("iter*"):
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
        summary_dir = iterations_dir / iter_label / "summary"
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
        env["FF_PLOT_PYTHON"] = sys.executable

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
        summary_dir = iterations_dir / iter_label / "summary"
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
        curr_pmf_values,
        curr_group_scales,
        timing_record,
        low_neff_triggers,
        max_approx_triggers,
        analysis_result,
    ):
        summary_dir = iterations_dir / f"iter{iter_idx}" / "summary"
        summary_dir.mkdir(parents=True, exist_ok=True)
        summary_path = summary_dir / "workflow_summary.txt"

        n_eff_text = pprint.pformat(nested_float_dict(n_effs))
        pmf_text = pprint.pformat(
            {
                system_name: {
                    system_temp: {
                        "depth": float(v["depth"]),
                        "position": float(v["position"]),
                        "residual_rms": float(v["residual_rms"]),
                        "b22": float(v["b22"]),
                    }
                    for system_temp, v in system_pmf_values.items()
                }
                for system_name, system_pmf_values in curr_pmf_values.items()
            }
        )
        group_scale_text = pprint.pformat({name: float(value) for name, value in curr_group_scales.items()})

        summary_lines = [
            f"Optimizer iteration: {iter_idx}",
            f"Reference trajectory used: iter{reference_iter_idx}",
            f"Resampled reference states this iteration: {timing_record['had_resample']}",
            f"Loss: {float(loss_value):.12f}",
            f"Analysis status: {analysis_result['status']}",
            "",
            "Concept summary:",
            "- Reweighted the currently active per-window reference states (umbrella bias cancels "
            "inside each window), ran differentiable umbrella integration to get w(r), and matched "
            "it against the Martini 2.1-E target curve.",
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
                f"Neff values (per window): {n_eff_text}",
                f"PMF values (depth/position/residual_rms/b22): {pmf_text}",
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
    warm_start_windows = bool(args["warm_start_windows"])

    def build_pull_block(
        r0,
        k_umb,
        group1_name="molA",
        group1_weights=FF_M3_PULL_WEIGHTS,
        group2_name="molB",
        group2_weights=FF_M3_PULL_WEIGHTS,
        group1_pbcatom=None,
        group2_pbcatom=None,
        extra_mdp_lines="",
        geometry="distance",
        vec=None,
        dim="Y Y Y",
        axial_free=None,
        axial_dim="N Y N",
    ):
        # group1/group2 name+weights, pbcatom, and extra_mdp_lines default to
        # the dimer's original molA/molB single-molecule setup byte-for-byte
        # (no pbcatom line at all, matching before_the_optimizer/fork_design_checks's own
        # reference mdp). Phase 8's 80-mer target overrides them
        # (puller/aggregate, expand_pull_weights(79), group2_pbcatom=40 --
        # required for a large multi-molecule pull group's initial PBC
        # reference, matched byte-for-byte to
        # windows_martini3_restrained/windows/w2p70/umb.mdp -- plus
        # "define = -DPOSRES\nrefcoord-scaling = com\n") via the YAML's Dimer
        # block, read in load_ff_targets.
        #
        # geometry/vec (Phase 11, crystal-growth PMF): "distance" (default,
        # every pre-Phase-11 target) reproduces the exact hardcoded line this
        # function always emitted, byte-for-byte. "direction" (with vec e.g.
        # "0 0 1" for a pull along the tube axis) is for a molecule pulled
        # off a flat growth face along a fixed axis, where the free 3-D
        # distance geometry is not the physically relevant coordinate --
        # paired with observables/pmf.py's own jacobian="none" (see the
        # target YAML's own "jacobian" field, read in load_ff_targets),
        # since GROMACS's own +2kT ln(r) volume-element assumption only
        # holds for geometry=distance.
        assert geometry in ("distance", "direction"), f"geometry must be 'distance' or 'direction', got {geometry!r}"
        if geometry == "direction":
            assert vec is not None, "vec is required when geometry='direction'"
        pbcatom_lines = ""
        if group1_pbcatom is not None:
            pbcatom_lines += f"pull-group1-pbcatom        = {group1_pbcatom}\n"
        if group2_pbcatom is not None:
            pbcatom_lines += f"pull-group2-pbcatom        = {group2_pbcatom}\n"
        vec_line = f"pull-coord1-vec            = {vec}\n" if geometry == "direction" else ""

        # ⚑⚑ dim AND axial_free EXIST FOR ONE SHAPE, THE TORUS, and both defaults reproduce
        # every pre-2026-09-11 target byte-for-byte. Added 2026-09-11, mirroring the block
        # PMF_prework/05_assembly_free_energy/run_detach_pmf.py already emits, because the
        # optimizer re-runs its own windows on every resample: a fix that lives only in the
        # window-building script would give the TARGET a valid coordinate and the TRAINING an
        # invalid one, and nothing would report the difference.
        #
        # WHY A TORUS NEEDS BOTH, measured twice.
        #   1. "Y Y Y" makes the locus a SPHERE about the aggregate centre, and a ring's centre
        #      of mass sits in its own empty hole -- so one value of r is satisfied in the dough,
        #      in the hole water and above the ring alike. 7 of 9 windows had ZERO peptide
        #      contacts.
        #   2. "Y N Y" makes the coordinate the ring RADIUS, whose locus is a CYLINDER, and a
        #      cylinder of the window radius meets the dough over only about 1 nm of axial
        #      height. The puller went to the bulk water above the hole, and went further the
        #      longer it ran -- zero contacts again, while the radius stayed on target.
        # The second coordinate is FLAT-BOTTOMED on purpose: no force at all within axial_free
        # nm of the ring plane, restoring beyond it, so it confines the puller without biasing
        # the radial profile being measured. Measured active 8.9 % of the time.
        if axial_free is None:
            ncoords, axial_lines = 1, ""
        else:
            ncoords = 2
            axial_lines = (
                "pull-coord2-type           = flat-bottom\n"
                "pull-coord2-geometry       = distance\n"
                "pull-coord2-groups         = 1 2\n"
                f"pull-coord2-dim            = {axial_dim}\n"
                "pull-coord2-start          = no\n"
                f"pull-coord2-init           = {float(axial_free):.4f}\n"
                "pull-coord2-rate           = 0.000000\n"
                f"pull-coord2-k              = {k_umb}\n"
            )
        return (
            extra_mdp_lines +
            "pull                       = yes\n"
            "pull-ngroups               = 2\n"
            f"pull-ncoords               = {ncoords}\n"
            f"pull-group1-name           = {group1_name}\n"
            f"pull-group1-weights        = {group1_weights}\n"
            f"pull-group2-name           = {group2_name}\n"
            f"pull-group2-weights        = {group2_weights}\n"
            f"{pbcatom_lines}"
            "pull-coord1-type           = umbrella\n"
            f"pull-coord1-geometry       = {geometry}\n"
            "pull-coord1-groups         = 1 2\n"
            f"pull-coord1-dim            = {dim}\n"
            f"{vec_line}"
            "pull-coord1-start          = no\n"
            f"pull-coord1-init           = {r0:.4f}\n"
            "pull-coord1-rate           = 0.000000\n"
            f"pull-coord1-k              = {k_umb}\n"
            "pull-pbc-ref-prev-step-com = yes\n"
            "pull-nstxout               = SAMPLE_EVERY\n"
            "pull-nstfout               = SAMPLE_EVERY\n"
            f"{axial_lines}"
        )

    def setup_ff_sim(params, system_name, system_temp, iter_dir, prev_basedir):
        """Loop over windows (plan_FF_PMF.md SS7.3 item 3): the one
        structural addition below the existing system/temp loop. utils.update_lj_params
        runs ONCE per iteration (not once per window); every window's eq.mdp/md.mdp
        carries the SAME scaled itp and that window's own pull block.
        """
        sim_spec = sim_specs[system_name][system_temp]

        system_dir = iter_dir / system_name
        system_dir.mkdir(parents=False, exist_ok=True)
        iter_sim_dir = system_dir / sim_spec["temperature_label"]
        iter_sim_dir.mkdir(parents=False, exist_ok=False)

        params_full = get_full_params(params)
        scaled_itp_path = iter_sim_dir / NONBONDED_FILE_NAME
        # update_lj_params edits its target file IN PLACE, so the stock itp
        # must be copied here first (matching the AP forks' pattern, where
        # this copy happened implicitly as part of the include_files loop).
        shutil.copyfile(sim_spec["template_dir"] / NONBONDED_FILE_NAME, scaled_itp_path)
        utils.update_lj_params(
            onp.asarray(params_full["lj"]["epsilons"], dtype=onp.float64),
            onp.asarray(params_full["lj"]["sigmas"], dtype=onp.float64),
            scaled_itp_path,
        )

        dimer_target = target_info[system_name][system_temp]["Dimer"]
        k_umb = dimer_target["umbrella_k"]

        window_dirs = []
        for window in sim_spec["windows"]:
            window_dir = iter_sim_dir / window["name"]
            window_dir.mkdir(parents=False, exist_ok=False)

            if warm_start_windows and prev_basedir is not None:
                initial_position_path = (
                    prev_basedir / system_name / sim_spec["temperature_label"]
                    / window["name"] / "md.gro"
                )
                if not initial_position_path.exists():
                    raise ValueError(f"Missing previous-iteration structure: {initial_position_path}")
            else:
                # Every resample cold-starts every window from the SAME frozen
                # bank (plan SS6.3) -- never from the previous iteration's
                # umb.gro. This deliberately overrides the AP forks' warm-start
                # default (important.md Q31): the whole point of this pivot is
                # to remove path dependence, and every resample must ask the
                # identical question.
                initial_position_path = window["start_gro"]

            shutil.copyfile(sim_spec["topology"], window_dir / "topol.top")
            shutil.copyfile(sim_spec["index"], window_dir / "index.ndx")
            shutil.copyfile(initial_position_path, window_dir / "md_input.gro")
            for include_name in sim_spec["include_files"]:
                if include_name == NONBONDED_FILE_NAME:
                    shutil.copyfile(scaled_itp_path, window_dir / include_name)
                else:
                    shutil.copyfile(sim_spec["template_dir"] / include_name, window_dir / include_name)

            pull_block = build_pull_block(
                window["r0"],
                k_umb,
                group1_name=dimer_target.get("pull_group1_name", "molA"),
                group1_weights=dimer_target.get("pull_group1_weights", FF_M3_PULL_WEIGHTS),
                group2_name=dimer_target.get("pull_group2_name", "molB"),
                group2_weights=dimer_target.get("pull_group2_weights", FF_M3_PULL_WEIGHTS),
                group1_pbcatom=dimer_target.get("pull_group1_pbcatom"),
                group2_pbcatom=dimer_target.get("pull_group2_pbcatom"),
                extra_mdp_lines=dimer_target.get("extra_mdp_lines", ""),
                geometry=dimer_target.get("pull_geometry", "distance"),
                vec=dimer_target.get("pull_vec"),
                dim=dimer_target.get("pull_coord1_dim", "Y Y Y"),
                axial_free=dimer_target.get("pull_axial_free"),
                axial_dim=dimer_target.get("pull_axial_dim", "N Y N"),
            )
            # Per-system window length (Task 3): dimer_target already carries
            # this system's own n_eq_steps_per_sim/n_steps_per_sim/
            # sample_every (falling back to the CLI global inside
            # load_ff_targets if its YAML omitted them) -- never the
            # enclosing run()'s single global n_eq_steps_per_sim/
            # n_steps_per_sim/sample_every, which would silently couple
            # every system in the run to whichever one the CLI flags happen
            # to describe.
            # ⚑ THE SEED KEY IS THE WINDOW'S IDENTITY, and the run name is deliberately
            # absent from it -- see derive_mdp_seed's own note. iter_dir.name is "iterN",
            # so every reference bank draws its own independent stream.
            seed_key = (system_name, sim_spec["temperature_label"],
                        window["name"], iter_dir.name)
            # ⚑ eq.mdp and md.mdp get DIFFERENT streams. Sharing one would make the
            # thermostat of the production run replay the equilibration's own noise.
            utils.fill_template(
                eq_template_fpath,
                window_dir / "eq.mdp",
                n_eq_steps=dimer_target["n_eq_steps_per_sim"],
                sample_every=dimer_target["sample_every"],
                sym_temp=system_temp,
                pull_block=pull_block,
                gen_seed=derive_mdp_seed(*seed_key, tag="eq_gen"),
                ld_seed=derive_mdp_seed(*seed_key, tag="eq_ld"),
            )
            # ⚑ gen_seed is INERT in md.mdp -- it carries gen_vel = no and the production
            # grompp reads its velocities from eq.gro -- but it is written anyway, so the
            # file is still fully specified if anyone ever flips gen_vel. ld_seed is the
            # one that matters here: v-rescale is stochastic at every step.
            utils.fill_template(
                prod_template_fpath,
                window_dir / "md.mdp",
                n_prod_steps=dimer_target["n_steps_per_sim"],
                sample_every=dimer_target["sample_every"],
                sym_temp=system_temp,
                pull_block=pull_block,
                gen_seed=derive_mdp_seed(*seed_key, tag="md_gen"),
                ld_seed=derive_mdp_seed(*seed_key, tag="md_ld"),
            )

            window_dirs.append(window_dir)

        return window_dirs

    def process_ff_sim(params, system_name, system_temp, window_name, iter_dir, local_target_info):
        """Per window (plan_FF_PMF.md SS7.3 item 5): load frames, compute
        r_i (SS6.4) and base_group_energies in the SAME pass, extract
        ref_energies. Returns only moments-ready arrays -- never the positions
        array (31 windows x 1000 frames x ~1000 beads x 3 x 8B = 744 MB if
        retained; ~1.5 MB if not).
        """
        window_dir = (
            iter_dir / system_name / sim_specs[system_name][system_temp]["temperature_label"] / window_name
        )
        time_path = window_dir / "time.txt"

        traj_path = window_dir / "md.trr"
        if not traj_path.exists():
            traj_path = window_dir / "md.xtc"
        if not traj_path.exists():
            raise ValueError(f"Missing production trajectory in {window_dir}")

        start = time.time()
        positions, box_dimensions, _, atom_type_indices, selection_info = load_selected_reference_data(
            window_dir / "eq.gro",
            traj_path,
            args,
            sim_specs[system_name][system_temp]["peptide_itp"],
        )
        _, ref_energies = extract_energy_series(
            gromacs_path,
            window_dir / "md.edr",
            window_dir / "md.tpr",
            "Potential",
            window_dir / "energies_gromacs_potential.xvg",
        )
        end = time.time()
        with open(time_path, "a+") as handle:
            handle.write(f"Loading trajectory + GROMACS energy extraction: {end - start}\n")

        # Per-system n_ref_states (Task 3): each system may run its windows
        # at a different length (Phase 8b: dimer 20 ns/1000 frames, 80-mer
        # 25 ns/1250 frames), so this must come from that system's own
        # target block, never from a single run()-global n_ref_states.
        pull_group_target = local_target_info[system_name][system_temp]["Dimer"]
        system_n_ref_states = pull_group_target["n_ref_states"]

        # nstxout-compressed writes step 0 as well as every SAMPLE_EVERY-th
        # step, so the raw .xtc has n_ref_states+1 frames. Slice each series
        # to its own tail first (this is also robust if different sources
        # ever disagreed on frame-0 inclusion), THEN reconcile to a common
        # length -- same two-step pattern as the AP forks' process_ff_sim.
        positions = positions[-system_n_ref_states:]
        box_dimensions = box_dimensions[-system_n_ref_states:]
        ref_energies = jnp.asarray(ref_energies[-system_n_ref_states:], dtype=jnp.float64)

        n_frames = min(positions.shape[0], box_dimensions.shape[0], ref_energies.shape[0])
        positions = positions[:n_frames]
        box_dimensions = box_dimensions[:n_frames]
        ref_energies = ref_energies[:n_frames]
        if n_frames != system_n_ref_states:
            raise ValueError(
                f"Expected {system_n_ref_states} reference states for {system_name}/{window_name} at "
                f"{system_temp}K, found {n_frames}"
            )
        start = time.time()
        r_values = jnp.asarray(
            compute_pull_coordinate(
                positions,
                box_dimensions,
                selection_info,
                group1_n_molecules=pull_group_target.get("pull_group1_n_molecules", 1),
                group2_n_molecules=pull_group_target.get("pull_group2_n_molecules", 1),
                group1_molecule_indices=pull_group_target.get("pull_group1_molecule_indices"),
                group2_molecule_indices=pull_group_target.get("pull_group2_molecule_indices"),
                dim=pull_group_target.get("pull_coord1_dim"),
                group2_pbc_reference_atom=pull_group_target.get("pull_group2_pbcatom"),
            ),
            dtype=jnp.float64,
        )
        base_group_energies, contact_stats = compute_group_base_energies(
            positions,
            box_dimensions,
            atom_type_indices,
            selection_info,
            onp.asarray(base_lj_sigmas),
            onp.asarray(base_lj_epsilons),
            args,
        )
        contact_share_series = compute_contact_share_series(positions, box_dimensions, selection_info, args)
        end = time.time()
        with open(time_path, "a+") as handle:
            handle.write(f"Computing r, grouped LJ base energies, contact share: {end - start}\n")

        params_full = get_full_params(params)
        scale_vector = jnp.asarray(
            [params_full["group_scales"][group_name] for group_name in GROUP_ORDER],
            dtype=jnp.float64,
        )
        ref_selected_group_energies = jnp.dot(base_group_energies, scale_vector)
        ref_energy_corrections = ref_energies - ref_selected_group_energies

        dimer_target = local_target_info[system_name][system_temp]["Dimer"]
        window_meta = next(w for w in dimer_target["windows"] if w["name"] == window_name)

        with open(window_dir / "summary.txt", "a+") as handle:
            handle.write(f"Window r0 = {window_meta['r0']} nm\n")
            handle.write(f"r mean = {float(jnp.mean(r_values)):.4f} nm, r std = {float(jnp.std(r_values)):.4f} nm\n")
            handle.write(f"Contact stats: {pprint.pformat(contact_stats)}\n")
            handle.write(
                f"Mean SC<->BB contact share (weight 0, diagnostic): "
                f"{float(onp.mean(contact_share_series['sc_bb_share'])):.4f}\n"
            )

        return {
            "r_values": r_values,
            "base_group_energies": base_group_energies,
            "ref_energies": ref_energies,
            "ref_energy_corrections": ref_energy_corrections,
            "r0": float(window_meta["r0"]),
            "n_frames": n_frames,
            "contact_share": jnp.asarray(contact_share_series["sc_bb_share"], dtype=jnp.float64),
            # Six-pair diagnostic (2026-08-20 extension), weight 0 like the
            # line above -- see compute_contact_share_series's docstring.
            "six_pair_share": {
                token: jnp.asarray(series, dtype=jnp.float64)
                for token, series in contact_share_series["six_pair_share"].items()
            },
            # Raw per-frame COUNTS for the same six pairs (2026-08-23). Same
            # weight-zero status as the shares above; compute_contact_share_series
            # already returned these, they were simply never carried out of it.
            # A share cannot be turned back into a count -- the six shares sum to
            # 1 by construction, so the denominator is lost -- which is why the
            # count has to be logged in its own right.
            "six_pair_counts": {
                token: jnp.asarray(series, dtype=jnp.float64)
                for token, series in contact_share_series["six_pair_counts"].items()
            },
        }

    target_info_ref = ray.put(target_info) if use_ray else None

    if use_ray:

        @ray.remote(num_gpus=ray_num_gpus, num_cpus=ray_num_cpus)
        def run_processing_ray(params, system_name, system_temp, window_name, iter_dir):
            local_target_info = ray.get(target_info_ref)
            msim_info = process_ff_sim(params, system_name, system_temp, window_name, iter_dir, local_target_info)
            gc.collect()
            return msim_info, system_name, system_temp, window_name

    def execute_commands(command_lists, phase_name, max_concurrency=None):
        # --window-concurrency (plan_FF_PMF.md SS7.3 item 4, SS8.2):
        # cap how many GROMACS processes run at once. Ray's own resource
        # scheduling already throttles the ray_num_cpus/ray_num_gpus path in
        # normal use, but a 31-window batch can still exceed a modest node's
        # comfortable concurrency, so the cap is enforced uniformly here by
        # running command_lists in sequential chunks.
        if max_concurrency is not None and len(command_lists) > max_concurrency:
            for start_idx in range(0, len(command_lists), max_concurrency):
                execute_commands(command_lists[start_idx:start_idx + max_concurrency], phase_name)
            return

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
                all_iter_sim_dirs.extend(
                    setup_ff_sim(params_subset, system_name, system_temp, iter_dir, prev_basedir)
                )

        # A ~1000-bead window is CPU-bound (plan SS8.3: "31 CPU windows beat
        # 1 GPU window"); --ray-num-gpus defaults to 0 for exactly this
        # reason. But GROMACS auto-detects and offloads short-range
        # nonbonded to any visible GPU regardless of what Ray allocated to
        # the task, so many concurrent windows would otherwise all queue on
        # the SAME physical device (measured: 32 concurrent windows all
        # waiting on GPU 0, most stalled at <13% CPU). -nb cpu forces every
        # window fully onto CPU when no GPU was actually requested.
        mdrun_device_flag = f" -nb cpu -ntomp {ray_num_cpus}" if ray_num_gpus == 0 else ""
        mdrun_prefix = (
            f"mpirun -n 1 --bind-to none {gromacs_path} mdrun -pin off"
            if MDRUN_USE_MPIRUN_WRAPPER
            else f"{gromacs_path} mdrun -pin off"
        )

        # -r (position-restraint reference coordinates) is always passed as
        # the same file as -c -- GROMACS's own documented recommendation
        # when no separate reference is needed. Required from GROMACS 2018+
        # whenever ANY [ position_restraints ] block exists in the topology
        # (Phase 8's 80-mer aggregate has one, unconditionally, no #ifdef
        # guard); harmless no-op for topologies with none (the dimer).
        eq_grompp_cmds = []
        eq_mdrun_cmds = []
        prod_grompp_cmds = []
        prod_mdrun_cmds = []
        for iter_sim_dir in all_iter_sim_dirs:
            eq_grompp_cmds.append(
                shlex.split(
                    f"{gromacs_path} grompp -f {iter_sim_dir / 'eq.mdp'} -c {iter_sim_dir / 'md_input.gro'} "
                    f"-r {iter_sim_dir / 'md_input.gro'} -p {iter_sim_dir / 'topol.top'} -n {iter_sim_dir / 'index.ndx'} -o {iter_sim_dir / 'eq.tpr'} -maxwarn 1"
                )
            )
            eq_mdrun_cmds.append(
                shlex.split(f"{mdrun_prefix} -v -deffnm {iter_sim_dir / 'eq'}{mdrun_device_flag}")
            )
            prod_grompp_cmds.append(
                shlex.split(
                    f"{gromacs_path} grompp -f {iter_sim_dir / 'md.mdp'} -c {iter_sim_dir / 'eq.gro'} "
                    f"-r {iter_sim_dir / 'eq.gro'} -p {iter_sim_dir / 'topol.top'} -n {iter_sim_dir / 'index.ndx'} -o {iter_sim_dir / 'md.tpr'} -maxwarn 1"
                )
            )
            prod_mdrun_cmds.append(
                shlex.split(f"{mdrun_prefix} -v -deffnm {iter_sim_dir / 'md'}{mdrun_device_flag}")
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

        def _run_mdrun_tolerant(cmd_lists, phase_name, output_suffix, max_concurrency=None):
            try:
                execute_commands(cmd_lists, phase_name, max_concurrency=max_concurrency)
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

        execute_commands(eq_grompp_cmds, "Equilibration binary creation", max_concurrency=window_concurrency)
        _run_mdrun_tolerant(eq_mdrun_cmds, "Equilibration", ".gro", max_concurrency=window_concurrency)
        execute_commands(prod_grompp_cmds, "Production binary creation", max_concurrency=window_concurrency)
        _run_mdrun_tolerant(prod_mdrun_cmds, "Production", ".xtc", max_concurrency=window_concurrency)

        end_sim = time.time()
        with open(iter_dir / "time.txt", "a+") as handle:
            handle.write(f"Simulation: {end_sim - start_sim}\n")

        start_analysis = time.time()
        window_keys = [
            (system_name, system_temp, window["name"])
            for system_name in systems
            for system_temp in system_temps[system_name]
            for window in sim_specs[system_name][system_temp]["windows"]
        ]
        if use_ray:
            # Cap concurrency the same way the GROMACS commands are capped
            # (window_concurrency).
            all_ret_info = []
            for start_idx in range(0, len(window_keys), window_concurrency):
                chunk = window_keys[start_idx:start_idx + window_concurrency]
                tasks = [
                    run_processing_ray.remote(params_subset, system_name, system_temp, window_name, iter_dir)
                    for system_name, system_temp, window_name in chunk
                ]
                all_ret_info.extend(ray.get(tasks))

            all_msim_info = {}
            for msim_info, system_name, system_temp, window_name in all_ret_info:
                all_msim_info.setdefault(system_name, {}).setdefault(system_temp, {})[window_name] = msim_info
        else:
            all_msim_info = {}
            for system_name, system_temp, window_name in window_keys:
                msim_info = process_ff_sim(params_subset, system_name, system_temp, window_name, iter_dir, target_info)
                all_msim_info.setdefault(system_name, {}).setdefault(system_temp, {})[window_name] = msim_info

        end_analysis = time.time()
        with open(iter_dir / "time.txt", "a+") as handle:
            handle.write(f"Analysis: {end_analysis - start_analysis}\n")

        return all_msim_info, iter_dir, {
            "simulation_seconds": end_sim - start_sim,
            "reference_processing_seconds": end_analysis - start_analysis,
        }

    def loss_fn(params_subset, all_msim_info):
        """The dimer loss (plan_FF_PMF.md SS3.3/SS3.4). Per window,
        DiffTRe reweights fixed frames exactly as the AP forks did (the
        umbrella bias cancels identically inside a window -- SS3.2); the
        per-window reweighted moments feed differentiable umbrella
        integration -> w_theta(r); the residual against the target curve
        (Huber, per-bin tolerance) plus the drift regularizer make up L(theta).
        """
        params_full = get_full_params(params_subset)
        group_scale_vector = jnp.asarray(
            [params_full["group_scales"][group_name] for group_name in GROUP_ORDER],
            dtype=jnp.float64,
        )
        log_scales = params_subset["lj_groups"]["log_scales"]

        n_effs = {system_name: {} for system_name in systems}
        curr_pmf_values = {system_name: {} for system_name in systems}
        curr_losses = {system_name: {} for system_name in systems}

        # Drift regularizer (Task 4a fix, code_changes.md 2026-08-12):
        # computed ONCE from the shared log_scales, not once per system.
        # There is exactly one trainable parameter set, so a per-system
        # Drift block only ever exists to let each target YAML *state* the
        # same lambdas for documentation purposes -- summing it once per
        # system (Phase 8's actual behaviour, with 2 systems both carrying
        # the identical {0.20, 0.02, 0.50, 0.50} block) silently doubled the
        # regularizer's effective strength relative to every single-system
        # run (Phase 6/6b/6c) it is otherwise meant to match. Assert every
        # system agrees (true today; would need a real design decision, not
        # a silent pick-one, if a future target ever wants them to differ).
        first_system, first_temp = systems[0], system_temps[systems[0]][0]
        drift_lambda = target_info[first_system][first_temp]["Drift"]
        for system_name in systems:
            for system_temp in system_temps[system_name]:
                assert target_info[system_name][system_temp]["Drift"] == drift_lambda, (
                    f"Drift block for {system_name}/{system_temp}K differs from "
                    f"{first_system}/{first_temp}K -- loss_fn computes the drift term once, "
                    "using a single shared lambda per group; per-system Drift lambdas are "
                    "not supported (would need a real design decision, see code_changes.md "
                    "2026-08-12)."
                )
        drift_loss_sum = pmf_obs.drift_loss(
            {group_name: log_scales[idx] for idx, group_name in enumerate(GROUP_ORDER)},
            drift_lambda,
        )

        pmf_loss_sum = 0.0
        for system_name in systems:
            for system_temp in system_temps[system_name]:
                dimer_target = target_info[system_name][system_temp]["Dimer"]
                windows = dimer_target["windows"]
                kT = get_kt(system_temp)
                beta = 1.0 / kT

                mu_list, var_list, nk_list, centres_list = [], [], [], []
                window_n_eff = {}
                window_contact_share = {}
                window_six_pair_share = {}
                window_six_pair_count = {}
                for window in windows:
                    window_name = window["name"]
                    msim_info = all_msim_info[system_name][system_temp][window_name]

                    calc_selected_energies = jnp.dot(msim_info["base_group_energies"], group_scale_vector)
                    calc_energies = calc_selected_energies + msim_info["ref_energy_corrections"]
                    diffs = calc_energies - msim_info["ref_energies"]
                    stable_diffs = diffs - jnp.min(diffs)
                    boltzmann = jnp.exp(-beta * stable_diffs)
                    weights = pmf_obs.normalize_weights(boltzmann)
                    window_n_eff[window_name] = pmf_obs.effective_sample_size(weights)

                    mu_k, var_k = pmf_obs.reweighted_moments(msim_info["r_values"], weights)
                    mu_list.append(mu_k)
                    var_list.append(var_k)
                    nk_list.append(float(msim_info["n_frames"]))
                    centres_list.append(msim_info["r0"])

                    # SC<->BB contact share (weight 0, plan SS3.4/SS7.3 item 8):
                    # computed and logged every iteration, never in the loss.
                    window_contact_share[window_name] = jnp.dot(weights, msim_info["contact_share"])

                    # Six-pair diagnostic (2026-08-20 extension): same
                    # weight-0 reweighting, one more dict level deep. Never
                    # read by loss_fn's return value below -- see
                    # compute_contact_share_series's docstring.
                    window_six_pair_share[window_name] = {
                        token: jnp.dot(weights, series)
                        for token, series in msim_info["six_pair_share"].items()
                    }
                    # The same reweighting on the raw counts (2026-08-23), so the
                    # count log and the share log describe the same ensemble. At a
                    # resample iteration the weights are uniform, so the logged
                    # count is a plain frame mean and count/total reproduces the
                    # logged share exactly -- that identity is the check.
                    window_six_pair_count[window_name] = {
                        token: jnp.dot(weights, series)
                        for token, series in msim_info["six_pair_counts"].items()
                    }

                n_effs[system_name][system_temp] = window_n_eff

                mu_stack = jnp.stack(mu_list)
                var_stack = jnp.stack(var_list)
                nk_stack = jnp.asarray(nk_list, dtype=jnp.float64)
                centres_stack = jnp.asarray(centres_list, dtype=jnp.float64)

                w_theta_wide = pmf_obs.umbrella_integration_pmf(
                    mu_stack, var_stack, nk_stack, centres_stack,
                    dimer_target["grid_wide"], dimer_target["umbrella_k"], kT,
                    dimer_target["plateau_lo"], dimer_target["plateau_hi"],
                    jacobian=dimer_target.get("jacobian", "radial"),
                )
                w_theta = w_theta_wide[dimer_target["fit_grid_mask"]]

                resid_loss = pmf_obs.pmf_residual(
                    w_theta, dimer_target["w_target"], dimer_target["tolerance"],
                    dimer_target["gamma"], dimer_target["huber_delta"],
                )
                pmf_loss_sum += dimer_target["weight"] * resid_loss

                depth, position = pmf_obs.depth_and_position(
                    w_theta_wide, dimer_target["grid_wide"], dimer_target["fit_lo"], dimer_target["fit_hi"]
                )
                b22_value = pmf_obs.b22_from_pmf(
                    w_theta_wide, dimer_target["grid_wide"], kT, dimer_target["fit_lo"], dimer_target["fit_hi"]
                )
                residual_rms = jnp.sqrt(jnp.mean((w_theta - dimer_target["w_target"]) ** 2))

                curr_pmf_values[system_name][system_temp] = {
                    "w_theta": w_theta,
                    "depth": depth,
                    "position": position,
                    "b22": b22_value,
                    "mu": mu_stack,
                    "var": var_stack,
                    "residual_rms": residual_rms,
                    "contact_share": window_contact_share,
                    "six_pair_share": window_six_pair_share,
                    "six_pair_count": window_six_pair_count,
                }
                curr_losses[system_name][system_temp] = {
                    "pmf_loss": resid_loss,
                    "weight": dimer_target["weight"],
                }

        total_loss = jnp.sqrt(pmf_loss_sum + drift_loss_sum)
        return total_loss, (
            n_effs,
            curr_pmf_values,
            curr_losses,
            drift_loss_sum,
            total_loss,
            {group_name: params_full["group_scales"][group_name] for group_name in GROUP_ORDER},
        )

    grad_fn = value_and_grad(loss_fn, has_aux=True)

    # ------------------------------------------------------------------ Levenberg-Marquardt
    # Added 2026-08-27 (important.md Q105, reports/architecture_review/ T1). ONLY reached
    # when --optimizer-type lm; every other rule takes the untouched optax path below and
    # is byte-for-byte unaffected. loss_fn itself is NOT modified.
    #
    # The loss is a nonlinear least-squares problem:
    #     F(theta) = sum_m c_m * huber_delta(r_m(theta))  +  sum_g lambda_g * theta_g^2
    #     r_m      = (w_theta(r_m) - w_target(r_m)) / s_m        (the 21-point residual)
    #     c_m      = system weight * gamma_m
    #     L        = sqrt(F)          -- monotone in F, so minimising either is the same
    # Gauss-Newton uses the residual JACOBIAN J = d r / d theta, which the optax
    # (grads, state, params) interface cannot carry. Hence a separate branch.
    #
    # Robust weighting: beyond the Huber knee the second derivative is 0, which would make
    # the curvature matrix singular early (11 of 21 points start beyond 3 tolerance units at
    # stock Martini 3). The iteratively-reweighted-least-squares weight h'(r)/r =
    # min(1, delta/|r|) is used instead: 1 inside the knee, decaying outside, never zero.
    def lm_residual_parts(params_subset, all_msim_info_local):
        """The residual vector and its per-element coefficient, stacked over systems.

        Mirrors loss_fn's own arithmetic exactly. lm_check_consistency() below proves
        the two agree at runtime rather than trusting that they do.
        """
        params_full = get_full_params(params_subset)
        group_scale_vector = jnp.asarray(
            [params_full["group_scales"][group_name] for group_name in GROUP_ORDER],
            dtype=jnp.float64,
        )
        residual_chunks, coeff_chunks = [], []
        for system_name in systems:
            for system_temp in system_temps[system_name]:
                dimer_target = target_info[system_name][system_temp]["Dimer"]
                kT = get_kt(system_temp)
                beta = 1.0 / kT
                mu_list, var_list, nk_list, centres_list = [], [], [], []
                for window in dimer_target["windows"]:
                    msim_info = all_msim_info_local[system_name][system_temp][window["name"]]
                    calc_selected = jnp.dot(msim_info["base_group_energies"], group_scale_vector)
                    calc_energies = calc_selected + msim_info["ref_energy_corrections"]
                    diffs = calc_energies - msim_info["ref_energies"]
                    boltzmann = jnp.exp(-beta * (diffs - jnp.min(diffs)))
                    weights = pmf_obs.normalize_weights(boltzmann)
                    mu_k, var_k = pmf_obs.reweighted_moments(msim_info["r_values"], weights)
                    mu_list.append(mu_k)
                    var_list.append(var_k)
                    nk_list.append(float(msim_info["n_frames"]))
                    centres_list.append(msim_info["r0"])
                w_theta_wide = pmf_obs.umbrella_integration_pmf(
                    jnp.stack(mu_list), jnp.stack(var_list),
                    jnp.asarray(nk_list, dtype=jnp.float64),
                    jnp.asarray(centres_list, dtype=jnp.float64),
                    dimer_target["grid_wide"], dimer_target["umbrella_k"], kT,
                    dimer_target["plateau_lo"], dimer_target["plateau_hi"],
                    jacobian=dimer_target.get("jacobian", "radial"),
                )
                w_theta = w_theta_wide[dimer_target["fit_grid_mask"]]
                residual_chunks.append((w_theta - dimer_target["w_target"]) / dimer_target["tolerance"])
                coeff_chunks.append(dimer_target["weight"] * dimer_target["gamma"])
        return jnp.concatenate(residual_chunks), jnp.concatenate(coeff_chunks)

    # The residual vector's length is fixed by the targets, not by the parameters, so it
    # can be computed from the target metadata alone. A shape check is not redundant with
    # the value check below: a wrong-but-lucky value can agree to 1e-8, a wrong length
    # cannot. Computed once, here, so lm_step() does not re-derive it every iteration.
    lm_expected_n_residuals = sum(
        int(target_info[system_name][system_temp]["Dimer"]["fit_grid_mask"].sum())
        for system_name in systems
        for system_temp in system_temps[system_name]
    )

    lm_drift_lambda_vec = jnp.asarray(
        [target_info[systems[0]][system_temps[systems[0]][0]]["Drift"][g] for g in GROUP_ORDER],
        dtype=jnp.float64,
    )
    lm_huber_delta = float(
        target_info[systems[0]][system_temps[systems[0]][0]]["Dimer"]["huber_delta"]
    )
    # NOT jitted over the reference data. loss_fn is wrapped in value_and_grad, which
    # traces only its FIRST argument, so all_msim_info stays concrete Python there and
    # `float(msim_info["n_frames"])` works. Tracing that argument raises
    # ConcretizationTypeError -- caught by the 2026-08-27 smoke test. Closing over msim
    # per call reproduces loss_fn's own tracing behaviour exactly.
    def lm_residual_only(th, msim):
        return lm_residual_parts(th, msim)

    def lm_residual_jac(th, msim):
        # jax.jacrev over a dict-shaped argument returns a dict-shaped pytree. Differentiate
        # with respect to the bare log-scale VECTOR so the result is a plain (n_residuals,
        # n_groups) matrix, which is what the normal equations below expect.
        def residual_of_vector(vector):
            return lm_residual_parts({"lj_groups": {"log_scales": vector}}, msim)[0]
        return jax.jacrev(residual_of_vector)(th["lj_groups"]["log_scales"])

    def lm_objective_from_residual(residual, coeff, log_scales):
        """F = sum c*huber(r) + sum lambda*theta^2, i.e. loss_fn's own total_loss squared."""
        return (float(jnp.sum(coeff * pmf_obs.huber(residual, lm_huber_delta)))
                + float(jnp.sum(lm_drift_lambda_vec * log_scales ** 2)))

    def lm_check_consistency(params_subset, all_msim_info_local, reference_total_loss):
        """Gate: the duplicated residual arithmetic must reproduce loss_fn's own value.

        Runs once, on the first Levenberg-Marquardt iteration. If the two ever drift
        apart the run stops here instead of optimising a subtly different objective.
        """
        residual, coeff = lm_residual_only(params_subset, all_msim_info_local)
        rebuilt = onp.sqrt(lm_objective_from_residual(
            residual, coeff, params_subset["lj_groups"]["log_scales"]))
        gap = abs(rebuilt - float(reference_total_loss))
        if gap > 1e-8:
            raise RuntimeError(
                "Levenberg-Marquardt consistency gate FAILED: the residual vector rebuilds "
                f"the loss as {rebuilt:.12f} but loss_fn reports {float(reference_total_loss):.12f} "
                f"(difference {gap:.3e}). lm_residual_parts() has drifted from loss_fn; fix it "
                "before trusting any lm run."
            )
        return rebuilt, gap

    def lm_step(params_subset, lm_state, all_msim_info_local, current_total_loss):
        """One damped Gauss-Newton step. Returns (new_params, new_state, record)."""
        log_scales = params_subset["lj_groups"]["log_scales"]
        residual, coeff = lm_residual_only(params_subset, all_msim_info_local)
        jacobian = onp.asarray(lm_residual_jac(params_subset, all_msim_info_local))
        residual_np = onp.asarray(residual)
        coeff_np = onp.asarray(coeff)
        theta_np = onp.asarray(log_scales)
        lam_np = onp.asarray(lm_drift_lambda_vec)
        mask_np = onp.asarray(trainable_mask)

        # Huber first derivative and the IRLS curvature weight
        abs_r = onp.abs(residual_np)
        huber_grad = onp.where(abs_r <= lm_huber_delta, residual_np,
                               lm_huber_delta * onp.sign(residual_np))
        irls_w = onp.where(abs_r <= lm_huber_delta, 1.0, lm_huber_delta / onp.maximum(abs_r, 1e-30))

        gradient = jacobian.T @ (coeff_np * huber_grad) + 2.0 * lam_np * theta_np
        hessian = (jacobian.T * (coeff_np * irls_w)) @ jacobian + 2.0 * onp.diag(lam_np)
        # frozen groups: no step, and no influence on the others' curvature
        gradient = gradient * mask_np
        hessian = hessian * onp.outer(mask_np, mask_np)
        # Frozen groups: unit diagonal so the linear solve stays non-singular. Their
        # gradient and off-diagonal couplings are already zeroed by the mask above, so the
        # solved step for them is exactly 0.
        frozen_idx = onp.where(mask_np == 0.0)[0]
        hessian[frozen_idx, frozen_idx] = 1.0

        base_objective = lm_objective_from_residual(residual, coeff, log_scales)

        # Consistency gate, EVERY iteration, at zero extra cost (2026-08-27).
        # lm_check_consistency() runs once at iteration 0 and proves the duplicated
        # residual arithmetic reproduces loss_fn AT THE STARTING POINT ONLY. Two
        # implementations can agree at theta_0 and diverge later -- the bounds-clipping
        # branch, for one, is never exercised at iteration 0. Everything needed to
        # check it at every visited point is already in hand here: `residual` was just
        # computed for the Gauss-Newton step, and `current_total_loss` is loss_fn's own
        # value at these same parameters (passed in, previously unused). So this costs
        # one square root and one subtraction, and turns a one-off check into an
        # invariant. Shape first: a wrong length cannot pass by luck, a wrong value can.
        if residual_np.shape != (lm_expected_n_residuals,) or coeff_np.shape != residual_np.shape:
            raise RuntimeError(
                "Levenberg-Marquardt consistency gate FAILED (shape): lm_residual_parts() "
                f"returned residual {residual_np.shape} / coefficient {coeff_np.shape}, but the "
                f"targets declare {lm_expected_n_residuals} fit points. lm_residual_parts() has "
                "drifted from loss_fn; fix it before trusting any lm run."
            )
        gate_rebuilt = float(onp.sqrt(base_objective))
        gate_gap = abs(gate_rebuilt - float(current_total_loss))
        if gate_gap > 1e-8:
            raise RuntimeError(
                "Levenberg-Marquardt consistency gate FAILED (value): the residual vector "
                f"rebuilds the loss as {gate_rebuilt:.12f} but loss_fn reports "
                f"{float(current_total_loss):.12f} (difference {gate_gap:.3e}). The two agreed at "
                "iteration 0 and have since diverged, so this is a path-dependent disagreement -- "
                "lm_residual_parts() must be fixed before any lm result is trusted."
            )

        diagonal = onp.maximum(onp.diag(hessian).copy(), 1e-12)
        mu = float(lm_state["mu"])
        record = {"accepted": False, "attempts": 0, "mu_before": mu,
                  "objective_before": base_objective, "objective_after": base_objective,
                  "step_norm": 0.0, "rescaled": False, "gate_gap": gate_gap}

        for attempt in range(1, int(args["lm_max_attempts"]) + 1):
            record["attempts"] = attempt
            try:
                step = -onp.linalg.solve(hessian + mu * onp.diag(diagonal), gradient)
            except onp.linalg.LinAlgError:
                mu *= float(args["lm_damping_up"])
                continue
            step = step * mask_np
            step_norm = float(onp.linalg.norm(step))
            if step_norm > float(args["lm_max_step"]) and step_norm > 0.0:
                step = step * (float(args["lm_max_step"]) / step_norm)
                record["rescaled"] = True
                step_norm = float(onp.linalg.norm(step))
            candidate_log = onp.clip(theta_np + step, log_scale_lo, log_scale_hi)
            candidate = {"lj_groups": {"log_scales": jnp.asarray(candidate_log, dtype=jnp.float64)}}
            cand_residual, cand_coeff = lm_residual_only(candidate, all_msim_info_local)
            cand_objective = lm_objective_from_residual(
                cand_residual, cand_coeff, candidate["lj_groups"]["log_scales"])
            if cand_objective < base_objective:
                record.update(accepted=True, objective_after=cand_objective,
                              step_norm=step_norm, mu_after=max(mu * float(args["lm_damping_down"]), 1e-9))
                return candidate, {"mu": record["mu_after"]}, record
            mu *= float(args["lm_damping_up"])

        # every trial made the loss worse: keep the parameters, raise the damping
        record["mu_after"] = mu
        return params_subset, {"mu": mu}, record


    if continue_opt:
        with open(loss_path, "r") as handle:
            last_iter_completed = len(handle.readlines()) - 1
        iter_range = range(last_iter_completed + 1, last_iter_completed + 1 + n_iters)
        first_iter_i = last_iter_completed + 1

        for rt_dir in ref_traj_dir.glob("iter*"):
            rt_iter = int(rt_dir.stem.split("iter")[1])
            if rt_iter > last_iter_completed:
                shutil.rmtree(rt_dir)
        for analysis_iter_dir in iterations_dir.glob("iter*"):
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
    # 'lm' builds no optax transformation: its state is a single damping scalar and its
    # step is taken by lm_step() above. Every other rule is constructed exactly as before.
    use_lm = optimizer_type == "lm"
    optimizer = None if use_lm else choose_optimizer(optimizer_type, learning_rate)
    lm_consistency_checked = False
    if continue_opt:
        with open(last_dir / "opt_state.pkl", "rb") as handle:
            opt_state = pickle.load(handle)
        if use_lm and not (isinstance(opt_state, dict) and "mu" in opt_state):
            raise ValueError(
                "--continue-opt with --optimizer-type lm, but obj/last/opt_state.pkl does not "
                "hold a Levenberg-Marquardt state ({'mu': float}). That checkpoint belongs to a "
                "different optimizer; resuming across rules is not supported."
            )
    elif use_lm:
        opt_state = {"mu": float(args["lm_damping_init"])}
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
                # N_eff is now a vector, one per window (plan_FF_PMF.md
                # SS7.3 item 7). Resample if the mean drops below the
                # configured factor OR any single window's overlap collapses
                # (min_k < 0.5x the factor) -- log both.
                window_n_eff = n_effs[system_name][system_temp]
                n_eff_values = onp.asarray([float(v) for v in window_n_eff.values()])
                # Per-system n_ref_states (Task 3): the resample trigger's
                # denominator must be THIS system's own frame count, not the
                # run-global one -- otherwise a shorter/longer system's
                # N_eff/N ratio is computed against the wrong N.
                system_n_ref_states = target_info[system_name][system_temp]["Dimer"]["n_ref_states"]
                mean_frac = float(n_eff_values.mean()) / system_n_ref_states
                min_frac = float(n_eff_values.min()) / system_n_ref_states
                should_rerun_sim = (mean_frac < min_neff_factor) or (min_frac < 0.5 * min_neff_factor)
                should_rerun_sim = should_rerun_sim and (iter_idx != first_iter_i)
                if should_rerun_sim:
                    should_rerun_any = True
                    low_neff_triggers.append(
                        f"{system_name} at {system_temp}K: mean N_eff/N={mean_frac:.4f} "
                        f"(threshold {min_neff_factor}), min N_eff/N={min_frac:.4f} "
                        f"(threshold {0.5 * min_neff_factor})."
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
            curr_pmf_values,
            curr_losses,
            curr_drift_loss,
            curr_total_loss,
            curr_group_scales,
        ) = aux

        with open(n_effs_path, "a") as handle:
            handle.write(f"{pprint.pformat(nested_float_dict(n_effs))}\n")
        with open(loss_path, "a") as handle:
            handle.write(f"{curr_total_loss}\n")
        with open(drift_loss_path, "a") as handle:
            handle.write(f"{curr_drift_loss}\n")
        with open(all_losses_path, "a") as handle:
            handle.write(f"{pprint.pformat(nested_float_dict(curr_losses))}\n")
        with open(iter_params_path, "a") as handle:
            handle.write(f"{pprint.pformat(params)}\n")
        with open(grads_path, "a") as handle:
            handle.write(f"{pprint.pformat(grads)}\n")
        with open(group_scales_path, "a") as handle:
            handle.write(f"\nIteration {iter_idx}:\n")
            handle.write(
                f"{pprint.pformat({group_name: float(scale) for group_name, scale in curr_group_scales.items()})}\n"
            )
        with open(pmf_curve_path, "a") as handle:
            handle.write(f"\nIteration {iter_idx}:\n")
            for system_name, system_pmf_values in curr_pmf_values.items():
                for system_temp, pmf_values in system_pmf_values.items():
                    handle.write(
                        f"- {system_name}, {system_temp}K: {[round(float(v), 4) for v in pmf_values['w_theta']]}\n"
                    )
        with open(pmf_depth_path, "a") as handle:
            handle.write(f"\nIteration {iter_idx}:\n")
            for system_name, system_pmf_values in curr_pmf_values.items():
                for system_temp, pmf_values in system_pmf_values.items():
                    handle.write(f"- {system_name}, {system_temp}K: {float(pmf_values['depth']):.4f}\n")
        with open(pmf_position_path, "a") as handle:
            handle.write(f"\nIteration {iter_idx}:\n")
            for system_name, system_pmf_values in curr_pmf_values.items():
                for system_temp, pmf_values in system_pmf_values.items():
                    handle.write(f"- {system_name}, {system_temp}K: {float(pmf_values['position']):.4f}\n")
        with open(b22_path, "a") as handle:
            handle.write(f"\nIteration {iter_idx}:\n")
            for system_name, system_pmf_values in curr_pmf_values.items():
                for system_temp, pmf_values in system_pmf_values.items():
                    handle.write(f"- {system_name}, {system_temp}K: {float(pmf_values['b22']):.6f}\n")
        with open(pmf_residual_rms_path, "a") as handle:
            handle.write(f"\nIteration {iter_idx}:\n")
            for system_name, system_pmf_values in curr_pmf_values.items():
                for system_temp, pmf_values in system_pmf_values.items():
                    handle.write(f"- {system_name}, {system_temp}K: {float(pmf_values['residual_rms']):.4f}\n")
        with open(window_means_path, "a") as handle:
            handle.write(f"\nIteration {iter_idx}:\n")
            for system_name, system_pmf_values in curr_pmf_values.items():
                for system_temp, pmf_values in system_pmf_values.items():
                    handle.write(
                        f"- {system_name}, {system_temp}K: {[round(float(v), 4) for v in pmf_values['mu']]}\n"
                    )
        with open(window_vars_path, "a") as handle:
            handle.write(f"\nIteration {iter_idx}:\n")
            for system_name, system_pmf_values in curr_pmf_values.items():
                for system_temp, pmf_values in system_pmf_values.items():
                    handle.write(
                        f"- {system_name}, {system_temp}K: {[round(float(v), 6) for v in pmf_values['var']]}\n"
                    )
        with open(contact_share_path, "a") as handle:
            # Logged every iteration at WEIGHT ZERO (plan SS3.4) -- the
            # bridge to the many-body stage, never part of the loss here.
            handle.write(f"\nIteration {iter_idx}:\n")
            for system_name, system_pmf_values in curr_pmf_values.items():
                for system_temp, pmf_values in system_pmf_values.items():
                    handle.write(
                        f"- {system_name}, {system_temp}K: "
                        f"{pprint.pformat({w: float(v) for w, v in pmf_values['contact_share'].items()})}\n"
                    )
        with open(contact_share_by_pair_path, "a") as handle:
            # Six-pair diagnostic (2026-08-20 extension), same weight-zero
            # status as contact_share_path above -- never part of the loss.
            handle.write(f"\nIteration {iter_idx}:\n")
            for system_name, system_pmf_values in curr_pmf_values.items():
                for system_temp, pmf_values in system_pmf_values.items():
                    handle.write(
                        f"- {system_name}, {system_temp}K: "
                        f"{pprint.pformat({w: {p: float(s) for p, s in pair_shares.items()} for w, pair_shares in pmf_values['six_pair_share'].items()})}\n"
                    )
        with open(contact_count_by_pair_path, "a") as handle:
            # Six-pair raw counts (2026-08-23), identical structure to
            # contact_share_by_pair_path above. Weight zero, never in the loss.
            handle.write(f"\nIteration {iter_idx}:\n")
            for system_name, system_pmf_values in curr_pmf_values.items():
                for system_temp, pmf_values in system_pmf_values.items():
                    handle.write(
                        f"- {system_name}, {system_temp}K: "
                        f"{pprint.pformat({w: {p: float(c) for p, c in pair_counts.items()} for w, pair_counts in pmf_values['six_pair_count'].items()})}\n"
                    )

        # --freeze-groups (plan SS5.1b): zero the gradient for frozen groups
        # so Adagrad's accumulator stays at 0 and the scale never moves.
        grads = {"lj_groups": {"log_scales": grads["lj_groups"]["log_scales"] * trainable_mask}}

        update_start = time.time()
        if use_lm:
            # Gate the duplicated residual arithmetic against loss_fn itself, once.
            if not lm_consistency_checked:
                rebuilt, gap = lm_check_consistency(params, all_msim_info, curr_total_loss)
                print(f"[lm] consistency gate passed: residual vector rebuilds the loss as "
                      f"{rebuilt:.10f} against loss_fn's {float(curr_total_loss):.10f} "
                      f"(difference {gap:.2e})", flush=True)
                lm_consistency_checked = True
            params, opt_state, lm_record = lm_step(params, opt_state, all_msim_info, curr_total_loss)
            with open(lm_log_path, "a") as handle:
                handle.write(
                    f"Iteration {iter_idx}: accepted={lm_record['accepted']} "
                    f"attempts={lm_record['attempts']} mu {lm_record['mu_before']:.4g} -> "
                    f"{lm_record.get('mu_after', lm_record['mu_before']):.4g} "
                    f"F {lm_record['objective_before']:.6f} -> {lm_record['objective_after']:.6f} "
                    f"step_norm={lm_record['step_norm']:.6f} rescaled={lm_record['rescaled']} "
                    f"gate_gap={lm_record['gate_gap']:.3e}\n"
                )
        else:
            updates, opt_state = optimizer.update(grads, opt_state, params)
            params = optax.apply_updates(params, updates)

        # Optional hard bounds s_g in [scale_lo, scale_hi] (plan SS5.2/SS8.2; none by default since
        # 2026-09-14, when log_scale_lo/hi are -inf/+inf and this clip changes nothing): project
        # after the step and log every group that hit a bound.
        raw_log_scales = params["lj_groups"]["log_scales"]
        clipped_log_scales = jnp.clip(raw_log_scales, log_scale_lo, log_scale_hi)
        bounds_hit = {
            GROUP_ORDER[i]: bool(float(clipped_log_scales[i]) != float(raw_log_scales[i]))
            for i in range(len(GROUP_ORDER))
        }
        params = {"lj_groups": {"log_scales": clipped_log_scales}}
        with open(bounds_hit_path, "a") as handle:
            handle.write(f"\nIteration {iter_idx}: {pprint.pformat(bounds_hit)}\n")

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
            curr_pmf_values,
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
        description=(
            "Optimize MARTINI-3 FF dimer-PMF grouped LJ epsilon parameters against the "
            "Martini 2.1-E association free-energy curve (plan_FF_PMF.md)."
        )
    )

    parser.add_argument("--run-name", type=str, help="Run name", required=True)
    parser.add_argument("--seed", type=int, default=0, help="Random seed")
    parser.add_argument("--checkpoint-every", type=int, default=25, help="Checkpoint frequency")
    parser.add_argument(
        "--group-scheme",
        type=str,
        choices=["lumped", "split"],
        default="lumped",
        help=(
            "'lumped' (default) is today's exact 5 grouped-LJ-epsilon scales, byte-identical to "
            "every run before 2026-08-16. 'split' is the 9-group bead-size split (plan SS15) -- "
            "every ring group ('aromatic_aromatic'/'aromatic_backbone'/'aromatic_water') is split "
            "into its Small (S_ring, bead SC4) and Tiny (T_ring, beads SC2/SC3 = TC5) halves; "
            "backbone_backbone and backbone_water are unchanged, since both backbone beads and "
            "all water beads are the same size in this system (plan SS15.1)."
        ),
    )

    parser.add_argument("--serial", action="store_true")
    parser.add_argument("--use-ray", action="store_true")

    parser.add_argument(
        "--gromacs-path", type=str, required=True, help="GROMACS executable prefix, e.g. gmx or gmx_mpi"
    )

    parser.add_argument(
        "--n-eq-steps-per-sim",
        type=int,
        default=100000,
        help="# of per-window equilibration steps, discarded (2 ns at dt 0.020, plan SS6.2)",
    )
    parser.add_argument(
        "--n-steps-per-sim",
        type=int,
        default=1000000,
        help="# of per-window production steps (20 ns at dt 0.020, plan SS6.2)",
    )
    parser.add_argument(
        "--sample-every",
        type=int,
        default=1000,
        help="Frequency of sampling conformations (20 ps at dt 0.020 -> 1000 frames/window, plan SS6.2)",
    )

    parser.add_argument(
        "--optimizer-type",
        type=str,
        default="adagrad",
        choices=["adam", "rmsprop", "lamb", "adagrad", "lbfgs", "lars", "fromage", "yogi", "sgd", "lm"],
        help="Type of optimizer. 'lm' is Levenberg-Marquardt (added 2026-08-27, "
             "important.md Q104/Q105): a damped Gauss-Newton step on the 21-point "
             "residual vector, with its own trust region. It does NOT go through "
             "optax -- see the lm_step() closure in run().",
    )
    parser.add_argument(
        "--lm-damping-init", type=float, default=1e-2,
        help="Levenberg-Marquardt initial damping mu (ignored by every other rule). "
             "Large mu = short gradient-like step, small mu = full Newton step.",
    )
    parser.add_argument(
        "--lm-damping-up", type=float, default=3.0,
        help="Factor mu is multiplied by when a trial step does NOT reduce the loss.",
    )
    parser.add_argument(
        "--lm-damping-down", type=float, default=0.5,
        help="Factor mu is multiplied by when a trial step IS accepted.",
    )
    parser.add_argument(
        "--lm-max-attempts", type=int, default=6,
        help="Trial steps per iteration before Levenberg-Marquardt gives up and only raises mu.",
    )
    parser.add_argument(
        "--lm-max-step", type=float, default=0.05,
        help="Hard cap on the Euclidean norm of one Levenberg-Marquardt step in log space. "
             "A step larger than this is rescaled. Protects the reweighting: the effective "
             "sample size collapses on a too-large step and the DiffTRe identity fails with it.",
    )
    parser.add_argument(
        "--min-neff-factor",
        type=float,
        default=0.90,
        help=(
            "Factor for determining min Neff (chemtrain's DiffTRe default, plan SS8.3). "
            "Raised 0.50 -> 0.90 2026-08-14 (user standing hyperparameter change) for runs "
            "launched from this date forward; already-running campaigns keep whatever value "
            "they were launched with."
        ),
    )
    parser.add_argument(
        "--max-approx-iters",
        type=int,
        default=5,
        help=(
            "Maximum number of iterations before resampling. Lowered 8 -> 5 2026-08-14 (user "
            "standing hyperparameter change) for runs launched from this date forward."
        ),
    )
    parser.add_argument(
        "--n-iters",
        type=int,
        default=50,
        help=(
            "Number of iterations of gradient descent. Lowered 200 -> 50 2026-08-14 (user "
            "standing hyperparameter change) for runs launched from this date forward."
        ),
    )
    parser.add_argument("--lr", type=float, default=0.01, help="Learning rate")
    parser.add_argument(
        "--targets-dir",
        type=str,
        required=True,
        help="Directory specifying JSON-formatted .yaml files for FF dimer-PMF targets",
    )
    parser.add_argument("--save-every", type=int, default=5, help="Frequency of saving parameters")
    parser.add_argument("--continue-opt", action="store_true")
    parser.add_argument(
        "--ray-num-cpus",
        type=int,
        default=1,
        help=(
            "Optional number of CPUs (OpenMP threads) per ray worker -- per WINDOW, not per "
            "1200-FF box (plan SS8.3). 1 thread/window at --window-concurrency 31 is the "
            "measured-fastest configuration on this shared machine (plan Phase 4b.2, report.pdf "
            "SS10.3): 31x1 finishes a round in 80.6s vs 86.4s for 16x2 and 123.7s for 8x4, while "
            "using half the machine's cores."
        ),
    )
    parser.add_argument(
        "--ray-num-gpus",
        type=int,
        default=0,
        help="Optional number of GPUs per ray worker -- a ~1000-bead window is CPU-bound (plan SS8.3)",
    )
    parser.add_argument(
        "--pmf-gamma-boost", type=str, default="",
        help="Reweight part of one system's PMF residual: SYSTEM:LO:HI:FACTOR, with LO "
             "and HI in NM, comma-separated for several systems. Multiplies the per-point "
             "weight of every fit point in [LO, HI] by FACTOR, then renormalises so the "
             "weights still sum to 1. Systems not named are left uniform. Empty (the "
             "default) is uniform everywhere, byte-identical to every run before "
             "2026-08-28. The SYSTEM name is required because a joint run fits a dimer "
             "curve over 0.45-1.45 nm and an 80-mer curve over 2.80-4.90 nm through the "
             "same code. Example: --pmf-gamma-boost FFdimer:0.75:1.05:3 weights the "
             "7.5-10.5 A dimer shoulder three times as heavily as the rest, which "
             "otherwise contributes 5-15 %% of the residual against a 33 %% share of "
             "the points.")
    parser.add_argument("--output-dir", type=str, default="output/", help="Directory for output")

    parser.add_argument(
        "--peptide-selection",
        default="name BB or name SC1 or name SC2 or name SC3",
        help="MDAnalysis selection that isolates peptide beads",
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
        "--pair-scope",
        choices=["intermolecular", "all_selected"],
        default="intermolecular",
        help="Which FF-FF contacts are included in the peptide-peptide reweighting groups",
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
        "--initial-aromatic-aromatic-scale",
        "--initial-aromatic-ff-scale",
        dest="initial_aromatic_aromatic_scale",
        type=float,
        default=1.0,
        help="Initial scale for the aromatic<->aromatic LJ epsilon group (--initial-aromatic-ff-scale kept as an alias)",
    )
    parser.add_argument(
        "--initial-aromatic-backbone-scale",
        type=float,
        default=1.0,
        help="Initial scale for the aromatic<->backbone LJ epsilon group (new group, plan SS5.1)",
    )
    parser.add_argument(
        "--initial-aromatic-water-scale",
        type=float,
        default=1.0,
        help="Initial scale for the aromatic<->water LJ epsilon group",
    )
    parser.add_argument(
        "--initial-backbone-water-scale",
        type=float,
        default=1.0,
        help="Initial scale for the backbone<->water LJ epsilon group",
    )
    parser.add_argument(
        "--initial-backbone-backbone-scale",
        type=float,
        default=1.0,
        help=(
            "Initial scale for the backbone<->backbone LJ epsilon group (5th group, added "
            "2026-08-14; deepest LJ well in the system, roughly a fifth of total peptide-peptide "
            "epsilon -- important.md Q35.8 'NEW GAP')"
        ),
    )
    # ---- --group-scheme split, the 7 new group's initial scales (plan SS15.4.4) --
    # aromatic_aromatic/aromatic_backbone/aromatic_water each split into an S_ring
    # and a T_ring half; backbone_backbone/backbone_water are unchanged and keep
    # their existing --initial-backbone-*-scale flags above.
    parser.add_argument(
        "--initial-s-ring-s-ring-scale",
        type=float,
        default=1.0,
        help="Initial scale for the S_ring<->S_ring LJ epsilon group (split scheme; parent aromatic_aromatic)",
    )
    parser.add_argument(
        "--initial-s-ring-t-ring-scale",
        type=float,
        default=1.0,
        help="Initial scale for the S_ring<->T_ring LJ epsilon group (split scheme; parent aromatic_aromatic)",
    )
    parser.add_argument(
        "--initial-t-ring-t-ring-scale",
        type=float,
        default=1.0,
        help="Initial scale for the T_ring<->T_ring LJ epsilon group (split scheme; parent aromatic_aromatic)",
    )
    parser.add_argument(
        "--initial-s-ring-backbone-scale",
        type=float,
        default=1.0,
        help="Initial scale for the S_ring<->backbone LJ epsilon group (split scheme; parent aromatic_backbone)",
    )
    parser.add_argument(
        "--initial-t-ring-backbone-scale",
        type=float,
        default=1.0,
        help="Initial scale for the T_ring<->backbone LJ epsilon group (split scheme; parent aromatic_backbone)",
    )
    parser.add_argument(
        "--initial-s-ring-water-scale",
        type=float,
        default=1.0,
        help="Initial scale for the S_ring<->water LJ epsilon group (split scheme; parent aromatic_water)",
    )
    parser.add_argument(
        "--initial-t-ring-water-scale",
        type=float,
        default=1.0,
        help="Initial scale for the T_ring<->water LJ epsilon group (split scheme; parent aromatic_water)",
    )
    parser.add_argument(
        "--include-water-water",
        action="store_true",
        default=False,
        help=(
            "Opt-in 10th trainable group, split scheme only: water<->water LJ epsilon. Reopened "
            "2026-08-21 after a direct freezing test cleared the freezing-boundary objection that "
            "previously closed it permanently (important.md Q67); the other four objections "
            "(energy-scale dominance, ~20x reweighting cost, zero loss sensitivity, degeneracy) "
            "still predict a weak, expensive parameter -- plan_FF_PMF.md sec29 items 5-6"
        ),
    )
    parser.add_argument(
        "--initial-water-water-scale",
        type=float,
        default=1.0,
        help="Initial scale for the water<->water LJ epsilon group (only used with --include-water-water)",
    )
    parser.add_argument(
        "--lj-cutoff-nm",
        type=float,
        default=1.1,
        help="LJ cutoff in nm used when precomputing the FF-related base energies",
    )

    # ---- Dimer-PMF-specific (plan_FF_PMF.md SS8.2) ----------------
    parser.add_argument("--r-min", type=float, default=0.30, help="Umbrella window range, lower bound (nm)")
    parser.add_argument("--r-max", type=float, default=1.80, help="Umbrella window range, upper bound (nm)")
    parser.add_argument("--window-spacing", type=float, default=0.05, help="Umbrella window spacing (nm)")
    parser.add_argument("--umbrella-k", type=float, default=1000.0, help="Umbrella spring constant, kJ/mol/nm^2")
    parser.add_argument(
        "--pmf-estimator",
        type=str,
        default="umbrella_integration",
        choices=["umbrella_integration"],
        help="Only umbrella_integration is implemented; mean_force (the simpler cross-check) is future work",
    )
    parser.add_argument("--pmf-fit-lo", type=float, default=0.45, help="Loss-grid lower bound (nm)")
    parser.add_argument("--pmf-fit-hi", type=float, default=1.45, help="Loss-grid upper bound (nm)")
    parser.add_argument("--plateau-lo", type=float, default=1.50, help="Plateau-reference lower bound (nm)")
    parser.add_argument("--plateau-hi", type=float, default=1.75, help="Plateau-reference upper bound (nm)")
    parser.add_argument(
        "--pmf-tolerance-kJ",
        type=float,
        default=1.0,
        help="Per-bin tolerance floor, kJ/mol -- the measured protocol systematic (plan SS4.3)",
    )
    parser.add_argument("--huber-delta", type=float, default=3.0, help="Huber delta; 0 -> plain squares")
    parser.add_argument(
        "--drift-lambda-aromatic-backbone",
        type=float,
        default=0.02,
        help="Drift-regularizer weight for aromatic_backbone -- spend this group first (plan SS5.1b)",
    )
    parser.add_argument(
        "--drift-lambda-aromatic-aromatic",
        type=float,
        default=0.20,
        help="Drift-regularizer weight for aromatic_aromatic -- borrow ring<->ring only when you must",
    )
    parser.add_argument(
        "--drift-lambda-water",
        type=float,
        default=0.50,
        help="Drift-regularizer weight applied to both water groups if they are ever unfrozen",
    )
    parser.add_argument(
        "--drift-lambda-backbone-backbone",
        type=float,
        default=0.20,
        help=(
            "Drift-regularizer weight for backbone_backbone -- deepest LJ well in the system "
            "(Q35.8); regularize like aromatic_aromatic, not the low-friction aromatic_backbone "
            "channel"
        ),
    )
    parser.add_argument(
        "--drift-lambda-water-water",
        type=float,
        default=0.50,
        help="Drift-regularizer weight for water_water (only used with --include-water-water); "
             "defaults to the same 0.50 as the other water groups -- Q67 found no observable "
             "constrains this parameter, so a strong-ish prior toward stock is the conservative choice",
    )
    parser.add_argument(
        "--drift-split-normalize",
        dest="drift_split_normalize",
        action="store_true",
        default=True,
        help=(
            "Default ON (plan SS15.5). When --group-scheme split, divide each split group's "
            "drift-lambda by its parent's child count, so a coherent joint move of all of a "
            "parent's children is penalised exactly as hard as the parent's own move was -- "
            "without this, splitting a group into k children silently multiplies the drift "
            "prior's strength by k (same bug class as the Phase 8 drift doubling)."
        ),
    )
    parser.add_argument(
        "--no-drift-split-normalize",
        dest="drift_split_normalize",
        action="store_false",
        help="Disable --drift-split-normalize: each split child keeps its parent's full lambda unchanged.",
    )
    parser.add_argument(
        "--contact-weight",
        type=float,
        default=0.0,
        help=(
            "SC<->BB contact-share loss weight. Measured and rejected at the dimer stage "
            "(FINDINGS-2026-08-08 SS7): must stay 0.0. The observable is still computed and "
            "logged every iteration as a diagnostic."
        ),
    )
    parser.add_argument("--scale-lo", type=float, default=None,
                        help="Optional hard lower bound on every s_g. Default: none, since 2026-09-14 "
                             "(it was 0.70; important.md Q147). 0 also means none. A --continue-opt "
                             "run keeps the value in its own log/params.txt unless this flag is given.")
    parser.add_argument("--scale-hi", type=float, default=None,
                        help="Optional hard upper bound on every s_g. Default: none, since 2026-09-14 "
                             "(it was 1.60; important.md Q147). inf also means none. A --continue-opt "
                             "run keeps the value in its own log/params.txt unless this flag is given.")
    parser.add_argument(
        "--freeze-groups",
        type=str,
        default="aromatic_water,backbone_water",
        help="Comma-separated group names held at their initial scale (Stage 1 default, plan SS5.1b)",
    )
    parser.add_argument(
        "--window-concurrency",
        type=int,
        default=31,
        help=(
            "Maximum number of GROMACS processes (grompp/mdrun) running at once across all "
            "windows. 31 (one per window, plan Phase 4b.2) was measured fastest on this shared "
            "machine at 31x1 thread -- faster than 62 cores' worth of 31x2, and it leaves half "
            "the machine free for other users."
        ),
    )
    parser.add_argument(
        "--warm-start-windows",
        action="store_true",
        help=(
            "Off by default (plan SS6.3): every resample cold-starts every window from the "
            "SAME frozen bank. Pass this flag only for a one-off cost comparison against "
            "per-window warm starting from the previous iteration's md.gro."
        ),
    )

    return parser


if __name__ == "__main__":
    parser = get_parser()
    run(vars(parser.parse_args()))
