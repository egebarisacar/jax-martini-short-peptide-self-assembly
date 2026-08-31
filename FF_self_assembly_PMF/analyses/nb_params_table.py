#!/usr/bin/env python3
"""nb_params_table.py -- the sigma/epsilon parameter table for every finished
optimizer run: stock Martini 3, the run's own optimized set, and Martini
2.1-E, for every nonbonded term the run actually trained.

THE FINDING THIS TABLE EXISTS TO SHOW (verify by reading rebuild_optimized_itp.py,
do not re-derive): **sigma is never written by the optimizer.**
rebuild_optimized_itp.py passes base_lj_sigmas through apply_group_scales_to_epsilons
completely untouched -- only epsilon is scaled. Checked directly by diffing
every shipped martini_v3.0.0_optimized.itp against the stock matrix, over
every explicit line in the stock file's own [ nonbond_params ] section
(355,746 lines): sigma changes in 0 of 355,746 lines, for every one of the
12 runs that has a rebuilt file. The "optimized sigma" column is therefore
IDENTICAL to the stock column in every row of every table this script
writes -- stated in the caption, not left for the reader to notice as an
apparent bug (rules.md R3.1 already carries this as the standing decision;
important.md Q62 records the measurement).

THE SITE GRID. Reuses contact_share_common.py's six peptide-peptide site
pairs (SC1_SC1, SC1_SC23, SC23_SC23, SC1_BB, SC23_BB, BB_BB) -- "one
definition of the classification" extended to a second table. This script
adds the three peptide-water pairs (S_ring_water, T_ring_water,
backbone_water) and the water-water reference row, none of which
contact_share_common.py's own peptide-peptide-only classification needs
(peptide-water contacts are explicitly out of scope for THAT table --
plan section 9). Together these are exactly opt_wet_m3.GROUP_ORDER_SPLIT's
nine groups plus water-water, which is in no mask under any scheme.

THE WATER-BEAD-TYPE FOOTNOTE. params.txt's water_bead_types is W,SW,TW --
every *_water group's mask therefore covers three water bead types, not
one, which is why a *_water group's own "pairs scaled" count (verified
against the shipped matrices, see G2) is 2-3x what a naive per-physical-bead
count would suggest. This table's own rows show ONLY the physical bead type
this FF+water system actually instantiates (W for Martini 3, P4 for
Martini 2.1-E) -- SW and TW appear in no topology this project runs, only
in the shipped parameter matrix, scaled identically to W for consistency.

THE THREE GROUP STATES. A group in the run's own scheme
(opt_wet_m3.GROUP_ORDER, after configure_group_scheme) is exactly one of:
  TRAINED             its scale differs from 1.0 at some logged iteration.
  FROZEN at 1.000      present in every logged iteration, always exactly 1.0
                       (--freeze-groups).
  NOT IN THIS SCHEME   absent from every logged iteration entirely -- the
                       group did not exist when the run launched (e.g.
                       backbone_backbone for the phase6 family). Multiplier
                       defaults to 1.0, matching rebuild_optimized_itp.py's
                       own printed-NOTE convention exactly.
Determined FROM THE DATA (was the scale ever != 1.0 at any logged
iteration), not from params.txt's freeze_groups alone -- that field records
only the LAST invocation of a possibly-resumed run and is not authoritative
on its own (dimer-5p-50iter-adagrad's, formerly phase9-dimer-5p-50iter, own params.txt says n_iters: 10,
continue_opt: True, i.e. this "50iter"-named run actually logged 60
iterations, 0-59, because it was resumed for 10 more).

THE COHESION SUMS. C_pp = sum over peptide-peptide site pairs of
n * |B2(sigma, eps)|; C_pw the same over peptide-water pairs; R = C_pp/C_pw.
Summed PER BEAD PAIR, never over a group mean -- |B2| is not linear in eps,
and Martini 2.1's backbone_backbone group holds three different eps values
(Qd-Qd 5.000, Qd-Qa 5.600, Qa-Qa 5.000, count-weighted mean 5.300 -- summing
per pair gives the correct C_pp=31.19/R=4.697 for M2.1-E; averaging first
gives the wrong 31.16). b2_magnitude/u_lj below are a direct port of
reports/report_generation_codes/martini_ff_water_tables.py's own functions
of the same name (same KT, same RC, same potential-shift LJ) -- read that
file before touching this one; it is the reference implementation this
script's own numbers are cross-checked against (G4/G5).
"""
from __future__ import annotations

import ast
import csv
import math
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

FORK_DIR = Path(__file__).resolve().parent.parent
_ANALYSES_DIR = Path(__file__).resolve().parent
if str(FORK_DIR) not in sys.path:
    sys.path.insert(0, str(FORK_DIR))
if str(_ANALYSES_DIR) not in sys.path:
    sys.path.insert(0, str(_ANALYSES_DIR))

import opt_wet_m3 as m
import contact_share_common as csc
import plot_pmf_iteration as ppi

SCRIPT_VERSION = "2026-08-20"

# --------------------------------------------------------------------------
# Physics -- ported from martini_ff_water_tables.py (module docstring), not
# imported, since that script lives under reports/report_generation_codes/
# and is structured as a standalone generator, not a library. Same KT, same
# RC, same potential-shift LJ, so numbers agree exactly (G4/G5).
# --------------------------------------------------------------------------
KT_303 = 303.0 * 0.0083144621   # kJ/mol -- 303 K, matches this fork's gen_temp default
RC_NM_DEFAULT = 1.1             # nm -- matches --lj-cutoff-nm's own default


def u_lj(r, sigma, eps, rc):
    s6 = (sigma / r) ** 6
    sc6 = (sigma / rc) ** 6
    return 4 * eps * (s6 * s6 - s6) - 4 * eps * (sc6 * sc6 - sc6)


def b2_magnitude(sigma, eps, rc=RC_NM_DEFAULT, kt=KT_303):
    """|B2| in nm^3, the magnitude of the pairwise second-virial integral --
    a pair-counting cohesion index, not a molecular second virial
    coefficient (martini_ff_water_tables.py's own caveat, carried over
    verbatim)."""
    if sigma <= 0:
        return 0.0
    r = onp.linspace(1e-3, rc, 300_000)
    boltz = onp.exp(-onp.clip(u_lj(r, sigma, eps, rc), -50 * kt, 200 * kt) / kt) - 1.0
    return abs(float(-2 * math.pi * onp.trapz(boltz * r * r, r)))


# --------------------------------------------------------------------------
# Nonbonded-matrix parsing -- reads the EXPLICIT lines of a martini itp's
# [ nonbond_params ] section directly (not utils.read_lj_params's zero-filled
# 844x844 matrix), so a diff against another such parse reproduces exactly
# the "355,746 lines" convention this fork's own verification used (G1) --
# the stock file has 355,746 explicit lines, one per unordered bead-type
# pair EXCLUDING self-pairs, plus 843 self-pair lines folded into that same
# count (measured 2026-08-20; 844 bead types, one of which carries no
# explicit self-pair line at all).
# --------------------------------------------------------------------------

def parse_nonbond_sigeps_lines(itp_path):
    """Martini 3 format: "type1 type2 1 sigma eps" -- sigma/eps already."""
    out = {}
    in_section = False
    for raw_line in Path(itp_path).read_text().splitlines():
        line = raw_line.strip()
        if line == "[ nonbond_params ]":
            in_section = True
            continue
        if line.startswith("["):
            in_section = False
            continue
        if not in_section:
            continue
        toks = line.split()
        if len(toks) != 5:
            continue
        t1, t2, one, sigma, eps = toks
        out[tuple(sorted((t1, t2)))] = (float(sigma), float(eps))
    return out


def parse_nonbond_c6c12_lines(itp_path):
    """Martini 2.1 format: "type1 type2 1 C6 C12" -- convert via
    sigma = (C12/C6)^(1/6), eps = C6^2 / (4*C12) (module docstring's Sources
    note, identical to martini_param_census.py's own convention)."""
    out = {}
    in_section = False
    for raw_line in Path(itp_path).read_text().splitlines():
        line = raw_line.split(";", 1)[0].strip()
        if line == "[ nonbond_params ]":
            in_section = True
            continue
        if line.startswith("["):
            in_section = False
            continue
        if not in_section or not line:
            continue
        toks = line.split()
        if len(toks) != 5:
            continue
        t1, t2, one, c6_str, c12_str = toks
        c6, c12 = float(c6_str), float(c12_str)
        if c6 <= 0 or c12 <= 0:
            continue
        sigma = (c12 / c6) ** (1.0 / 6.0)
        eps = c6 ** 2 / (4.0 * c12)
        out[tuple(sorted((t1, t2)))] = (sigma, eps)
    return out


STOCK_M3_ITP = FORK_DIR / "data" / "params" / "m3" / m.NONBONDED_FILE_NAME
M21E_ITP = FORK_DIR / "targets" / "ff_tube_303K" / "martini_v2.1.itp"
DEFAULT_PEPTIDE_ITP = FORK_DIR / "targets" / "ff_dimer_303K" / "FF_cg.itp"

_STOCK_M3_CACHE = None
_M21E_CACHE = None


def stock_m3_pairs():
    global _STOCK_M3_CACHE
    if _STOCK_M3_CACHE is None:
        _STOCK_M3_CACHE = parse_nonbond_sigeps_lines(STOCK_M3_ITP)
    return _STOCK_M3_CACHE


def m21e_pairs():
    global _M21E_CACHE
    if _M21E_CACHE is None:
        _M21E_CACHE = parse_nonbond_c6c12_lines(M21E_ITP)
    return _M21E_CACHE


def lookup(pairs, t1, t2):
    return pairs[tuple(sorted((t1, t2)))]


# --------------------------------------------------------------------------
# The site grid (module docstring). Reuses contact_share_common's six
# peptide-peptide pairs; adds the three peptide-water pairs and water-water.
# Site pool names match opt_wet_m3.GROUP_PAIR_SPECS_SPLIT's own pool names
# ("S_ring", "T_ring", "backbone", "water") so the FINE_GROUP_ORDER below is
# opt_wet_m3.GROUP_ORDER_SPLIT verbatim -- not re-typed.
# --------------------------------------------------------------------------
FINE_GROUP_ORDER = list(m.GROUP_ORDER_SPLIT)   # the nine columns, fixed order
FINE_GROUP_PAIR_SPECS = dict(m.GROUP_PAIR_SPECS_SPLIT)   # {group: (left_pool, right_pool, is_pp)}
FINE_GROUP_PARENT = dict(m.GROUP_PARENT_SPLIT)           # {split_name: lumped_parent_name}

FINE_GROUP_WORDS = {
    "S_ring_S_ring": csc.PAIR_WORDS["SC1_SC1"],
    "S_ring_T_ring": csc.PAIR_WORDS["SC1_SC23"],
    "T_ring_T_ring": csc.PAIR_WORDS["SC23_SC23"],
    "S_ring_backbone": csc.PAIR_WORDS["SC1_BB"],
    "T_ring_backbone": csc.PAIR_WORDS["SC23_BB"],
    "backbone_backbone": csc.PAIR_WORDS["BB_BB"],
    "S_ring_water": "inner ring / water",
    "T_ring_water": "outer ring / water",
    "backbone_water": "backbone / water",
}
WATER_WATER_WORDS = "water / water"

# Short column headers for the cross-run table (section 5.2) -- a naive
# name.replace("_", "\n") splits e.g. "S_ring_S_ring" into four awkward
# fragments; these read as two short lines instead.
FINE_GROUP_SHORT_HEADER = {
    "S_ring_S_ring": "SC1 <->\nSC1",
    "S_ring_T_ring": "SC1 <->\nSC2/SC3",
    "T_ring_T_ring": "SC2/SC3 <->\nSC2/SC3",
    "S_ring_backbone": "SC1 <->\nbackbone",
    "T_ring_backbone": "SC2/SC3 <->\nbackbone",
    "S_ring_water": "SC1 <->\nwater",
    "T_ring_water": "SC2/SC3 <->\nwater",
    "backbone_backbone": "backbone <->\nbackbone",
    "backbone_water": "backbone <->\nwater",
}

# n: intermolecular bead-pair count between two FF molecules, or per FF
# molecule against one water bead (section 5.1's own table, itself a
# coarse-BB reduction of martini_ff_water_tables.py's SITE_COUNT-based
# site_pair_count() -- verified to reproduce that function's own numbers
# with BB = BBp+BBn merged, 2026-08-20).
N_FINE = {
    "S_ring_S_ring": 4, "S_ring_T_ring": 16, "T_ring_T_ring": 16,
    "S_ring_backbone": 8, "T_ring_backbone": 16,
    "S_ring_water": 2, "T_ring_water": 4,
    "backbone_backbone": 4, "backbone_water": 2,
}
N_WATER_WATER = 1

# Fine 5-site grid (BBp/BBn kept separate), used ONLY inside the cohesion
# sums -- required for Martini 2.1-E, whose backbone-backbone epsilon is
# NOT uniform (Qd-Qd/Qd-Qa/Qa-Qa differ); |B2| is not linear in epsilon, so
# collapsing to the coarse BB grid before summing gives the wrong C_pp
# (module docstring). For Martini 3 (BBp=BBn=Q5 always) this reduces to the
# same numbers as the coarse grid; kept identical code path either way so
# there is exactly one cohesion implementation, not two that must agree.
_FINE5_SITE_COUNT = {"BBp": 1, "BBn": 1, "S_ring": 2, "T_ring": 4}
_FINE5_GROUP_OF = {
    frozenset(("BBp", "BBp")): "backbone_backbone",
    frozenset(("BBp", "BBn")): "backbone_backbone",
    frozenset(("BBn", "BBn")): "backbone_backbone",
    frozenset(("BBp", "S_ring")): "S_ring_backbone",
    frozenset(("BBn", "S_ring")): "S_ring_backbone",
    frozenset(("BBp", "T_ring")): "T_ring_backbone",
    frozenset(("BBn", "T_ring")): "T_ring_backbone",
    frozenset(("S_ring", "S_ring")): "S_ring_S_ring",
    frozenset(("S_ring", "T_ring")): "S_ring_T_ring",
    frozenset(("T_ring", "T_ring")): "T_ring_T_ring",
    frozenset(("BBp", "water")): "backbone_water",
    frozenset(("BBn", "water")): "backbone_water",
    frozenset(("S_ring", "water")): "S_ring_water",
    frozenset(("T_ring", "water")): "T_ring_water",
}
_FINE5_SITE_PAIRS = [
    ("BBp", "BBp"), ("BBp", "BBn"), ("BBn", "BBn"),
    ("BBp", "S_ring"), ("BBn", "S_ring"), ("BBp", "T_ring"), ("BBn", "T_ring"),
    ("S_ring", "S_ring"), ("S_ring", "T_ring"), ("T_ring", "T_ring"),
    ("BBp", "water"), ("BBn", "water"), ("S_ring", "water"), ("T_ring", "water"),
]


def _fine5_site_pair_count(a, b):
    if "water" in (a, b):
        return _FINE5_SITE_COUNT[a if b == "water" else b]
    if a == b:
        return _FINE5_SITE_COUNT[a] * _FINE5_SITE_COUNT[b]
    return 2 * _FINE5_SITE_COUNT[a] * _FINE5_SITE_COUNT[b]


def compute_cohesion(pairs, bead_types, scales_by_fine_group, rc_nm=RC_NM_DEFAULT):
    """pairs: a stock_m3_pairs()- or m21e_pairs()-shaped {(t1,t2): (sigma,eps)}
    dict. bead_types: {"BBp": type, "BBn": type, "S_ring": type,
    "T_ring": type, "water": type}. scales_by_fine_group:
    {fine_group_name: multiplier}, missing groups default to 1.0 (matches
    rebuild_optimized_itp.py's own convention for a group not in this
    scheme)."""
    e_pp = c_pp = e_pw = c_pw = 0.0
    for a, b in _FINE5_SITE_PAIRS:
        group = _FINE5_GROUP_OF[frozenset((a, b))]
        n = _fine5_site_pair_count(a, b)
        sigma, eps = lookup(pairs, bead_types[a], bead_types[b])
        eps = eps * scales_by_fine_group.get(group, 1.0)
        if "water" in (a, b):
            e_pw += n * eps
            c_pw += n * b2_magnitude(sigma, eps, rc=rc_nm)
        else:
            e_pp += n * eps
            c_pp += n * b2_magnitude(sigma, eps, rc=rc_nm)
    return {"eps_pp": e_pp, "C_pp": c_pp, "eps_pw": e_pw, "C_pw": c_pw,
            "R": (c_pp / c_pw) if c_pw else float("nan")}


# --------------------------------------------------------------------------
# Bead-type resolution. Every run in this fork's phase6/9/13 families uses
# stock Martini 3 bead types (SC4/TC5/Q5) -- no bead swap, no --nonbonded-
# file override (unlike sixff_panel_800mol) -- so ONE peptide itp
# (targets/ff_dimer_303K/FF_cg.itp, rebuild_optimized_itp.py's own default)
# resolves every run's M3 side; asserted, not assumed.
# --------------------------------------------------------------------------

def resolve_m3_types(peptide_itp_path=DEFAULT_PEPTIDE_ITP):
    """COARSE pool names (matches FINE_GROUP_PAIR_SPECS / GROUP_PAIR_SPECS_SPLIT's
    own pool names: "S_ring", "T_ring", "backbone", "water") -- used for
    every row lookup. See m3_types_fine() below for the FIVE-site
    (BBp/BBn-split) version compute_cohesion needs."""
    bt = csc.read_bead_types_from_itp(peptide_itp_path)
    for site, key in (("BB", "BB"), ("SC1", "SC1"), ("SC2/SC3", "SC2_SC3")):
        if len(bt.get(key, [])) != 1:
            raise ValueError(
                f"{peptide_itp_path} does not carry exactly one bead type for {site} "
                f"(found {bt.get(key)}) -- this script assumes every phase6/9/13 run "
                "uses stock, unswapped Martini 3 bead types"
            )
    return {"backbone": bt["BB"][0], "S_ring": bt["SC1"][0], "T_ring": bt["SC2_SC3"][0], "water": "W"}


def m3_types_fine(coarse_types):
    """M3's backbone is Q5 on both residues (charge differs, +1/-1, but the
    bead TYPE and hence every LJ parameter is identical -- Q59.1 census), so
    BBp and BBn both resolve to the SAME coarse "backbone" type."""
    return {"BBp": coarse_types["backbone"], "BBn": coarse_types["backbone"],
            "S_ring": coarse_types["S_ring"], "T_ring": coarse_types["T_ring"],
            "water": coarse_types["water"]}


# Martini 2.1-E mapping (module docstring / task section 4), fixed: SC1 and
# SC2/SC3 both carry SC4 (M2.1 has no ring size split); the two backbone
# beads differ by terminus charge (Qd = +1e, N-terminal residue 1; Qa = -1e,
# C-terminal residue 2 -- verified against FF_cg.itp's own [atoms] block,
# both martini21E and martini21C); water is P4.
#
# COARSE is used for every row lookup EXCEPT backbone_backbone (special-
# cased in build_run_table_data): Qd and Qa give the IDENTICAL sigma/eps
# against every other site (verified 2026-08-20: SC4-Qd == SC4-Qa == 0.470
# nm / 2.700 kJ/mol, Qd-P4 == Qa-P4 == 0.470 nm / 5.600 kJ/mol), so the
# choice of Qd here is arbitrary and never changes a non-backbone_backbone
# number. Only backbone_backbone itself (Qd-Qd/Qd-Qa/Qa-Qa) is non-uniform.
M21E_TYPES_COARSE = {"backbone": "Qd", "S_ring": "SC4", "T_ring": "SC4", "water": "P4"}
M21E_TYPES_FINE = {"BBp": "Qd", "BBn": "Qa", "S_ring": "SC4", "T_ring": "SC4", "water": "P4"}


# --------------------------------------------------------------------------
# Group status: TRAINED / FROZEN at 1.000 / NOT IN THIS SCHEME (module
# docstring). Determined from log/group_scales.txt's OWN data across every
# logged iteration, not from params.txt's freeze_groups alone.
# --------------------------------------------------------------------------

def read_run_scheme_and_status(run_dir):
    run_dir = Path(run_dir)
    params = ppi.parse_params(run_dir / "log" / "params.txt")
    scheme = ppi.detect_group_scheme(params)
    m.configure_group_scheme(scheme)

    blocks = ppi.parse_iteration_dict_blocks(run_dir / "log" / "group_scales.txt")
    if not blocks:
        raise ValueError(f"No 'Iteration N: {{...}}' blocks found in {run_dir / 'log' / 'group_scales.txt'}")
    last_iter = max(blocks.keys())
    last_scales = blocks[last_iter]

    status = {}
    multiplier = {}
    for g in m.GROUP_ORDER:
        seen_any = False
        seen_nontrivial = False
        for it_scales in blocks.values():
            if g in it_scales:
                seen_any = True
                if abs(float(it_scales[g]) - 1.0) > 1e-9:
                    seen_nontrivial = True
        if not seen_any:
            status[g] = "not in this scheme"
            multiplier[g] = 1.0
        elif seen_nontrivial:
            status[g] = "trained"
            multiplier[g] = float(last_scales[g])
        else:
            status[g] = "frozen at 1.000"
            multiplier[g] = float(last_scales.get(g, 1.0))

    # Cross-check against params.txt's freeze_groups (expanded through
    # parent names under split -- opt_wet_m3.expand_freeze_group_names),
    # matching every currently-TRAINED or currently-NOT-IN-THIS-SCHEME group
    # to "not frozen by CLI" and vice versa. This is a NOTE only -- the data
    # above is authoritative (params.txt reflects only the LAST invocation
    # of a possibly-resumed run, section 3's own warning).
    freeze_raw = [g.strip() for g in params.get("freeze_groups", "").split(",") if g.strip()]
    freeze_note = None
    if freeze_raw:
        try:
            expanded_freeze = m.expand_freeze_group_names(freeze_raw)
        except ValueError as exc:
            expanded_freeze = set()
            freeze_note = f"params.txt freeze_groups could not be expanded against this scheme: {exc}"
        mismatches = [
            g for g in m.GROUP_ORDER
            if (g in expanded_freeze) != (status[g] == "frozen at 1.000")
            and status[g] != "not in this scheme"
        ]
        if mismatches and freeze_note is None:
            freeze_note = (
                f"params.txt freeze_groups ({freeze_raw}) disagrees with the data-derived status "
                f"for {mismatches} -- likely a resumed run whose LAST invocation's CLI differs from "
                "an earlier one; the data-derived status above is what was actually used"
            )

    return {
        "scheme": scheme,
        "params": params,
        "last_iteration": last_iter,
        "status": status,
        "multiplier": multiplier,
        "freeze_groups_raw": freeze_raw,
        "freeze_note": freeze_note,
        "lj_cutoff_nm": float(params.get("lj_cutoff_nm", RC_NM_DEFAULT)),
        "gen_temp": float(params.get("gen_temp", 303.0)),
    }


def fine_group_effective(fine_group, scheme, status, multiplier):
    """Maps a fine (nine-column) group name to the (status, multiplier) that
    actually applies under the run's OWN scheme -- direct lookup under
    split, via FINE_GROUP_PARENT under lumped (section 5.2: "a lumped
    group's multiplier applies to all its children")."""
    key = fine_group if scheme == "split" else FINE_GROUP_PARENT[fine_group]
    return status.get(key, "not in this scheme"), multiplier.get(key, 1.0)


def active_group_children(scheme):
    """{active_group_name: [fine_group_name, ...]} -- under split this is
    {g: [g]} for each of the nine; under lumped each of the five lumped
    names maps to every fine child FINE_GROUP_PARENT sends to it."""
    if scheme == "split":
        return {g: [g] for g in FINE_GROUP_ORDER}
    children = {g: [] for g in m.GROUP_ORDER_LUMPED}
    for fine_g in FINE_GROUP_ORDER:
        children[FINE_GROUP_PARENT[fine_g]].append(fine_g)
    return children


# Martini 2.1-E's backbone_backbone is NOT uniform (module docstring) --
# (n, site_a, site_b) triples for the count-weighted display mean, matching
# _FINE5_SITE_PAIRS' own BBp/BBn entries exactly.
_M21_BACKBONE_BACKBONE_SUBPAIRS = [(1, "BBp", "BBp"), (2, "BBp", "BBn"), (1, "BBn", "BBn")]


def build_run_table_data(run_dir):
    """Assembles everything needed for one run's table (section 5.1) and
    its contribution to the cross-run table (section 5.2)."""
    run_dir = Path(run_dir)
    info = read_run_scheme_and_status(run_dir)
    scheme = info["scheme"]
    rc_nm = info["lj_cutoff_nm"]

    m3_types = resolve_m3_types()
    stock_pairs = stock_m3_pairs()
    m21_pairs = m21e_pairs()
    children_map = active_group_children(scheme)

    rows = []
    for active_group in m.GROUP_ORDER:
        multiplier = info["multiplier"][active_group]
        status = info["status"][active_group]
        for fine_group in children_map[active_group]:
            left_pool, right_pool, _is_pp = FINE_GROUP_PAIR_SPECS[fine_group]
            t1, t2 = m3_types[left_pool], m3_types[right_pool]
            stock_sigma, stock_eps = lookup(stock_pairs, t1, t2)
            opt_sigma, opt_eps = stock_sigma, stock_eps * multiplier

            if fine_group == "backbone_backbone":
                sub_vals = [
                    (n_sub, *lookup(m21_pairs, M21E_TYPES_FINE[a], M21E_TYPES_FINE[b]))
                    for n_sub, a, b in _M21_BACKBONE_BACKBONE_SUBPAIRS
                ]
                total_n = sum(v[0] for v in sub_vals)
                m21_sigma = sub_vals[0][1]
                m21_eps = sum(v[0] * v[2] for v in sub_vals) / total_n
                m21_type_pair = "Qd-Qd/Qd-Qa/Qa-Qa (mean)"
                m21_note = "*"
            else:
                t1m, t2m = M21E_TYPES_COARSE[left_pool], M21E_TYPES_COARSE[right_pool]
                m21_sigma, m21_eps = lookup(m21_pairs, t1m, t2m)
                m21_type_pair = f"{t1m}-{t2m}"
                m21_note = ""

            n = N_FINE[fine_group]
            rows.append({
                "active_group": active_group, "fine_group": fine_group,
                "words": FINE_GROUP_WORDS[fine_group], "status": status, "multiplier": multiplier,
                "m3_type_pair": f"{t1}-{t2}", "n": n,
                "stock_sigma": stock_sigma, "stock_eps": stock_eps,
                "opt_sigma": opt_sigma, "opt_eps": opt_eps,
                "m21_type_pair": m21_type_pair, "m21_sigma": m21_sigma, "m21_eps": m21_eps, "m21_note": m21_note,
                "eps_opt_over_stock": (opt_eps / stock_eps) if stock_eps else float("nan"),
                "eps_opt_over_m21": (opt_eps / m21_eps) if m21_eps else float("nan"),
                "sigma_opt_over_m21": (opt_sigma / m21_sigma) if m21_sigma else float("nan"),
            })

    stock_ww_sigma, stock_ww_eps = lookup(stock_pairs, "W", "W")
    m21_ww_sigma, m21_ww_eps = lookup(m21_pairs, "P4", "P4")
    water_row = {
        "active_group": "water_water", "fine_group": "water_water",
        "words": WATER_WATER_WORDS, "status": "reference only", "multiplier": 1.0,
        "m3_type_pair": "W-W", "n": N_WATER_WATER,
        "stock_sigma": stock_ww_sigma, "stock_eps": stock_ww_eps,
        "opt_sigma": stock_ww_sigma, "opt_eps": stock_ww_eps,
        "m21_type_pair": "P4-P4", "m21_sigma": m21_ww_sigma, "m21_eps": m21_ww_eps, "m21_note": "",
        "eps_opt_over_stock": 1.0,
        "eps_opt_over_m21": (stock_ww_eps / m21_ww_eps) if m21_ww_eps else float("nan"),
        "sigma_opt_over_m21": (stock_ww_sigma / m21_ww_sigma) if m21_ww_sigma else float("nan"),
    }

    fine_multiplier_map = {}
    for fg in FINE_GROUP_ORDER:
        _st, mult = fine_group_effective(fg, scheme, info["status"], info["multiplier"])
        fine_multiplier_map[fg] = mult

    m3_types_fine5 = m3_types_fine(m3_types)
    summary = {
        "stock": compute_cohesion(stock_pairs, m3_types_fine5, {}, rc_nm=rc_nm),
        "optimized": compute_cohesion(stock_pairs, m3_types_fine5, fine_multiplier_map, rc_nm=rc_nm),
        "m21e": compute_cohesion(m21_pairs, M21E_TYPES_FINE, {}, rc_nm=rc_nm),
    }

    return {
        "run_dir": run_dir, "run_name": run_dir.name, "scheme": scheme,
        "last_iteration": info["last_iteration"], "gen_temp": info["gen_temp"],
        "lj_cutoff_nm": rc_nm, "rows": rows, "water_row": water_row,
        "fine_multiplier_map": fine_multiplier_map, "summary": summary,
        "freeze_note": info["freeze_note"],
    }


# --------------------------------------------------------------------------
# Per-run outputs (section 5.1): nb_params_table_final.{csv,png}.
# --------------------------------------------------------------------------

CSV_COLUMNS = [
    "group", "covers", "status", "m3_bead_pair", "n",
    "stock_sigma_nm", "stock_eps_kjmol", "multiplier",
    "opt_sigma_nm", "opt_eps_kjmol",
    "m21e_bead_pair", "m21e_sigma_nm", "m21e_eps_kjmol",
    "eps_opt_over_stock", "eps_opt_over_m21e", "sigma_opt_over_m21e",
]


def _row_to_csv_values(r):
    return [
        r["active_group"], r["words"], r["status"], r["m3_type_pair"], r["n"],
        round(r["stock_sigma"], 6), round(r["stock_eps"], 6), round(r["multiplier"], 6),
        round(r["opt_sigma"], 6), round(r["opt_eps"], 6),
        r["m21_type_pair"] + r["m21_note"], round(r["m21_sigma"], 6), round(r["m21_eps"], 6),
        round(r["eps_opt_over_stock"], 6), round(r["eps_opt_over_m21"], 6), round(r["sigma_opt_over_m21"], 6),
    ]


def write_run_csv(data, csv_path):
    with open(csv_path, "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(CSV_COLUMNS)
        for r in data["rows"]:
            writer.writerow(_row_to_csv_values(r))
        writer.writerow(_row_to_csv_values(data["water_row"]))
        writer.writerow([])
        writer.writerow(["summary_row", "eps_pp_kjmol", "C_pp_nm3", "eps_pw_kjmol", "C_pw_nm3", "R"])
        for label in ("stock", "optimized", "m21e"):
            s = data["summary"][label]
            writer.writerow([
                label, round(s["eps_pp"], 6), round(s["C_pp"], 6),
                round(s["eps_pw"], 6), round(s["C_pw"], 6), round(s["R"], 6),
            ])
    return csv_path


def _fmt(x, dp=3):
    if isinstance(x, float) and x != x:  # NaN
        return "n/a"
    return f"{x:.{dp}f}"


def write_run_figure(data, png_path):
    if plt is None:
        return None
    headers = [
        "group\n(this run's scheme)", "covers", "status",
        "Martini 3\nbead pair (n)", "stock\nsigma (nm)", "stock\neps (kJ/mol)",
        "multiplier", "optimized\nsigma (nm)", "optimized\neps (kJ/mol)",
        "M2.1-E\nbead pair", "M2.1-E\nsigma (nm)", "M2.1-E\neps (kJ/mol)",
        "eps_opt /\neps_stock", "eps_opt /\neps_M2.1E", "sigma_opt /\nsigma_M2.1E",
    ]
    cell_rows = []
    for r in data["rows"] + [data["water_row"]]:
        cell_rows.append([
            r["active_group"], r["words"], r["status"],
            f"{r['m3_type_pair']} (n={r['n']})", _fmt(r["stock_sigma"]), _fmt(r["stock_eps"]),
            _fmt(r["multiplier"]), _fmt(r["opt_sigma"]), _fmt(r["opt_eps"]),
            r["m21_type_pair"] + r["m21_note"], _fmt(r["m21_sigma"]), _fmt(r["m21_eps"]),
            _fmt(r["eps_opt_over_stock"]), _fmt(r["eps_opt_over_m21"]), _fmt(r["sigma_opt_over_m21"]),
        ])

    trained_groups = sorted({r["active_group"] for r in data["rows"] if r["status"] == "trained"})
    frozen_groups = sorted({r["active_group"] for r in data["rows"] if r["status"] == "frozen at 1.000"})
    absent_groups = sorted({r["active_group"] for r in data["rows"] if r["status"] == "not in this scheme"})
    caption_lines = [
        f"{data['run_name']}  --  --group-scheme {data['scheme']}, last logged iteration {data['last_iteration']} "
        f"(log/group_scales.txt), gen_temp {data['gen_temp']:.0f} K, LJ cutoff {data['lj_cutoff_nm']:.2f} nm.",
        f"Trained: {', '.join(trained_groups) if trained_groups else '(none)'}.  "
        f"Frozen at 1.000: {', '.join(frozen_groups) if frozen_groups else '(none)'}.  "
        f"Not in this scheme (did not exist when this run launched, defaults to multiplier 1.0): "
        f"{', '.join(absent_groups) if absent_groups else '(none)'}.  "
        "water_water is 'reference only' -- it is in no mask under any scheme, so no run ever trains it; "
        "its row is the stock/Martini-2.1-E comparison point only.",
        "Sigma is never trained by this optimizer (rules.md R3.1): every 'optimized sigma' cell above equals "
        "its 'stock sigma' cell exactly, verified by diffing every shipped optimized itp against stock over "
        "the full 355,746-line nonbond_params section (0 of 355,746 sigma values ever differ).",
        "* M2.1-E's backbone<->backbone epsilon is not uniform (Qd-Qd 5.000, Qd-Qa 5.600, Qa-Qa 5.000 kJ/mol, "
        "all at sigma 0.470 nm); the value shown is the count-weighted mean, 5.300 kJ/mol.",
        "water_bead_types (params.txt) is W,SW,TW, so every *_water group's mask also scales SW and TW in the "
        "underlying parameter matrix -- neither appears in any topology this system instantiates; only the "
        "physical W bead is shown here.",
        f"Cohesion (peptide-peptide sum(n*|B2|) / peptide-water sum(n*|B2|), summed per bead pair, section 5.1): "
        f"stock M3 R={data['summary']['stock']['R']:.3f}, this run's optimized set R={data['summary']['optimized']['R']:.3f}, "
        f"Martini 2.1-E R={data['summary']['m21e']['R']:.3f}.",
    ]
    if data["freeze_note"]:
        caption_lines.append(f"NOTE: {data['freeze_note']}")

    # Reserve a FIXED absolute inch height per caption line (not a fraction
    # of total figure height, which barely grows with the table's own row
    # count) -- otherwise a long caption block overlaps the table's last
    # rows, as an earlier version of this figure did (2026-08-20).
    n_rows = len(cell_rows)
    table_height_in = 0.9 + 0.30 * n_rows
    caption_height_in = 0.30 * len(caption_lines) + 0.15
    title_height_in = 0.55
    fig_height = table_height_in + caption_height_in + title_height_in
    fig_width = 24

    title_frac = title_height_in / fig_height
    caption_frac = caption_height_in / fig_height
    table_frac = 1.0 - title_frac - caption_frac

    fig = plt.figure(figsize=(fig_width, fig_height))
    # The axes spans only the MIDDLE band -- title above it, caption text
    # below it -- rather than the full figure, so the table (anchored to
    # fill this axes exactly) never competes with either for space. An
    # explicit bbox here (not loc="upper center", which only guesses a
    # position within whatever box the axes happens to occupy) is what
    # fixed the earlier versions' overlap/blank-gap bugs (2026-08-20).
    ax = fig.add_axes([0.0, caption_frac, 1.0, table_frac])
    ax.axis("off")
    table = ax.table(cellText=cell_rows, colLabels=headers, cellLoc="center", bbox=[0.0, 0.0, 1.0, 1.0])
    table.auto_set_font_size(False)
    table.set_fontsize(8)
    for (row, _col), cell in table.get_celld().items():
        if row == 0:
            cell.set_text_props(weight="bold")
            cell.set_facecolor("#e2e8f0")

    fig.text(0.01, 0.01, "\n".join(caption_lines), ha="left", va="bottom", fontsize=8, wrap=True)
    fig.suptitle(f"{data['run_name']}: nonbonded parameters, stock Martini 3 vs optimized vs Martini 2.1-E",
                 fontsize=13, y=1.0 - 0.35 * title_frac)
    fig.savefig(png_path, dpi=150)
    plt.close(fig)
    return png_path


def generate_run_outputs(run_dir, overview_dir=None, force=False):
    run_dir = Path(run_dir)
    overview_dir = Path(overview_dir) if overview_dir else run_dir / "analysis" / "overview"
    overview_dir.mkdir(parents=True, exist_ok=True)
    csv_path = overview_dir / "nb_params_table_final.csv"
    png_path = overview_dir / "nb_params_table_final.png"
    if csv_path.exists() and png_path.exists() and not force:
        return csv_path, png_path, None
    data = build_run_table_data(run_dir)
    write_run_csv(data, csv_path)
    write_run_figure(data, png_path)
    return csv_path, png_path, data


# --------------------------------------------------------------------------
# Cross-run outputs (section 5.2): nb_params_table_all_runs.{csv,png}.
# --------------------------------------------------------------------------

def _fine_group_values(rows, key):
    return {r["fine_group"]: r[key] for r in rows}


def build_cross_run_table_data(run_dirs):
    """Rows = stock Martini 3, Martini 2.1-E, then every run in run_dirs
    (each run's own build_run_table_data already expands to the nine fine
    groups regardless of that run's own scheme -- see
    active_group_children -- so this needs no lumped/split branching)."""
    run_dirs = [Path(r) for r in run_dirs]
    per_run = [build_run_table_data(r) for r in run_dirs]
    if not per_run:
        raise ValueError("build_cross_run_table_data needs at least one run")

    sigma = _fine_group_values(per_run[0]["rows"], "stock_sigma")   # identical across every run
    stock_eps = _fine_group_values(per_run[0]["rows"], "stock_eps")
    m21_eps = _fine_group_values(per_run[0]["rows"], "m21_eps")

    table_rows = [
        {"label": "stock Martini 3", "run_name": None, "scheme": None,
         "eps": stock_eps, "R": per_run[0]["summary"]["stock"]["R"]},
        {"label": "Martini 2.1-E", "run_name": None, "scheme": None,
         "eps": m21_eps, "R": per_run[0]["summary"]["m21e"]["R"]},
    ]
    for d in per_run:
        table_rows.append({
            "label": d["run_name"], "run_name": d["run_name"], "scheme": d["scheme"],
            "eps": _fine_group_values(d["rows"], "opt_eps"), "R": d["summary"]["optimized"]["R"],
        })
    return {"sigma": sigma, "rows": table_rows}


def write_cross_run_csv(cross_data, csv_path):
    columns = ["run", "scheme"] + FINE_GROUP_ORDER + ["R"]
    with open(csv_path, "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(columns)
        writer.writerow(
            ["sigma_nm (shared, never trained)", ""]
            + [round(cross_data["sigma"][g], 6) for g in FINE_GROUP_ORDER] + [""]
        )
        for row in cross_data["rows"]:
            writer.writerow(
                [row["label"], row["scheme"] or ""]
                + [round(row["eps"][g], 6) for g in FINE_GROUP_ORDER]
                + [round(row["R"], 6)]
            )
    return csv_path


def write_cross_run_figure(cross_data, png_path):
    if plt is None:
        return None
    headers = ["run"] + [FINE_GROUP_SHORT_HEADER[g] for g in FINE_GROUP_ORDER] + ["R"]
    cell_rows = [
        ["sigma (nm)\n(shared, never trained)"] + [_fmt(cross_data["sigma"][g], 3) for g in FINE_GROUP_ORDER] + [""]
    ]
    for row in cross_data["rows"]:
        cell_rows.append(
            [row["label"]] + [_fmt(row["eps"][g], 3) for g in FINE_GROUP_ORDER] + [_fmt(row["R"], 3)]
        )

    n_rows = len(cell_rows)
    table_height_in = 0.9 + 0.34 * n_rows
    caption_lines = [
        "Rows: one shared sigma (nm) row (identical for every run -- sigma is never trained, rules.md R3.1), "
        "then stock Martini 3, Martini 2.1-E, then each run's final (last logged iteration) optimized epsilon "
        "(kJ/mol) on the nine-column finest common grid.",
        "A lumped run's own group multiplier applies to every fine column it covers (e.g. phase6's "
        "aromatic_aromatic = 1.426161 sets all three ring<->ring columns identically) -- every run is well "
        "defined on all nine columns regardless of its own --group-scheme.",
        "R = cohesion ratio C_pp/C_pw, summed per bead pair via |B2| (section 5.1's own summary rows).",
    ]
    caption_height_in = 0.30 * len(caption_lines) + 0.15
    title_height_in = 0.55
    fig_height = table_height_in + caption_height_in + title_height_in
    fig_width = 20

    title_frac = title_height_in / fig_height
    caption_frac = caption_height_in / fig_height
    table_frac = 1.0 - title_frac - caption_frac

    # The "run" column needs real width for the longest run names
    # (phaseNN-dimer_80mer-split_XtoYp-NNiter); the nine epsilon columns and
    # R only ever hold a 3-decimal number, so they can stay narrow.
    n_data_cols = len(FINE_GROUP_ORDER) + 1   # + R
    run_col_width = 0.22
    data_col_width = (1.0 - run_col_width) / n_data_cols
    col_widths = [run_col_width] + [data_col_width] * n_data_cols

    fig = plt.figure(figsize=(fig_width, fig_height))
    ax = fig.add_axes([0.0, caption_frac, 1.0, table_frac])
    ax.axis("off")
    table = ax.table(cellText=cell_rows, colLabels=headers, cellLoc="center", bbox=[0.0, 0.0, 1.0, 1.0],
                      colWidths=col_widths)
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    for (row, _col), cell in table.get_celld().items():
        if row == 0:
            cell.set_text_props(weight="bold")
            cell.set_facecolor("#e2e8f0")
        elif row == 1:
            cell.set_facecolor("#fef9c3")   # the shared sigma row, highlighted

    fig.text(0.01, 0.01, "\n".join(caption_lines), ha="left", va="bottom", fontsize=9, wrap=True)
    fig.suptitle("Nonbonded epsilon by run, nine-column finest grid (stock Martini 3 / Martini 2.1-E / every run)",
                 fontsize=13, y=1.0 - 0.35 * title_frac)
    fig.savefig(png_path, dpi=150)
    plt.close(fig)
    return png_path


def generate_cross_run_outputs(run_dirs, out_dir, force=False):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "nb_params_table_all_runs.csv"
    png_path = out_dir / "nb_params_table_all_runs.png"
    if csv_path.exists() and png_path.exists() and not force:
        return csv_path, png_path, None
    cross_data = build_cross_run_table_data(run_dirs)
    write_cross_run_csv(cross_data, csv_path)
    write_cross_run_figure(cross_data, png_path)
    return csv_path, png_path, cross_data
