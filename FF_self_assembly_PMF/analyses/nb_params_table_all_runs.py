#!/usr/bin/env python3
"""nb_params_table_all_runs.py -- driver for output/nb_params_table_all_runs.{csv,png}.

WHY A SEPARATE DRIVER. analyses/nb_params_table.py is a library imported by
plot_pmf_iteration.py on every run's own overview pass, including runs that are
live right now. It is not modified here. This driver only calls it.

WHAT THIS ADDS over nb_params_table.build_cross_run_table_data: reference rows for
bead sets that are NOT optimizer runs and therefore have no log/group_scales.txt --
the three tube-forming Martini 3 bead swaps and Martini 2.1-C, all from
output/sixff_panel_800mol. Their epsilons are read from the SAME shipped matrices
the simulations used, looked up with their own bead types.

SIGMA IS NO LONGER SHARED. Every optimizer run in this fork uses stock Martini 3
bead types, so one sigma row covered them all (sigma is never trained, rules.md
R3.1). A bead swap changes the bead TYPE and therefore changes sigma too, by up to
+20.6 % on the ring columns. The single shared sigma row is replaced by one sigma
row per distinct bead set, so the table can no longer be misread as "sigma is the
same everywhere".

WHICH RUNS. Every finished training under output/dimer_only/ and output/dimer_80mer/
(the 2026-08-26 rename+split -- see markdowns/PHASE_MAP.md). Since 2026-09-11 each of
those two folders holds one subfolder per 80-molecule target shape and the runs sit
inside those; training_dirs() below is the one place that knows it. Smoke tests and estimator
checks (formerly phase4*/phase5*, now output/prework_and_smoke_test/) and the
sixff_panel_800mol force-field panel were never optimizations and were never in either
of those two folders to begin with, so scanning only dimer_only/ and dimer_80mer/
excludes them automatically -- no name-prefix matching needed any more. On this
script's own reading, also minus every run whose loss.txt holds fewer than 10
iterations (none currently qualify, kept as a guard). That rule is applied from the
data, and every excluded directory is printed so the exclusion is auditable rather
than silent. As of 2026-09-07 that is 24 trainings: phase22 has been renamed and moved
into dimer_80mer/ (it is dimer_80mer-10p-50iter-adagrad), and the five
optimizer-comparison arms have finished.

ALSO DEFINED HERE, because every cross-run table imports this module as `drv` and
needs the same answer: SEED_TESTS, seed_test_dirs() and mean_sd() -- which held-out
tests a table may read, and how their replicates are combined. See the block above
RUN_ORDER.

RUN ORDER. Directory names no longer carry a phase number (2026-08-26 rename), so
alphabetical sort no longer approximates launch order -- RUN_ORDER below is the
explicit, hand-maintained chronological list this project already uses elsewhere for
exactly this problem (see PANEL_REFERENCE_RUNS). Add one line here when a new training
finishes.
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
FORK = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(FORK))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import nb_params_table as nbt
import contact_share_common as csc

OUT_DIR = FORK / "output"
PANEL = OUT_DIR / "sixff_panel_800mol"
# 2026-08-26: this and its four sibling generators all wrote here (their
# common OUT_DIR) instead of output/all_simulations_figures/, a pre-existing
# path inconsistency -- the real comparison tables had to be moved there by
# hand after each run. Fixed: figures go to FIGURES_DIR, run/panel discovery
# stays anchored at OUT_DIR.
FIGURES_DIR = OUT_DIR / "all_simulations_figures"
MIN_ITERS = 10

# ---------------------------------------------------------------------------------
#  WHERE A TRAINING LIVES -- changed 2026-09-11, and defined here because every
#  cross-run generator imports this module as `drv` and must get the same answer.
#
#  A training that carries an 80-molecule curve sits one level DEEPER, in a folder named
#  after the target shape it was fitted against. ⚑ dimer_only/ is FLAT (user, 2026-09-12):
#  "dimer_only" already means the loss carries no 80-molecule curve, so a shape level under
#  it said nothing. It had a no_80mer/ level for one day and the runs moved back up.
#
#      output/dimer_only/<run>                     the two-molecule curve alone
#      output/dimer_80mer/carved_droplet/<run>     the droplet carved from an
#                                                  assembled Martini 2.1-E tube
#      output/dimer_80mer/{sphere,vesicle,bidisc,torus}/<run>
#      output/dimer_80mer/combined/<run>           several shapes in one loss
#
#  ⚑ NO SHAPE NAME IS HARDCODED, on purpose. A run directory is any directory under a
#  training family that carries a log/ subdirectory, and a directory that does not is
#  treated as a shape folder and descended into. A shape folder added tomorrow
#  therefore needs no edit here, and a run left at the old flat depth is still found.
#  The failure this guards against is silent: an empty glob is not an error, so a
#  folder this function did not reach would drop every run inside it from every
#  cross-run table with no message at all.
TRAINING_FAMILIES = ("dimer_only", "dimer_80mer")


def training_dirs(families=TRAINING_FAMILIES, root=None):
    """Every training run directory under the named output families, name-sorted."""
    base_root = Path(root) if root is not None else OUT_DIR
    found = []
    for family in families:
        base = base_root / family
        if not base.is_dir():
            continue
        for entry in sorted(p for p in base.iterdir() if p.is_dir()):
            if (entry / "log").is_dir():          # a run still at the old flat depth
                found.append(entry)
                continue
            found.extend(sorted(p for p in entry.iterdir()
                                if p.is_dir() and (p / "log").is_dir()))
    return found

# Chronological (by original phase number, then by launch date), hand-maintained --
# see the docstring. The launch date is each run's own log/params.txt mtime.
RUN_ORDER = [
    "dimer-2p-200iter-adagrad",                # phase6
    "dimer-2p-200iter-2ndstart-adagrad",       # phase6b
    "dimer-3p-200iter-adagrad",                # phase6b
    "dimer-3p-200iter-2ndstart-adagrad",       # phase6b
    "dimer-4p-200iter-adagrad",                # phase6c
    "dimer-4p-200iter-2ndstart-adagrad",       # phase6c
    "dimer_80mer-4p-200iter-adagrad",          # phase8b
    "dimer-5p-50iter-adagrad",                 # phase9
    "dimer_80mer-5p-50iter-adagrad",           # phase9b
    "dimer-2to5p-50iter-adagrad",              # phase13a
    "dimer-6p-50iter-adagrad",                 # phase13b
    "dimer-8p-50iter-adagrad",                 # phase13c
    "dimer_80mer-8p-50iter-adagrad",           # phase13d
    "dimer-9p-50iter-adagrad",                 # phase13e
    "dimer_80mer-9p-50iter-adagrad",           # phase13f
    "dimer-10p-50iter-adagrad",                # phase21
    "dimer_80mer-10p-50iter-adagrad",          # phase22, launched 2026-08-22
    "dimer-9p-50iter-sgd",                     # phase23
    "dimer_80mer-9p-50iter-sgd",               # phase24
    # The optimizer-comparison campaign (campaigns/campaign_optimizer_comparison_2026_08_27.sh),
    # in launch order. These complete the 4 update rules x {8, 9} parameters grid whose
    # adagrad and sgd corners already appear above.
    "dimer_80mer-9p-50iter-lm",                # launched 2026-08-28
    "dimer_80mer-8p-50iter-lm",                # launched 2026-08-29
    "dimer_80mer-9p-50iter-adam",              # launched 2026-08-29
    "dimer_80mer-8p-50iter-adam",              # launched 2026-08-31
    "dimer_80mer-8p-50iter-sgd",               # launched 2026-08-31
    # The four-shape campaign (campaigns/campaign_four_shapes.sh), in launch order.
    # ⚑ Their log/params.txt mtimes are NOT their launch dates: sphere and bidisc were
    # resumed after out-of-memory crashes and the file was rewritten then (sphere reads
    # 2026-09-14 21:49, bidisc 2026-09-14 07:48). The launches are below, and the two
    # *.FAILED_ompthreads_* stubs beside them are the first, crashed attempts.
    "dimer_sphere-8p-50iter-lm",               # launched 2026-09-12 14:27, relaunched 18:56
    "dimer_bidisc-8p-50iter-lm",               # launched 2026-09-12 17:40
    "dimer_vesicle-8p-50iter-lm",              # launched 2026-09-15 08:22
    "dimer_torus-8p-50iter-lm",                # launched 2026-09-15 09:01
    # ⚑ Unit 5 is listed before it exists on purpose: a name that is not on disk is only
    # reported in discover_runs()'s `dropped`, while a run that appears on disk without a
    # name here stops every cross-run generator at the assertion below.
    "dimer_4shapes-8p-50iter-lm",              # unit 5, waits for all four of Stage A
]

# ---------------------------------------------------------------- held-out tests
# WHICH HELD-OUT TESTS A CROSS-RUN TABLE MAY USE (user's decision, 2026-09-07).
# Only the three SEEDED replicates, and every table averages over them.
#
# `test/` is deliberately excluded, from the rows and from the averages alike. Its
# own inputs/eq.mdp carries `gen_seed = -1`: GROMACS draws the velocity seed from
# the clock and records it nowhere, so that trajectory can never be reproduced.
# Averaging it in would make the mean irreproducible too. test_seed1/2/3 fix
# gen_seed to 1, 2 and 3 and write it to SEED_PROVENANCE.txt, so a table built from
# them can be regenerated exactly.
#
# Every one of the 21 trainings that has held-out tests has all three, and all 63
# carry the full analysis chain, so no table needs a fallback (verified 2026-09-07).
SEED_TESTS = ["test_seed1", "test_seed2", "test_seed3"]


def seed_test_dirs(run):
    """The finished seeded held-out tests of one training, in seed order."""
    return [run / s for s in SEED_TESTS if (run / s / "md.gro").exists()]


def mean_sd(values):
    """(mean, sample standard deviation, n) over the replicates of one quantity.

    sd is 0.0 for a single value rather than undefined, so a caller can always
    print it; n travels with it so a reader can tell the two cases apart.
    """
    vals = list(values)
    n = len(vals)
    if n == 0:
        raise ValueError("mean_sd() called with no values")
    m = sum(vals) / n
    if n == 1:
        return m, 0.0, 1
    var = sum((v - m) ** 2 for v in vals) / (n - 1)
    return m, var ** 0.5, n

# The panel members added as reference rows: everything in sixff_panel_800mol
# except Martini 2.1-E and stock Martini 3, which build_cross_run_table_data
# already emits from the shipped matrices.
PANEL_REFERENCE_RUNS = [
    ("run2_SC4SC4-Q4", "bead swap SC4/SC4-Q4", "m3"),
    ("run3_SC3SC3-Q3", "bead swap SC3/SC3-Q3", "m3"),
    ("run4_SC4SC5-Q4", "bead swap SC4/SC5-Q4", "m3"),
    ("run6_martini21C", "Martini 2.1-C", "m21"),
]


def discover_runs():
    candidates = training_dirs()
    by_name = {}
    dropped = []
    for d in candidates:
        if not d.is_dir():
            continue
        loss = d / "log" / "loss.txt"
        if not loss.exists():
            dropped.append((d.name, "no log/loss.txt"))
            continue
        n = sum(1 for line in loss.read_text().splitlines() if line.strip())
        if n < MIN_ITERS:
            dropped.append((d.name, f"only {n} iteration(s)"))
            continue
        by_name[d.name] = d
    missing_from_order = sorted(set(by_name) - set(RUN_ORDER))
    if missing_from_order:
        raise AssertionError(
            f"found on disk but not in RUN_ORDER (add it there): {missing_from_order}")
    kept = [by_name[name] for name in RUN_ORDER if name in by_name]
    for name in RUN_ORDER:
        if name not in by_name:
            dropped.append((name, "in RUN_ORDER but not found on disk (not yet run/renamed?)"))
    return kept, dropped


def panel_bead_types(run_name):
    """Read the panel member's OWN topology, the one grompp used."""
    itp = PANEL / run_name / "inputs" / "FF_cg.itp"
    bt = csc.read_bead_types_from_itp(itp)
    for key in ("BB", "SC1", "SC2_SC3"):
        if len(bt.get(key, [])) not in (1, 2):
            raise ValueError(f"{itp}: unexpected bead types for {key}: {bt.get(key)}")
    bb = bt["BB"]
    if len(set(bb)) == 1:
        fine = {"BBp": bb[0], "BBn": bb[0]}
    else:
        # Martini 2.1 splits the termini by type: Qd is the +1 N terminus
        # (residue 1), Qa the -1 C terminus. Order follows the [ atoms ] block.
        fine = {"BBp": bb[0], "BBn": bb[1]}
    return fine, sorted(set(bb))


def panel_reference_row(run_name, label, matrix):
    """Epsilon and sigma per fine group for a non-optimizer bead set, from the
    same shipped matrix its own simulation used."""
    pairs = nbt.stock_m3_pairs() if matrix == "m3" else nbt.m21e_pairs()
    bt = csc.read_bead_types_from_itp(PANEL / run_name / "inputs" / "FF_cg.itp")
    fine, bb_types = panel_bead_types(run_name)
    types = {"BBp": fine["BBp"], "BBn": fine["BBn"],
             "S_ring": bt["SC1"][0], "T_ring": bt["SC2_SC3"][0],
             "water": "W" if matrix == "m3" else "P4"}
    eps, sigma, notes = {}, {}, {}
    for group in nbt.FINE_GROUP_ORDER:
        left, right, _is_pp = nbt.FINE_GROUP_PAIR_SPECS[group]
        if group == "backbone_backbone" and fine["BBp"] != fine["BBn"]:
            # Non-uniform: count-weight Qd-Qd / Qd-Qa / Qa-Qa exactly as
            # nb_params_table.build_run_table_data does for Martini 2.1.
            subs = []
            for a, b in (("BBp", "BBp"), ("BBp", "BBn"), ("BBn", "BBn")):
                n = nbt._fine5_site_pair_count(a, b) if a != b else nbt._FINE5_SITE_COUNT[a] * nbt._FINE5_SITE_COUNT[b]
                s, e = nbt.lookup(pairs, types[a], types[b])
                subs.append((n, s, e))
            total = sum(v[0] for v in subs)
            sigma[group] = subs[0][1]
            eps[group] = sum(v[0] * v[2] for v in subs) / total
            notes[group] = "*"
        else:
            t1 = types[_pool_site(left)]
            t2 = types[_pool_site(right)]
            s, e = nbt.lookup(pairs, t1, t2)
            sigma[group], eps[group], notes[group] = s, e, ""
    R = nbt.compute_cohesion(pairs, types, {}, rc_nm=nbt.RC_NM_DEFAULT)["R"]
    beads = f"{bt['SC1'][0]}/{bt['SC2_SC3'][0]}-{'/'.join(bb_types)}"
    return {"label": label, "beads": beads, "eps": eps, "sigma": sigma,
            "R": R, "notes": notes}


def _pool_site(pool):
    """FINE_GROUP_PAIR_SPECS uses coarse pool names; map to a five-site key."""
    return {"backbone": "BBp", "S_ring": "S_ring", "T_ring": "T_ring",
            "water": "water"}[pool]


def stock_types():
    coarse = nbt.resolve_m3_types()
    return {"BBp": coarse["backbone"], "BBn": coarse["backbone"],
            "S_ring": coarse["S_ring"], "T_ring": coarse["T_ring"], "water": "W"}


def sigma_for(types, pairs):
    out = {}
    for group in nbt.FINE_GROUP_ORDER:
        left, right, _ = nbt.FINE_GROUP_PAIR_SPECS[group]
        s, _e = nbt.lookup(pairs, types[_pool_site(left)], types[_pool_site(right)])
        out[group] = s
    return out


def build():
    runs, dropped = discover_runs()
    print(f"included {len(runs)} optimizer run(s); dropped {len(dropped)}:")
    for name, why in dropped:
        print(f"  -  {name:<52} {why}")

    cross = nbt.build_cross_run_table_data(runs)          # stock M3, M2.1-E, 17 runs
    stock_t, m3_pairs = stock_types(), nbt.stock_m3_pairs()
    m21_pairs = nbt.m21e_pairs()

    panel_rows = [panel_reference_row(rn, lab, mx) for rn, lab, mx in PANEL_REFERENCE_RUNS]
    swap_sigmas = {tuple(round(r["sigma"][g], 4) for g in nbt.FINE_GROUP_ORDER): r
                   for r in panel_rows if r["label"].startswith("bead swap")}
    if len(swap_sigmas) != 1:
        raise AssertionError("the three Martini 3 bead swaps were expected to share one sigma set")

    sigma_rows = [
        ("sigma (nm) -- stock Martini 3 bead set\n(SC4/TC5-Q5; every optimizer run, never trained)",
         sigma_for(stock_t, m3_pairs)),
        ("sigma (nm) -- all three Martini 3 bead swaps\n(SC4/SC4-Q4, SC3/SC3-Q3, SC4/SC5-Q4)",
         next(iter(swap_sigmas.values()))["sigma"]),
        ("sigma (nm) -- Martini 2.1 (both E and C)\n(SC4/SC4-Qd/Qa)",
         sigma_for(nbt.M21E_TYPES_FINE, m21_pairs)),
    ]

    # Row order (2026-08-26, user's explicit spec): stock Martini 3 -> Martini 2.1-E ->
    # the three published bead swaps (ranked by tube fraction: SC4/SC4-Q4 0.58,
    # SC3/SC3-Q3 0.54, SC4/SC5-Q4 0.42 -- already PANEL_REFERENCE_RUNS's own order) ->
    # Martini 2.1-C -> every optimizer run, chronologically (RUN_ORDER).
    stock_row = cross["rows"][0]
    m21e_row = cross["rows"][1]
    opt_rows = cross["rows"][2:]

    def ref(label, beads, eps, R, notes=None):
        return {"label": label, "beads": beads, "eps": eps, "R": R,
                "notes": notes or {}, "kind": "reference", "scheme": ""}

    rows = [ref("stock Martini 3", "SC4/TC5-Q5", stock_row["eps"], stock_row["R"])]
    rows.append(ref("Martini 2.1-E", "SC4/SC4-Qd/Qa", m21e_row["eps"], m21e_row["R"],
                    {"backbone_backbone": "*"}))
    for r in panel_rows:
        if r["label"].startswith("bead swap"):
            rows.append(ref(r["label"], r["beads"], r["eps"], r["R"], r["notes"]))
    c21 = next(r for r in panel_rows if r["label"] == "Martini 2.1-C")
    rows.append(ref("Martini 2.1-C", "SC4/SC4-Qd/Qa", c21["eps"], c21["R"], c21["notes"]))
    for r in opt_rows:
        rows.append({"label": r["label"], "beads": "SC4/TC5-Q5", "eps": r["eps"],
                     "R": r["R"], "notes": {}, "kind": "run", "scheme": r["scheme"]})
    return {"sigma_rows": sigma_rows, "rows": rows, "dropped": dropped, "n_runs": len(runs)}


def write_csv(data, path):
    cols = ["row", "bead_set", "scheme"] + nbt.FINE_GROUP_ORDER + ["R"]
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(cols)
        for label, sig in data["sigma_rows"]:
            w.writerow([label.replace("\n", " "), "", ""]
                       + [round(sig[g], 4) for g in nbt.FINE_GROUP_ORDER] + [""])
        for r in data["rows"]:
            w.writerow([r["label"], r["beads"], r["scheme"]]
                       + [round(r["eps"][g], 6) for g in nbt.FINE_GROUP_ORDER]
                       + [round(r["R"], 6)])
    return path


SIGMA_BG = "#fef9c3"      # the sigma block
REF_BG = "#e0f2fe"        # reference force fields
SWAP_BG = "#ede9fe"       # the three published bead swaps
GREEN, RED, ORANGE, WHITE = "#bbf7d0", "#fecaca", "#fed7aa", "#ffffff"

# (5) Optimizer rows are scored against Martini 2.1-E on the same rule the
# contact-share tables use, at +-10 % (user, 2026-08-23). Reference rows keep
# their own tint and are not scored: the three bead swaps carry a DIFFERENT
# sigma (+20.6 % on the ring columns), so comparing their epsilon alone against
# the reference would be comparing half a parameter set.
BAND = 0.10


def score(value, ref):
    if not ref:
        return WHITE
    r = value / ref
    if r < 1.0 - BAND:
        return RED
    if r > 1.0 + BAND:
        return ORANGE
    return GREEN


LEGEND_ENTRIES = [
    (GREEN,  "optimizer run within $\\pm$10 % of Martini 2.1-E"),
    (RED,    "more than 10 % below Martini 2.1-E"),
    (ORANGE, "more than 10 % above Martini 2.1-E"),
    (REF_BG, "not scored (sigma rows and the six reference force fields)"),
]

# (3) What the last column means, spelled out under the key rather than left to the
# reader. R is the cohesion ratio: how much a peptide prefers another peptide over
# water, in this force field's own parameters.
R_NOTE = ("R = cohesion ratio $C_{pp}/C_{pw}$: peptide-peptide cohesion divided by peptide-water "
          "cohesion, each the sum over bead pairs of $n\\,|B_2(\\sigma,\\varepsilon)|$ at 303 K with a "
          "1.1 nm cut-off. Higher R means the peptide prefers itself to water. Stock Martini 3 sits at "
          "3.057 and Martini 2.1-E at 4.697.")


def draw_legend(fig, legend_f):
    """The colour key: a small filled rectangle plus its meaning. The caption was
    removed on the user's instruction (2026-08-23); this is all that sits under
    the table."""
    ax = fig.add_axes([0.0, 0.0, 1.0, legend_f])
    ax.axis("off")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    x, y, sw, sh = 0.010, 0.62, 0.013, 0.20
    for i, (colour_hex, text) in enumerate(LEGEND_ENTRIES):
        row, col = divmod(i, 2)
        cx, cy = x + col * 0.42, y - row * 0.42
        ax.add_patch(plt.Rectangle((cx, cy), sw, sh, facecolor=colour_hex,
                                   edgecolor="#334155", linewidth=0.9,
                                   transform=ax.transAxes, clip_on=False))
        ax.text(cx + sw + 0.007, cy + sh / 2, text, fontsize=9.5,
                va="center", ha="left", transform=ax.transAxes)
    ax.text(x, y - 2 * 0.42 + 0.06, R_NOTE, fontsize=9.0, va="top", ha="left",
            transform=ax.transAxes, wrap=True)


def write_figure(data, path):
    headers = ["row", "bead set"] + [nbt.FINE_GROUP_SHORT_HEADER[g] for g in nbt.FINE_GROUP_ORDER] + ["R"]
    ref = next(r for r in data["rows"] if r["label"] == "Martini 2.1-E")

    cells, cellbg, labelbg = [], [], []
    for label, sig in data["sigma_rows"]:
        cells.append([label, ""] + [nbt._fmt(sig[g], 3) for g in nbt.FINE_GROUP_ORDER] + [""])
        cellbg.append([SIGMA_BG] * (len(nbt.FINE_GROUP_ORDER) + 1))
        labelbg.append(SIGMA_BG)
    for r in data["rows"]:
        txt = [nbt._fmt(r["eps"][g], 3) + (r["notes"].get(g, "") or "") for g in nbt.FINE_GROUP_ORDER]
        cells.append([r["label"], r["beads"]] + txt + [nbt._fmt(r["R"], 3)])
        if r["kind"] == "run":
            cellbg.append([score(r["eps"][g], ref["eps"][g]) for g in nbt.FINE_GROUP_ORDER]
                          + [score(r["R"], ref["R"])])
            labelbg.append(WHITE)
        else:
            bg = SWAP_BG if r["label"].startswith("bead swap") else REF_BG
            cellbg.append([bg] * (len(nbt.FINE_GROUP_ORDER) + 1))
            labelbg.append(bg)

    n_rows = len(cells)
    table_h = 1.0 + 0.36 * n_rows
    legend_h = 1.20                      # the colour key plus the R definition
    fig_h = table_h + legend_h           # (2) no title, on the user's instruction
    legend_f = legend_h / fig_h

    label_w, bead_w = 0.235, 0.075
    n_data = len(nbt.FINE_GROUP_ORDER) + 1
    data_w = (1.0 - label_w - bead_w) / n_data
    widths = [label_w, bead_w] + [data_w] * n_data

    fig = plt.figure(figsize=(22, fig_h))
    ax = fig.add_axes([0.0, legend_f, 1.0, 1.0 - legend_f])
    ax.axis("off")
    t = ax.table(cellText=cells, colLabels=headers, cellLoc="center",
                 bbox=[0.0, 0.0, 1.0, 1.0], colWidths=widths)
    t.auto_set_font_size(False)
    t.set_fontsize(8.5)
    for (row, col), cell in t.get_celld().items():
        if row == 0:
            cell.set_text_props(weight="bold")
            cell.set_facecolor("#e2e8f0")
            continue
        if col <= 1:
            cell.set_facecolor(labelbg[row - 1])
            if col == 0:
                cell.set_text_props(ha="left",
                                    weight="bold" if labelbg[row - 1] == REF_BG else "normal")
                cell.PAD = 0.02
        else:
            cell.set_facecolor(cellbg[row - 1][col - 2])
    draw_legend(fig, legend_f)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


def main():
    data = build()
    csv_path = FIGURES_DIR / "nb_params_table_all_runs.csv"
    png_path = FIGURES_DIR / "nb_params_table_all_runs.png"
    write_csv(data, csv_path)
    write_figure(data, png_path)
    print(f"wrote {csv_path}")
    print(f"wrote {png_path}   ({len(data['rows'])} data rows + 3 sigma rows)")


if __name__ == "__main__":
    main()
