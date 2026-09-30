#!/usr/bin/env python3
"""validation_observables_table.py -- the four coarse-grained validation
observables, one row per system: output/validation_observables_table.{csv,png}.

⚑ THESE ARE THE SIMULATION-SIDE COUNTERPARTS, NOT EXPERIMENTAL DATA. FRET and NMR
are experimental techniques and this project holds no FRET or NMR measurement. What
each column holds is the quantity that technique measures, computed here:

  FRET measures a DIMERIZATION FREE ENERGY      -> the dimer PMF well depth, kJ/mol
  NMR measures WHICH FACES TOUCH                -> the salt-bridge share of the
                                                   backbone-backbone contacts, %
  FCS / NMR measure a DIFFUSION COEFFICIENT     -> apparent D from the MSD, nm^2/ns

ONE COLUMN IS EMPTY FOR MOST REFERENCE ROWS, ON PURPOSE. The dimer PMF depth comes
from a dimer potential of mean force. Only the optimizer runs ran one,
and only Martini 2.1-E has one besides -- it is the TARGET the runs were trained
against, read from targets/ff_dimer_303K/reference/pmf_m21E_Pstar.npz. The bead
swaps, Martini 2.1-C and stock Martini 3 have no dimer PMF in this project, so those
cells are blank rather than filled with a substitute.

⚑ A second virial coefficient column stood beside the depth until 2026-09-13. It was
removed at the user's instruction: no decision in this project was ever taken on it.

THE NMR COUNTERPART, stated precisely. FF is a zwitterion: residue 1's backbone bead
carries +1, residue 2's -1. In the real crystal the backbone-backbone contact is
specifically the NH3+...-OOC salt bridge. This column is the percentage of all
intermolecular backbone-backbone contacts that join OPPOSITE charges. A
charge-indifferent model sits at 50 %. It is a contact-map number, which is what an
NMR structure tests and a binding free energy does not.

D IS APPARENT, NOT A TRUE DIFFUSION COEFFICIENT. These systems aggregate, so the
motion is sub-diffusive and no single D describes it. What is reported is the
Einstein slope over the second half of the production run, which is a fair
comparison BETWEEN these systems -- all 800 molecules, all 1.25 us, all ~16.5 nm --
and is not a transferable material constant.

ROWS, AND WHICH SIMULATIONS THEY AVERAGE (2026-09-07). One row per finished
training plus the six reference force fields. The salt-bridge share and the
apparent diffusion coefficient are measured ON the held-out 800-molecule
trajectory, so an optimizer row is the mean over that run's three SEEDED tests
(test_seed1/2/3); `test/` is excluded because its gen_seed is -1 and cannot be
reproduced. The dimer well depth comes from the training's own logs and is one
number per run either way. See nb_params_table_all_runs.SEED_TESTS.

COLOUR: green within +-10 % of the Martini 2.1-E row, red more than 10 % below,
orange more than 10 % above. No title, no caption; a colour key and a definition of
each column sit under the table.
"""
from __future__ import annotations

import csv
import json
import re
import sys
from pathlib import Path

import numpy as onp

HERE = Path(__file__).resolve().parent
FORK = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(FORK))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import nb_params_table_all_runs as drv

OUT_DIR = FORK / "output"
PANEL = OUT_DIR / "sixff_panel_800mol"
TARGET_NPZ = FORK / "targets" / "ff_dimer_303K" / "reference" / "pmf_m21E_Pstar.npz"
CONTACT_CUT = 6.0     # Angstrom, the contact-share cutoff this project uses

GREEN, RED, ORANGE, WHITE = "#bbf7d0", "#fecaca", "#fed7aa", "#ffffff"
REF_BG, SWAP_BG, HDR_BG = "#e0f2fe", "#ede9fe", "#e2e8f0"

COLUMNS = [
    ("depth", "dimerization\nfree energy\n(kJ/mol)"),
    ("saltbridge", "salt-bridge share of\nbackbone contacts\n(%)"),
    ("diffusion", "apparent diffusion\ncoefficient\n(nm$^2$/ns)"),
]

REFERENCE_ROWS = [
    (PANEL / "run1_stock_SC4TC5-Q5", "stock Martini 3 (SC4/TC5-Q5)", "reference"),
    (PANEL / "run5_martini21E", "Martini 2.1-E  (REFERENCE)", "reference"),
    (PANEL / "run2_SC4SC4-Q4", "bead swap SC4/SC4-Q4", "swap"),
    (PANEL / "run3_SC3SC3-Q3", "bead swap SC3/SC3-Q3", "swap"),
    (PANEL / "run4_SC4SC5-Q4", "bead swap SC4/SC5-Q4", "swap"),
    (PANEL / "run6_martini21C", "Martini 2.1-C", "reference"),
]

# ---------------------------------------------------------------------------
# Dimer potentials of mean force for the panel rows, measured under protocol P*
# and CORRECTED on 2026-08-24. Until 2026-08-23 these four cells were blank
# because no run had ever built a dimer potential of mean force for a
# bead-swapped force field. Three replicas of each swap were then run as
# `pstar-<set>-rep{1,2,3}`, every group frozen and the learning rate zero, so
# only iteration 0 is read -- the run is a measurement, not a training.
#
# ⚑ THOSE RUNS' OWN LOGGED DEPTHS ARE NOT USED HERE, AND MUST NOT BE.
# opt_wet_m3.py carried the geometric-centre pull weights as a constant written
# for the stock Martini 3 bead masses 72/54/36/36 g/mol. A bead swap makes the
# two outer ring beads 54, so the weights stop being 1/m, GROMACS restrains a
# coordinate that is not the geometric centre, and umbrella integration then
# subtracts a bias force that was never applied. Nothing raises. The logged
# depths came out at 0.06-0.51 kJ/mol against true values of 4.5-7.0
# (important.md Q99). The numbers below are recovered from the same
# trajectories by MBAR on the geometric centre:
#
#     python checks/check_pstar_pull_weights.py --audit --reanalyse
#
# which writes checks/pstar_corrected_pmf.json and also proves the fault is
# confined to those nine runs. Stock Martini 3 is re-derived the same way, from
# every training run's own iteration 0, so both rows come from one estimator.
#
# MARTINI 2.1-C STAYS BLANK ON PURPOSE, and this is not an oversight. Its
# `[nonbond_params]` block holds C6/C12, not sigma/epsilon, under the SAME header
# and the SAME function type 1 that Martini 3 uses. `utils.read_lj_params` reads
# columns 4 and 5 as sigma and epsilon and would take C6 = 0.24145 as a bead
# radius of 0.241 nm WITHOUT RAISING ANYTHING. The run would finish and the
# number would be meaningless, so it is not run.
CORRECTED_PMF = FORK / "checks" / "pstar_corrected_pmf.json"
PSTAR_ROW_LABEL = {
    "stock Martini 3": "stock Martini 3 (SC4/TC5-Q5)",
    "SC4/SC4-Q4": "bead swap SC4/SC4-Q4",
    "SC3/SC3-Q3": "bead swap SC3/SC3-Q3",
    "SC4/SC5-Q4": "bead swap SC4/SC5-Q4",
}


def last_logged(path, system="FFdimer"):
    if not path.exists():
        return None
    lines = [l for l in path.read_text().splitlines() if system in l]
    if not lines:
        return None
    return float(lines[-1].split()[-1])


def pstar_dimer_rows():
    """{row label: {"depth": (mean, sd, n)}} from
    checks/pstar_corrected_pmf.json. Returns {} with a printed warning if that
    file is missing, so the table still builds -- with the four dimer cells
    blank, which is the honest state when the correction has not been run."""
    if not CORRECTED_PMF.exists():
        print(f"  !! {CORRECTED_PMF} is missing. The four dimer cells stay blank.\n"
              f"     Produce it with: python checks/check_pstar_pull_weights.py --reanalyse",
              flush=True)
        return {}
    raw = json.loads(CORRECTED_PMF.read_text())
    out = {}
    for key, got in raw.items():
        label = PSTAR_ROW_LABEL.get(key)
        if label is None:
            continue
        out[label] = {
            "depth": (got["depth_mean"], got["depth_sd"], got["n"]),
            "_runs": [r["run"] for r in got.get("runs", [])],
        }
    return out


def target_depth():
    import jax.numpy as jnp
    from observables import pmf as pmf_obs
    d = onp.load(TARGET_NPZ)
    depth, _pos = pmf_obs.depth_and_position(jnp.asarray(d["w_target"]), jnp.asarray(d["r_fit"]), 0.30, 1.80)
    return float(depth)


def salt_bridge_share(gro):
    """Percentage of intermolecular backbone-backbone contacts joining OPPOSITE
    charges. Bead order per molecule is BB SC1 SC2 SC3 BB SC1 SC2 SC3, so index%8
    identifies the +1 N terminus (0) and the -1 C terminus (4); a .gro carries no
    charges, so the index is the only honest source."""
    import MDAnalysis as mda
    from MDAnalysis.lib.distances import capped_distance
    u = mda.Universe(str(gro))
    bb = u.select_atoms("name BB")
    idx = bb.indices
    is_N = (idx % 8) == 0
    molid = idx // 8
    pairs = capped_distance(bb.positions, bb.positions, max_cutoff=CONTACT_CUT,
                            box=u.dimensions, return_distances=False)
    i, j = pairs[:, 0], pairs[:, 1]
    keep = (i < j) & (molid[i] != molid[j])
    i, j = i[keep], j[keep]
    if len(i) == 0:
        return None
    opposite = int(onp.sum(is_N[i] ^ is_N[j]))
    return 100.0 * opposite / len(i)


def apparent_diffusion(gro, xtc):
    """Einstein slope over the SECOND HALF of the run, per molecule centre of
    geometry, unwrapped by minimum image. MSD averaged over time origins; the fit
    covers lag times from 5 % to 25 % of the analysed window, the standard choice
    that avoids the ballistic start and the noisy long-lag tail."""
    import MDAnalysis as mda
    u = mda.Universe(str(gro), str(xtc))
    pep = u.select_atoms("name BB or name SC1 or name SC2 or name SC3")
    n = pep.n_atoms // 8
    nf = len(u.trajectory)
    pos = onp.empty((nf, n, 3), dtype=onp.float64)
    box = onp.empty((nf, 3), dtype=onp.float64)
    times = onp.empty(nf, dtype=onp.float64)
    for k, ts in enumerate(u.trajectory):
        pos[k] = pep.positions.reshape(n, 8, 3).mean(axis=1)
        box[k] = ts.dimensions[:3]
        times[k] = ts.time
    d = onp.diff(pos, axis=0)
    d -= onp.round(d / box[1:, None, :]) * box[1:, None, :]
    unw = onp.concatenate([pos[:1], pos[:1] + onp.cumsum(d, axis=0)], axis=0)

    half = nf // 2
    seg, tseg = unw[half:], times[half:]
    m = len(seg)
    lags = onp.unique(onp.linspace(max(1, int(0.05 * m)), int(0.25 * m), 20).astype(int))
    msd, dt = [], []
    for L in lags:
        disp = seg[L:] - seg[:-L]
        msd.append(float(onp.mean(onp.sum(disp ** 2, axis=2))))
        dt.append(float(tseg[L] - tseg[0]))
    msd = onp.asarray(msd) / 100.0            # A^2 -> nm^2
    dt = onp.asarray(dt) / 1000.0             # ps  -> ns
    slope = onp.polyfit(dt, msd, 1)[0]
    return slope / 6.0                        # MSD = 6 D t in three dimensions


def collect():
    tgt_depth = target_depth()
    pstar = pstar_dimer_rows()
    rows, dropped = [], []

    def measure(base, label, kind, depth, depth_sd=None, n_rep=None):
        gro, xtc = base / "md.gro", base / "md.xtc"
        if not gro.exists() or not xtc.exists():
            return None
        print(f"  measuring {label} ...", flush=True)
        return {"label": label, "kind": kind, "depth": depth,
                "depth_sd": depth_sd, "n_rep": n_rep,
                "saltbridge": salt_bridge_share(gro),
                "diffusion": apparent_diffusion(gro, xtc)}

    for d, label, kind in REFERENCE_ROWS:
        is_ref = label.startswith("Martini 2.1-E")
        depth = tgt_depth if is_ref else None
        depth_sd = n_rep = None
        if label in pstar:
            got = pstar[label]
            if "depth" in got:
                depth, depth_sd, n_rep = got["depth"]
        r = measure(d, label, kind, depth, depth_sd, n_rep)
        if r is None:
            raise FileNotFoundError(f"{label}: no md.gro/md.xtc under {d}")
        rows.append(r)

    for run in drv.discover_runs()[0]:
        # The two dimer columns come from the TRAINING's own logs, so they are one
        # number per run however many held-out tests it has. The salt-bridge share
        # and the apparent diffusion are measured ON the held-out trajectory, so
        # they are averaged over that run's three seeded tests -- see
        # nb_params_table_all_runs.SEED_TESTS for why `test/` is not among them.
        depth = last_logged(run / "log" / "pmf_depth.txt")
        per_seed = [m for m in (measure(t, f"{run.name} [{t.name}]", "run", depth)
                                for t in drv.seed_test_dirs(run)) if m is not None]
        if not per_seed:
            dropped.append(run.name)
            continue
        sb, sb_sd, n_test = drv.mean_sd([m["saltbridge"] for m in per_seed])
        df, df_sd, _ = drv.mean_sd([m["diffusion"] for m in per_seed])
        rows.append({"label": run.name, "kind": "run", "depth": depth,
                     "depth_sd": None, "n_rep": None,
                     "saltbridge": sb, "saltbridge_sd": sb_sd,
                     "diffusion": df, "diffusion_sd": df_sd,
                     "n_test": n_test})
    return rows, dropped, tgt_depth, pstar


def score(value, ref):
    if value is None or ref in (None, 0):
        return WHITE
    r = value / ref
    if r < 0.90:
        return RED
    if r > 1.10:
        return ORANGE
    return GREEN


FMT = {"depth": "{:.3f}", "saltbridge": "{:.1f}", "diffusion": "{:.4f}"}
SD_KEY = {"depth": "depth_sd",
          "saltbridge": "saltbridge_sd", "diffusion": "diffusion_sd"}


def cell_text(row, key):
    """The number as it appears in the table. Where a spread over replicas was
    measured it is printed with the mean, because a single number would hide that
    two of the three bead swaps have a spread as large as their own mean.

    Two different replicate sets meet in this table, and they are not the same
    thing. `depth` carries the spread over the P* dimer replicas of a
    reference force field. `saltbridge` and `diffusion` carry the spread over an
    optimizer run's three seeded 800-molecule held-out tests (2026-09-07)."""
    value = row[key]
    if value is None:
        return "\u2014"
    text = FMT[key].format(value)
    sd = row.get(SD_KEY.get(key, ""), None)
    if sd is not None:
        text += " $\\pm$ " + FMT[key].format(sd)
    return text

LEGEND_ENTRIES = [
    (GREEN,  "within $\\pm$10 % of Martini 2.1-E"),
    (RED,    "more than 10 % below Martini 2.1-E"),
    (ORANGE, "more than 10 % above Martini 2.1-E"),
    (REF_BG, "not scored, or no dimer potential of mean force exists for that force field"),
]

COLUMN_NOTES = [
    "WHAT THE $\\pm$ MEANS, and it is not the same thing in every column. Optimizer rows report the salt-bridge share and the apparent diffusion coefficient as the MEAN over that run's THREE SEEDED held-out 800-molecule tests (gen_seed 1, 2 and 3), with the sample standard deviation over those three. The random-seed test is excluded from the rows and from the mean alike: its gen_seed is -1, drawn from the clock and recorded nowhere, so a mean containing it could not be reproduced. The two dimer columns carry no such spread for an optimizer run -- they are read from that TRAINING's own logs, one number per run -- while for a reference force field they carry the spread over its P* dimer replicas instead. The six reference rows are one 800-molecule simulation each, so their salt-bridge and diffusion cells show a single number.",
    "dimerization free energy = the depth of that force field's own dimer potential of mean force, the quantity FRET "
    "measures. Martini 2.1-E's value is the TARGET curve every run was trained against. The three bead swaps were "
    "measured under the same 31-window protocol, three replicas each; stock Martini 3 is the mean over every training "
    "run's OWN iteration-0 build, which is a stock-Martini-3 measurement at that same protocol. Both rows come from "
    "MBAR on the geometric-centre coordinate, re-derived 2026-08-24 by checks/check_pstar_pull_weights.py, NOT from the "
    "runs' own logged depths: those runs' pull weights were 1/m for the stock bead masses and a bead swap changes two of "
    "them, so GROMACS restrained a coordinate the estimator did not assume. The optimizer rows below are unaffected and "
    "keep their own logged values. ⚠ MARTINI 2.1-C IS BLANK ON PURPOSE: its interaction matrix holds $C_6$/$C_{12}$ "
    "under the same header Martini 3 uses for $\\sigma$/$\\epsilon$, so the reader would take $C_6 = 0.24145$ as a bead "
    "radius of 0.241 nm and finish without error. The number would be meaningless, so it is not measured.",
    "salt-bridge share = the percentage of intermolecular backbone-backbone contacts that join OPPOSITE charges "
    "(NH$_3^+\\cdots{}^-$OOC) rather than like charges, last frame, 0.6 nm cut-off. A charge-indifferent model sits at 50 %. "
    "This is a contact-map number, which is what an NMR structure tests and a binding free energy does not.",
    "$B_{22}$ = $-2\\pi\\int(e^{-w(r)/kT}-1)r^2\\,dr$ over the 0.30--1.80 nm fit range, measured by static light "
    "scattering in experiment. NEGATIVE means net attractive, POSITIVE means net repulsive. ⚠ Because Martini 2.1-E's "
    "own value is negative, ORANGE in this column means MORE attractive than Martini 2.1-E (stickier) and RED means "
    "LESS attractive, which is the opposite of the plain reading of the words above -- the rule is applied to the "
    "ratio, not to the signed number. All three bead swaps are strongly negative, between -9.6 and -21.3 nm$^3$, "
    "against stock Martini 3's -0.25: they bind pairs where stock Martini 3 barely does.",
    "apparent diffusion coefficient = the Einstein slope of the per-molecule mean squared displacement over the SECOND "
    "HALF of the 1.25 $\\mu$s run. These systems aggregate, so the motion is sub-diffusive and this is a fair comparison "
    "between these 20 systems, not a transferable constant. Measuring the second half on purpose: it separates a system "
    "that is still exchanging molecules from one that has frozen. phase13f moves like the others over the whole run "
    "(402 nm$^2$ against Martini 2.1-E's 766) and then stops, 32 nm$^2$ in the second half against 460.",
]


def draw_legend(fig, legend_f):
    ax = fig.add_axes([0.0, 0.0, 1.0, legend_f])
    ax.axis("off")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    x, y, sw, sh = 0.010, 0.90, 0.013, 0.055
    for i, (colour_hex, text) in enumerate(LEGEND_ENTRIES):
        row, col = divmod(i, 2)
        cx, cy = x + col * 0.44, y - row * 0.10
        ax.add_patch(plt.Rectangle((cx, cy), sw, sh, facecolor=colour_hex,
                                   edgecolor="#334155", linewidth=0.9,
                                   transform=ax.transAxes, clip_on=False))
        ax.text(cx + sw + 0.007, cy + sh / 2, text, fontsize=9.5,
                va="center", ha="left", transform=ax.transAxes)
    # The notes are placed by MEASURING each one, not by a fixed step. A fixed
    # step silently overlaps the moment a note gains a line, which is exactly
    # what happened when the first note grew to carry the Martini 2.1-C reason.
    renderer = fig.canvas.get_renderer()
    fig_h_px = fig.get_size_inches()[1] * fig.dpi
    yy = y - 0.20
    for note in COLUMN_NOTES:
        handle = ax.text(x, yy, note, fontsize=8.6, va="top", ha="left",
                         transform=ax.transAxes, wrap=True)
        handle._get_wrap_line_width = lambda: 0.97 * fig.get_size_inches()[0] * fig.dpi
        bbox = handle.get_window_extent(renderer=renderer)
        used = (bbox.height / fig_h_px) / legend_f       # axes-fraction height
        yy -= used + 0.030


def write_csv(rows, path):
    keys = [k for k, _ in COLUMNS]
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        # Every column that can carry a spread now does. The depth spread is over a
        # reference force field's P* dimer replicas; saltbridge/diffusion spreads are
        # over an optimizer run's three seeded 800-molecule held-out tests.
        sd_cols = ["depth_sd", "saltbridge_sd", "diffusion_sd"]
        w.writerow(["row"] + keys + sd_cols + ["n_replicas_dimer", "n_seeded_tests"]
                   + [f"colour_{k}" for k in keys])
        ref = next(r for r in rows if r["label"].startswith("Martini 2.1-E"))
        for r in rows:
            vals = ["" if r[k] is None else round(r[k], 6) for k in keys]
            vals += ["" if r.get(x) is None else round(r[x], 6) for x in sd_cols]
            vals += ["" if r.get("n_rep") is None else r["n_rep"]]
            vals += ["" if r.get("n_test") is None else r["n_test"]]
            cols = []
            for k in keys:
                if r is ref or r[k] is None:
                    cols.append("")
                else:
                    cols.append({GREEN: "green", RED: "red", ORANGE: "orange",
                                 WHITE: ""}[score(r[k], ref[k])])
            w.writerow([r["label"]] + vals + cols)
    return path


def write_figure(rows, path):
    ref = rows[0]
    headers = ["row"] + [h for _k, h in COLUMNS]
    cells, cellbg, labelbg = [], [], []
    for r in rows:
        line, bg = [r["label"]], []
        for k, _h in COLUMNS:
            v = r[k]
            line.append(cell_text(r, k))
            bg.append(REF_BG if r is ref else score(v, ref[k]))
        cells.append(line)
        cellbg.append(bg)
        labelbg.append(REF_BG if r["kind"] == "reference"
                       else SWAP_BG if r["kind"] == "swap" else WHITE)

    n_rows = len(cells)
    table_h = 1.2 + 0.42 * n_rows
    legend_h = 3.6
    fig_h = table_h + legend_h
    legend_f = legend_h / fig_h
    label_w = 0.34
    data_w = (1.0 - label_w) / len(COLUMNS)

    fig = plt.figure(figsize=(15, fig_h))
    ax = fig.add_axes([0.0, legend_f, 1.0, 1.0 - legend_f])
    ax.axis("off")
    t = ax.table(cellText=cells, colLabels=headers, cellLoc="center",
                 bbox=[0.0, 0.0, 1.0, 1.0], colWidths=[label_w] + [data_w] * len(COLUMNS))
    t.auto_set_font_size(False)
    t.set_fontsize(9.5)
    for (row, col), cell in t.get_celld().items():
        if row == 0:
            cell.set_text_props(weight="bold")
            cell.set_facecolor(HDR_BG)
            continue
        if col == 0:
            cell.set_facecolor(labelbg[row - 1])
            cell.set_text_props(ha="left",
                                weight="bold" if labelbg[row - 1] != WHITE else "normal")
            cell.PAD = 0.02
        else:
            cell.set_facecolor(cellbg[row - 1][col - 1])
    draw_legend(fig, legend_f)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


def main():
    rows, dropped, tgt_depth, pstar = collect()
    print(f"\n{len(rows)} row(s); Martini 2.1-E target depth {tgt_depth:.3f} kJ/mol")
    for label, got in pstar.items():
        runs = got.get("_runs", [])
        n = got.get("depth", (None, None, 0))[2]
        print(f"  P* dimer, {label}: {n} build(s), MBAR on the geometric centre")
        for name in runs:
            print(f"        {name}")
    for name in dropped:
        print(f"  -  {name}: no held-out test, dropped")
    write_csv(rows, drv.FIGURES_DIR / "validation_observables_table.csv")
    write_figure(rows, drv.FIGURES_DIR / "validation_observables_table.png")
    print("wrote output/all_simulations_figures/validation_observables_table.csv / .png")


if __name__ == "__main__":
    main()
