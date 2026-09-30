#!/usr/bin/env python3
"""contact_share_vs_reference_table.py -- the held-out 800-molecule contact share
of every finished optimizer run, scored against Martini 2.1-E.

TWO TABLES, IDENTICAL ROWS AND IDENTICAL COLOURING, one in per cent and one in raw
contact counts:
    output/contact_share_vs_reference_percent.{csv,png}
    output/contact_share_vs_reference_counts.{csv,png}

EVERY NUMBER IS THE LAST FRAME of that system's own production trajectory, read
from the contact-share analysis already on disk
(analysis/contact_share/contact_share_last_frame.csv). Nothing is recomputed here,
so the two tables cannot drift from the per-run figures.

THE COLOUR RULE (the user's, 2026-08-23). Martini 2.1-E is the reference row. For
every other scored row, per column, ratio = value / reference value:
    green   0.90 <= ratio <= 1.10     within +-10 % of the reference
    red     ratio < 0.90              more than 10 % below
    orange  ratio > 1.10              more than 10 % above
Stock Martini 3 is left WHITE on the user's instruction: it is the failure
baseline, not a candidate, and it is not aggregated enough for a share comparison
to mean anything (4212 peptide-peptide contacts in its last frame against 35591
for Martini 2.1-E, both at 800 molecules in a ~16.5 nm box).

THE THREE BEAD SWAPS AND MARTINI 2.1-C ARE SCORED TOO. The user's rule named the
optimizer runs. These four are scored on the same rule because they are the
calibration: they show what a published tube-forming set, and a force field that
differs from the reference only in a bonded term, actually score. Without them
there is no way to judge whether +-5 % is a demanding band or a loose one.

COUNTS ARE COMPARABLE. Every system is 800 FF molecules in a 16.45-16.52 nm cubic
box, so raw counts need no normalisation; the count table's own total column is
the number the share table cannot show.

WHICH RUNS. Same discovery and same exclusions as nb_params_table_all_runs.py
(phase22/phase24 still running, phase4*/phase5* smoke tests, sixff_panel_800mol not
an optimization, plus anything under 10 logged iterations; unbiased_simulations/coarse_grained_water moved
out of output/ into PMF_prework/ on 2026-08-24 so it no longer needs an exclusion),
intersected with "has a finished held-out test carrying a contact-share analysis".
Every optimizer run dropped for want of a test is printed, never dropped silently.

⭐ EACH RUN ROW IS NOW THE MEAN OVER ITS THREE SEEDED HELD-OUT TESTS (2026-09-07).
Until then a row was one simulation, `<run>/test`. Every training that has held-out
tests now has four, and the three seeded ones -- test_seed1/2/3, with gen_seed fixed
to 1, 2 and 3 -- are the reproducible ones. `test/` is excluded from the rows and
from the mean alike, because its gen_seed is -1: GROMACS draws it from the clock and
records it nowhere, so a mean containing it could never be reproduced. (User's
decision, 2026-09-07; the run-directory rule lives in nb_params_table_all_runs.py as
SEED_TESTS / seed_test_dirs().)

WHAT THAT CHANGES IN THE OUTPUT. Each cell prints `mean ± sd` over n = 3 seeds, and
the CSV gains an `n_seeds` column plus one `<pair>_sd` column per site pair. The
colour rule is unchanged and is applied to the MEAN. A companion CSV,
contact_share_vs_reference_<kind>_per_seed.csv, carries every individual seed so
nothing is hidden behind an average. The six reference rows are single simulations,
so they carry n_seeds = 1 and no spread, and their cells print one number.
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

import nb_params_table_all_runs as drv

OUT_DIR = FORK / "output"
PANEL = OUT_DIR / "sixff_panel_800mol"

PAIRS = ["SC1_SC1", "SC1_SC23", "SC23_SC23", "SC1_BB", "SC23_BB", "BB_BB"]
HEADERS = ["inner ring <->\ninner ring", "inner ring <->\nouter ring",
           "outer ring <->\nouter ring", "inner ring <->\nbackbone",
           "outer ring <->\nbackbone", "backbone <->\nbackbone"]

GREEN, RED, ORANGE, WHITE = "#bbf7d0", "#fecaca", "#fed7aa", "#ffffff"
REF_BG, SWAP_BG, HDR_BG = "#e0f2fe", "#ede9fe", "#e2e8f0"

# (directory, row label, bead set, kind)
REFERENCE_ROWS = [
    (PANEL / "run1_stock_SC4TC5-Q5", "stock Martini 3 (SC4/TC5-Q5)", "SC4/TC5-Q5", "stock"),
    (PANEL / "run5_martini21E", "Martini 2.1-E  (REFERENCE)", "SC4/SC4-Qd/Qa", "reference"),
    (PANEL / "run2_SC4SC4-Q4", "bead swap SC4/SC4-Q4", "SC4/SC4-Q4", "swap"),
    (PANEL / "run3_SC3SC3-Q3", "bead swap SC3/SC3-Q3", "SC3/SC3-Q3", "swap"),
    (PANEL / "run4_SC4SC5-Q4", "bead swap SC4/SC5-Q4", "SC4/SC5-Q4", "swap"),
    (PANEL / "run6_martini21C", "Martini 2.1-C", "SC4/SC4-Qd/Qa", "reference"),
]


def read_last_frame(analysis_dir):
    path = Path(analysis_dir) / "contact_share" / "contact_share_last_frame.csv"
    if not path.exists():
        return None
    rows = {r["pair"]: r for r in csv.DictReader(open(path))}
    missing = [p for p in PAIRS if p not in rows]
    if missing:
        raise ValueError(f"{path} is missing site pairs {missing}")
    pct = {p: float(rows[p]["share_percent"]) for p in PAIRS}
    cnt = {p: int(rows[p]["count"]) for p in PAIRS}
    total = int(rows["TOTAL"]["count"]) if "TOTAL" in rows else sum(cnt.values())
    checksum = sum(pct.values())
    if not (99.0 <= checksum <= 101.0):
        raise ValueError(f"{path}: the six site-pair shares sum to {checksum:.3f}, not 100")
    if sum(cnt.values()) != total:
        raise ValueError(f"{path}: counts sum to {sum(cnt.values())}, TOTAL says {total}")
    return {"pct": pct, "cnt": cnt, "total": total}


def single(data):
    """One simulation dressed as a one-replicate mean, so rows are uniform."""
    return {"pct": data["pct"], "cnt": data["cnt"], "total": data["total"],
            "pct_sd": {p: 0.0 for p in PAIRS}, "cnt_sd": {p: 0.0 for p in PAIRS},
            "total_sd": 0.0, "n_seeds": 1, "per_seed": []}


def average(per_seed):
    """Mean and sample spread over a run's seeded held-out tests.

    per_seed is [(seed_name, data), ...] in seed order. Counts are averaged as
    floats and rounded only when printed: every system is 800 molecules in a
    16.45-16.52 nm box, so the counts are directly comparable and their mean is
    meaningful, but it is not itself an integer.
    """
    pct, pct_sd, cnt, cnt_sd = {}, {}, {}, {}
    for p in PAIRS:
        pct[p], pct_sd[p], n = drv.mean_sd([d["pct"][p] for _, d in per_seed])
        cnt[p], cnt_sd[p], _ = drv.mean_sd([d["cnt"][p] for _, d in per_seed])
    total, total_sd, n = drv.mean_sd([d["total"] for _, d in per_seed])
    return {"pct": pct, "pct_sd": pct_sd, "cnt": cnt, "cnt_sd": cnt_sd,
            "total": total, "total_sd": total_sd, "n_seeds": n, "per_seed": per_seed}


def collect():
    rows, dropped = [], []
    for d, label, beads, kind in REFERENCE_ROWS:
        data = read_last_frame(d / "analysis")
        if data is None:
            raise FileNotFoundError(f"reference row {label}: no contact-share analysis under {d}")
        rows.append({"label": label, "beads": beads, "kind": kind, **single(data)})

    runs, _ = drv.discover_runs()
    for run in runs:
        per_seed = []
        for test in drv.seed_test_dirs(run):
            data = read_last_frame(test / "analysis")
            if data is not None:
                per_seed.append((test.name, data))
        if not per_seed:
            dropped.append(run.name)
            continue
        rows.append({"label": run.name, "beads": "SC4/TC5-Q5", "kind": "run",
                     **average(per_seed)})
    return rows, dropped


def colour(value, ref):
    if ref == 0:
        return WHITE
    r = value / ref
    if r < 0.90:
        return RED
    if r > 1.10:
        return ORANGE
    return GREEN


def write_csv(rows, key, path, with_total):
    sd_key = key + "_sd"
    cols = (["row", "bead_set", "n_seeds"] + PAIRS
            + [f"{p}_sd" for p in PAIRS]
            + (["TOTAL_contacts", "TOTAL_contacts_sd"] if with_total else []))
    ref = next(r for r in rows if r["label"].startswith("Martini 2.1-E"))[key]
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(cols + [f"colour_{p}" for p in PAIRS])
        for r in rows:
            vals = [r[key][p] for p in PAIRS] + [r[sd_key][p] for p in PAIRS]
            if r["kind"] == "stock" or r["kind"] == "reference" and r["label"].startswith("Martini 2.1-E"):
                cols_col = ["" for _ in PAIRS]
            else:
                cols_col = [{GREEN: "green", RED: "red", ORANGE: "orange"}[colour(r[key][p], ref[p])]
                            for p in PAIRS]
            w.writerow([r["label"], r["beads"], r["n_seeds"]] + vals
                       + ([r["total"], r["total_sd"]] if with_total else []) + cols_col)
    return path


def write_per_seed_csv(rows, key, path, with_total):
    """Every individual seeded test, so no number is only visible as an average."""
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["row", "bead_set", "seed_test"] + PAIRS
                   + (["TOTAL_contacts"] if with_total else []))
        for r in rows:
            if not r["per_seed"]:                       # a single-simulation reference row
                w.writerow([r["label"], r["beads"], "(single simulation)"]
                           + [r[key][p] for p in PAIRS]
                           + ([r["total"]] if with_total else []))
                continue
            for seed_name, data in r["per_seed"]:
                w.writerow([r["label"], r["beads"], seed_name]
                           + [data[key][p] for p in PAIRS]
                           + ([data["total"]] if with_total else []))
    return path


def cell_text(value, sd, n, fmt):
    """`mean` for a single simulation, `mean ± sd` where seeds were averaged."""
    if n <= 1:
        return fmt(value)
    return f"{fmt(value)}\n$\\pm$ {fmt(sd)}"


def write_figure(rows, key, path, with_total, title, subtitle, fmt):
    sd_key = key + "_sd"
    ref = next(r for r in rows if r["label"].startswith("Martini 2.1-E"))[key]
    headers = ["row", "bead set"] + HEADERS + (["TOTAL\ncontacts"] if with_total else [])
    cells, cellbg, labelbg = [], [], []
    for r in rows:
        n = r["n_seeds"]
        vals = [cell_text(r[key][p], r[sd_key][p], n, fmt) for p in PAIRS]
        total_cell = [cell_text(r["total"], r["total_sd"], n, lambda v: f"{v:,.0f}")]
        cells.append([r["label"], r["beads"]] + vals + (total_cell if with_total else []))
        if r["label"].startswith("Martini 2.1-E"):
            bg = [REF_BG] * len(PAIRS)              # the reference itself
        elif r["kind"] == "stock":
            bg = [REF_BG] * len(PAIRS)              # a reference force field, not scored
        else:
            bg = [colour(r[key][p], ref[p]) for p in PAIRS]
        if with_total:
            # (2) the total contact count is scored on the same rule -- it is the
            # number the share table cannot show, so leaving it white would hide
            # the largest single difference between the row groups.
            tot_bg = (REF_BG if r["label"].startswith("Martini 2.1-E") or r["kind"] == "stock"
                      else colour(r["total"], next(x for x in rows if x["label"].startswith("Martini 2.1-E"))["total"]))
            cellbg.append(bg + [tot_bg])
        else:
            cellbg.append(bg)
        labelbg.append(REF_BG if r["kind"] in ("reference", "stock")
                       else SWAP_BG if r["kind"] == "swap"
                       else WHITE)

    n_rows = len(cells)
    table_h = 1.0 + 0.50 * n_rows          # two-line cells: mean over ± spread
    legend_h = 1.25                      # the colour key plus the replicate note
    fig_h = table_h + legend_h

    label_w, bead_w = 0.26, 0.085
    n_data = len(PAIRS) + (1 if with_total else 0)
    data_w = (1.0 - label_w - bead_w) / n_data
    widths = [label_w, bead_w] + [data_w] * n_data

    fig = plt.figure(figsize=(18, fig_h))
    legend_f = legend_h / fig_h
    ax = fig.add_axes([0.0, legend_f, 1.0, 1.0 - legend_f])
    ax.axis("off")
    t = ax.table(cellText=cells, colLabels=headers, cellLoc="center",
                 bbox=[0.0, 0.0, 1.0, 1.0], colWidths=widths)
    t.auto_set_font_size(False)
    t.set_fontsize(9)
    for (row, col), cell in t.get_celld().items():
        if row == 0:
            cell.set_text_props(weight="bold")
            cell.set_facecolor(HDR_BG)
            continue
        r = rows[row - 1]
        if col <= 1:
            cell.set_facecolor(labelbg[row - 1])
            if col == 0:
                cell.set_text_props(ha="left",
                                    weight="bold" if r["kind"] != "run" else "normal")
                cell.PAD = 0.02
        else:
            cell.set_facecolor(cellbg[row - 1][col - 2])
    draw_legend(fig, legend_f)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


LEGEND_ENTRIES = [
    (GREEN,  "within $\\pm$10 % of Martini 2.1-E"),
    (RED,    "more than 10 % below Martini 2.1-E"),
    (ORANGE, "more than 10 % above Martini 2.1-E"),
    (REF_BG, "not scored (Martini 2.1-E is the reference; stock Martini 3 is the failure baseline)"),
    (None,   "optimizer rows are the mean $\\pm$ standard deviation over that run's THREE seeded "
             "held-out tests (gen_seed 1, 2, 3); the six reference rows are one simulation each"),
]


def draw_legend(fig, legend_f):
    """The colour key, drawn as a small filled rectangle plus its meaning. This is
    the only thing under the table -- title and caption were removed on the user's
    instruction (2026-08-23)."""
    ax = fig.add_axes([0.0, 0.0, 1.0, legend_f])
    ax.axis("off")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    x, y, sw, sh = 0.012, 0.62, 0.016, 0.20
    swatches = [e for e in LEGEND_ENTRIES if e[0] is not None]
    notes = [e for e in LEGEND_ENTRIES if e[0] is None]
    for i, (colour_hex, text) in enumerate(swatches):
        row, col = divmod(i, 2)
        cx = x + col * 0.46
        cy = y - row * 0.42
        ax.add_patch(plt.Rectangle((cx, cy), sw, sh, facecolor=colour_hex,
                                   edgecolor="#334155", linewidth=0.9,
                                   transform=ax.transAxes, clip_on=False))
        ax.text(cx + sw + 0.008, cy + sh / 2, text, fontsize=9.5,
                va="center", ha="left", transform=ax.transAxes)
    # A note carries no swatch: it explains what the +- in every optimizer cell is.
    for j, (_, text) in enumerate(notes):
        ax.text(x, y - (len(swatches) + 1) // 2 * 0.42 - 0.16 - j * 0.30, text,
                fontsize=9.5, va="center", ha="left", transform=ax.transAxes)


def main():
    rows, dropped = collect()
    if not any(r["label"].startswith("Martini 2.1-E") for r in rows):
        raise AssertionError("Martini 2.1-E reference row is missing")
    n_seeded = sum(len(r["per_seed"]) for r in rows)
    print(f"{len(rows)} row(s): 6 reference + {len(rows) - 6} optimizer run(s), "
          f"averaged over {n_seeded} seeded held-out test(s)")
    odd = [(r["label"], r["n_seeds"]) for r in rows if r["kind"] == "run" and r["n_seeds"] != 3]
    if odd:
        print("  runs NOT averaged over exactly 3 seeds:")
        for label, n in odd:
            print(f"    -  {label}: n = {n}")
    if dropped:
        print("optimizer runs with no held-out contact-share analysis, dropped:")
        for name in dropped:
            print(f"  -  {name}")

    write_csv(rows, "pct", drv.FIGURES_DIR / "contact_share_vs_reference_percent.csv", False)
    write_per_seed_csv(rows, "pct",
                       drv.FIGURES_DIR / "contact_share_vs_reference_percent_per_seed.csv", False)
    write_figure(
        rows, "pct", drv.FIGURES_DIR / "contact_share_vs_reference_percent.png", False,
        "Held-out 800-molecule contact share by site pair, last frame, scored against Martini 2.1-E",
        "PER CENT of all peptide-peptide contacts in the last frame. The six site pairs sum to 100 % by "
        "construction, so this table shows composition, never how much contact there is.",
        lambda v: f"{v:.2f}",
    )
    write_csv(rows, "cnt", drv.FIGURES_DIR / "contact_share_vs_reference_counts.csv", True)
    write_per_seed_csv(rows, "cnt",
                       drv.FIGURES_DIR / "contact_share_vs_reference_counts_per_seed.csv", True)
    write_figure(
        rows, "cnt", drv.FIGURES_DIR / "contact_share_vs_reference_counts.png", True,
        "Held-out 800-molecule contact COUNT by site pair, last frame, scored against Martini 2.1-E",
        "RAW CONTACT COUNTS in the last frame, same rows and same colour rule as the per-cent table. Counts "
        "need no normalisation: every system is 800 FF molecules in a 16.45-16.52 nm cubic box.",
        lambda v: f"{v:,.0f}",
    )
    for name in ("percent", "counts"):
        print(f"wrote output/all_simulations_figures/contact_share_vs_reference_{name}"
              f".csv / .png / _per_seed.csv")


if __name__ == "__main__":
    main()
