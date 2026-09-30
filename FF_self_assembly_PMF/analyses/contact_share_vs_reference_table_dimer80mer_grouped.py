#!/usr/bin/env python3
"""contact_share_vs_reference_table_dimer80mer_grouped.py -- a grouped, uncoloured
variant of contact_share_vs_reference_percent.png, requested 2026-09-01.

DIFFERENCES FROM contact_share_vs_reference_table.py:
  1. dimer-only runs excluded -- dimer_80mer/ only.
  2. Fixed row groups, in this order: stock Martini 3; Martini 2.1-E; the three
     tube-forming Martini 3 bead swaps from sixff_panel_800mol; then every
     dimer_80mer training run, alphabetical by directory name (Martini 2.1-C
     dropped -- it is neither Martini 2.1-E nor a tube-forming Martini 3 case).
  3. No +-10%-of-reference colour scoring and no colour legend. The only
     shading is a flat light-blue highlight on the BB-BB and SC23-BB columns
     (header and data cells), requested because those are the two channels
     the backbone-backbone freezing argument turns on (important.md Q62/Q115).

EVERY NUMBER IS STILL THE LAST FRAME of that run's own held-out 800-molecule
test, read from the contact-share analysis already on disk
(<test-dir>/analysis/contact_share/contact_share_last_frame.csv). Nothing is
recomputed here.

WHICH TEST DIRECTORY PER RUN. Prefers <run>/test; if that does not exist (five
of the newer optimizer-comparison arms only have seeded replicates), falls
back to <run>/test_seed1 and marks the row "[test_seed1]" in its label -- a
plain-text provenance note, not a colour, so it survives "no colouring" while
still not silently blending a different replicate into the same column as the
rest. A run with neither is dropped and printed, never dropped silently:
dimer_80mer-8p-50iter-adam and -sgd are still training (16/50 and 5/50 logged
iterations as of 2026-09-01) and dimer_80mer-8p-50iter-lm has three seeded
simulations on disk but none yet carries a contact-share analysis.
"""
from __future__ import annotations

import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import nb_params_table_all_runs as drv

FORK = Path(__file__).resolve().parent.parent
OUT_DIR = FORK / "output"
PANEL = OUT_DIR / "sixff_panel_800mol"
DIMER80MER = OUT_DIR / "dimer_80mer"
# Since 2026-09-11 that folder holds one subfolder per 80-molecule target shape and
# the runs sit inside those. drv.training_dirs() is the one place that knows it.
FIGURES_DIR = OUT_DIR / "all_simulations_figures"

PAIRS = ["SC1_SC1", "SC1_SC23", "SC23_SC23", "SC1_BB", "SC23_BB", "BB_BB"]
HEADERS = ["inner ring <->\ninner ring", "inner ring <->\nouter ring",
           "outer ring <->\nouter ring", "inner ring <->\nbackbone",
           "outer ring <->\nbackbone", "backbone <->\nbackbone"]
HIGHLIGHT_PAIRS = {"SC23_BB", "BB_BB"}

LIGHT_BLUE = "#e0f2fe"   # same pale sky-blue already used elsewhere in this
                          # project's figures for "reference" shading
WHITE = "#ffffff"
HDR_BG = "#e2e8f0"

# (directory, row label, bead set, kind) -- fixed order per the user's spec.
REFERENCE_ROWS = [
    (PANEL / "run1_stock_SC4TC5-Q5", "stock Martini 3 (SC4/TC5-Q5)", "SC4/TC5-Q5", "stock"),
    (PANEL / "run5_martini21E", "Martini 2.1-E  (REFERENCE)", "SC4/SC4-Qd/Qa", "reference"),
    (PANEL / "run2_SC4SC4-Q4", "bead swap SC4/SC4-Q4 (tube)", "SC4/SC4-Q4", "swap"),
    (PANEL / "run3_SC3SC3-Q3", "bead swap SC3/SC3-Q3 (tube)", "SC3/SC3-Q3", "swap"),
    (PANEL / "run4_SC4SC5-Q4", "bead swap SC4/SC5-Q4 (tube)", "SC4/SC5-Q4", "swap"),
]


def read_last_frame(analysis_dir: Path):
    path = analysis_dir / "contact_share" / "contact_share_last_frame.csv"
    if not path.exists():
        return None
    rows = {r["pair"]: r for r in csv.DictReader(open(path))}
    missing = [p for p in PAIRS if p not in rows]
    if missing:
        raise ValueError(f"{path} is missing site pairs {missing}")
    pct = {p: float(rows[p]["share_percent"]) for p in PAIRS}
    checksum = sum(pct.values())
    if not (99.0 <= checksum <= 101.0):
        raise ValueError(f"{path}: the six site-pair shares sum to {checksum:.3f}, not 100")
    return {"pct": pct}


def single(data):
    """One simulation dressed as a one-replicate mean, so rows are uniform."""
    return dict(data, pct_sd={k: 0.0 for k in data["pct"]}, n_seeds=1)


def discover_dimer80mer_rows():
    """One row per dimer_80mer training: the mean over its three SEEDED tests.

    ⭐ CHANGED 2026-09-07. This used to take `<run>/test` and fall back to
    `<run>/test_seed1`, tagging the label when it did, because three of the
    optimizer-comparison arms were still training when the figure was first built
    (2026-09-01) and had only a seeded replicate on disk. All eleven now have all
    four tests, and every row is the mean over test_seed1/2/3. The random-seed
    `test/` is excluded from the rows and from the mean alike: its gen_seed is -1,
    so a mean containing it could not be reproduced. The fallback and its label tag
    are therefore gone.
    """
    rows, dropped = [], []
    for run_dir in drv.training_dirs(("dimer_80mer",)):
        per_seed = []
        for t in drv.seed_test_dirs(run_dir):
            data = read_last_frame(t / "analysis")
            if data is not None:
                per_seed.append(data)
        if not per_seed:
            dropped.append(run_dir.name)
            continue
        pct, pct_sd = {}, {}
        for k in per_seed[0]["pct"]:
            pct[k], pct_sd[k], n = drv.mean_sd([d["pct"][k] for d in per_seed])
        rows.append({"label": run_dir.name, "beads": "SC4/TC5-Q5", "kind": "run",
                     "pct": pct, "pct_sd": pct_sd, "n_seeds": n})
    return rows, dropped


def collect():
    rows = []
    for d, label, beads, kind in REFERENCE_ROWS:
        data = read_last_frame(d / "analysis")
        if data is None:
            raise FileNotFoundError(f"reference row {label}: no contact-share analysis under {d}")
        rows.append({"label": label, "beads": beads, "kind": kind, **single(data)})
    run_rows, dropped = discover_dimer80mer_rows()
    rows += run_rows
    return rows, dropped


def write_csv(rows, path):
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["row", "bead_set", "n_seeds"] + PAIRS + [f"{p}_sd" for p in PAIRS])
        for r in rows:
            w.writerow([r["label"], r["beads"], r["n_seeds"]]
                       + [r["pct"][p] for p in PAIRS]
                       + [r["pct_sd"][p] for p in PAIRS])
    return path


def write_figure(rows, path):
    headers = ["row", "bead set"] + HEADERS
    cells, cellbg, labelbold = [], [], []
    for r in rows:
        vals = [f"{r['pct'][p]:.2f}" if r["n_seeds"] <= 1
                else f"{r['pct'][p]:.2f}\n$\\pm$ {r['pct_sd'][p]:.2f}" for p in PAIRS]
        cells.append([r["label"], r["beads"]] + vals)
        cellbg.append([LIGHT_BLUE if p in HIGHLIGHT_PAIRS else WHITE for p in PAIRS])
        labelbold.append(r["kind"] != "run")

    n_rows = len(cells)
    fig_h = 1.0 + 0.50 * n_rows

    label_w, bead_w = 0.30, 0.085
    n_data = len(PAIRS)
    data_w = (1.0 - label_w - bead_w) / n_data
    widths = [label_w, bead_w] + [data_w] * n_data

    fig = plt.figure(figsize=(18, fig_h))
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.axis("off")
    t = ax.table(cellText=cells, colLabels=headers, cellLoc="center",
                 bbox=[0.0, 0.0, 1.0, 1.0], colWidths=widths)
    t.auto_set_font_size(False)
    t.set_fontsize(9)
    for (row, col), cell in t.get_celld().items():
        if row == 0:
            cell.set_text_props(weight="bold")
            pair = PAIRS[col - 2] if col >= 2 else None
            cell.set_facecolor(LIGHT_BLUE if pair in HIGHLIGHT_PAIRS else HDR_BG)
            continue
        if col <= 1:
            cell.set_facecolor(WHITE)
            if col == 0:
                cell.set_text_props(ha="left",
                                    weight="bold" if labelbold[row - 1] else "normal")
                cell.PAD = 0.02
        else:
            cell.set_facecolor(cellbg[row - 1][col - 2])
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


def main():
    rows, dropped = collect()
    print(f"{len(rows)} row(s): {len(REFERENCE_ROWS)} reference + {len(rows) - len(REFERENCE_ROWS)} dimer_80mer run(s)")
    if dropped:
        print("dimer_80mer runs with no contact-share analysis under test/ or test_seed1/, dropped:")
        for name in dropped:
            print(f"  -  {name}")

    csv_path = write_csv(rows, FIGURES_DIR / "contact_share_vs_reference_percent_dimer80mer_grouped.csv")
    png_path = write_figure(rows, FIGURES_DIR / "contact_share_vs_reference_percent_dimer80mer_grouped.png")
    print(f"wrote {csv_path}")
    print(f"wrote {png_path}")


if __name__ == "__main__":
    main()
