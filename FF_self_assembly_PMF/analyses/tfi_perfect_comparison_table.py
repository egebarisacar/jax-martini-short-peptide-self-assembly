#!/usr/bin/env python3
"""tfi_perfect_comparison_table.py -- every system's tfi_perfect_comparison values
on one page: output/tfi_perfect_comparison_table.{csv,png}.

ROWS: the 14 optimizer runs' held-out 800-molecule tests plus the 6
sixff_panel_800mol force fields. Same discovery and same exclusions as
nb_params_table_all_runs.py.

COLUMNS: the seven subparameters make_tfi_perfect_comparison.py puts in each run's
own figure, with each one's threshold in the header.

VALUES AND PASS/FAIL ARE READ, NEVER RE-DERIVED. Both come from
descriptor_subparameter_analysis/last_frame_tables/last_frame_summary.csv, which
already carries value_mean and its own `pass` column computed from
threshold_op/threshold_value. Re-implementing the comparison here would be a second
definition of the same rule and could drift from the per-run figures.

COLOUR: green where that system passes the subparameter's own threshold, red where
it does not (user, 2026-08-23). There is no +-10 % band here -- a threshold is a
threshold. No title, no caption, no legend, on the same instruction.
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

# (descriptor, subparameter, header) -- the header's threshold text is filled in
# from the CSV's own threshold_op/threshold_value so it can never disagree with it.
ROWS_SPEC = [
    ("TFI", "asphericity", "asphericity"),
    ("TFI", "eigenvalue_ratio", "eigenvalue\nratio"),
    ("TFI", "radial_std", "radial_std"),
    ("TFI", "tube_segment_ratio", "tube segment\nratio"),
    ("TFI", "hollow", "hollow"),
    ("TFI", "angular_uniformity", "angular\nuniformity"),
    ("VFI", "sphericity", "VFI\nsphericity"),
]

GREEN, RED, WHITE = "#bbf7d0", "#fecaca", "#ffffff"
REF_BG, SWAP_BG, HDR_BG = "#e0f2fe", "#ede9fe", "#e2e8f0"

REFERENCE_ROWS = [
    (PANEL / "run1_stock_SC4TC5-Q5", "stock Martini 3 (SC4/TC5-Q5)", "reference"),
    (PANEL / "run5_martini21E", "Martini 2.1-E", "reference"),
    (PANEL / "run2_SC4SC4-Q4", "bead swap SC4/SC4-Q4", "swap"),
    (PANEL / "run3_SC3SC3-Q3", "bead swap SC3/SC3-Q3", "swap"),
    (PANEL / "run4_SC4SC5-Q4", "bead swap SC4/SC5-Q4", "swap"),
    (PANEL / "run6_martini21C", "Martini 2.1-C", "reference"),
]


def read_summary(analysis_dir):
    path = (Path(analysis_dir) / "descriptor_results" / "descriptor_subparameter_analysis"
            / "last_frame_tables" / "last_frame_summary.csv")
    if not path.exists():
        return None
    out = {}
    for r in csv.DictReader(open(path)):
        out[(r["descriptor"], r["subparameter"])] = r
    return out


def collect():
    rows, dropped = [], []
    for d, label, kind in REFERENCE_ROWS:
        s = read_summary(d / "analysis")
        if s is None:
            raise FileNotFoundError(f"{label}: no last_frame_summary.csv under {d}")
        rows.append({"label": label, "kind": kind, "summary": s})
    for run in drv.discover_runs()[0]:
        s = read_summary(run / "test" / "analysis")
        if s is None:
            dropped.append(run.name)
            continue
        rows.append({"label": run.name, "kind": "run", "summary": s})
    return rows, dropped


def threshold_text(rows):
    """One threshold per column, taken from the CSV itself and asserted identical
    across every system -- a column whose threshold differed by system would make
    the colours incomparable."""
    out = {}
    for desc, key, _hdr in ROWS_SPEC:
        seen = {(r["summary"][(desc, key)]["threshold_op"],
                 r["summary"][(desc, key)]["threshold_value"])
                for r in rows if (desc, key) in r["summary"]}
        if len(seen) != 1:
            raise AssertionError(f"{desc}/{key}: systems disagree on the threshold: {seen}")
        op, val = seen.pop()
        op = {">=": "≥", "<=": "≤"}.get(op, op)
        unit = next(r["summary"][(desc, key)]["unit"] for r in rows if (desc, key) in r["summary"])
        out[(desc, key)] = f"({op} {float(val):g}{' ' + unit if unit else ''})"
    return out


def fmt(desc, key, rec):
    v = float(rec["value_mean"])
    return f"{v:.2f} Å" if key == "radial_std" else f"{v:.3f}"


def write_csv(rows, thresholds, path):
    cols = ["row"] + [f"{d}/{k}" for d, k, _ in ROWS_SPEC]
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(cols + [f"pass_{d}/{k}" for d, k, _ in ROWS_SPEC]
                   + [f"threshold_{d}/{k}" for d, k, _ in ROWS_SPEC])
        for r in rows:
            vals, passes = [], []
            for d, k, _ in ROWS_SPEC:
                rec = r["summary"].get((d, k))
                vals.append(float(rec["value_mean"]) if rec else "")
                passes.append(("pass" if rec["pass"] == "✓" else "fail") if rec else "")
            w.writerow([r["label"]] + vals + passes
                       + [thresholds[(d, k)] for d, k, _ in ROWS_SPEC])
    return path


def write_figure(rows, thresholds, path):
    headers = ["row"] + [f"{h}\n{thresholds[(d, k)]}" for d, k, h in ROWS_SPEC]
    cells, cellbg, labelbg = [], [], []
    for r in rows:
        line, bg = [r["label"]], []
        for d, k, _ in ROWS_SPEC:
            rec = r["summary"].get((d, k))
            if rec is None:
                line.append("—"); bg.append(WHITE); continue
            line.append(fmt(d, k, rec))
            bg.append(GREEN if rec["pass"] == "✓" else RED)
        cells.append(line)
        cellbg.append(bg)
        labelbg.append(REF_BG if r["kind"] == "reference"
                       else SWAP_BG if r["kind"] == "swap" else WHITE)

    n_rows = len(cells)
    fig_h = 1.1 + 0.40 * n_rows
    label_w = 0.30
    data_w = (1.0 - label_w) / len(ROWS_SPEC)
    widths = [label_w] + [data_w] * len(ROWS_SPEC)

    fig = plt.figure(figsize=(16, fig_h))
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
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
        if col == 0:
            cell.set_facecolor(labelbg[row - 1])
            cell.set_text_props(ha="left",
                                weight="bold" if labelbg[row - 1] != WHITE else "normal")
            cell.PAD = 0.02
        else:
            cell.set_facecolor(cellbg[row - 1][col - 1])
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


def main():
    # ⛔ SUPERSEDED 2026-08-23 by descriptor_last_frame_tables.py, which emits this
    # page as tfi_last_frame_comparison_table.{csv,png} with identical columns and
    # actively deletes this script's old output. Left executable it would now also
    # be WRONG: it still reads <run>/test, while every cross-run table has read the
    # three SEEDED held-out tests since 2026-09-07. Refuse rather than write a table
    # that silently disagrees with its five siblings.
    raise SystemExit(
        "tfi_perfect_comparison_table.py is superseded by descriptor_last_frame_tables.py.\n"
        "Run that instead; it writes tfi_last_frame_comparison_table.{csv,png} with the\n"
        "same seven columns, averaged over each run's three seeded held-out tests.")

def _unused_main():
    rows, dropped = collect()
    thresholds = threshold_text(rows)
    print(f"{len(rows)} row(s): 6 reference + {len(rows) - 6} optimizer test(s)")
    for name in dropped:
        print(f"  -  {name}: no descriptor summary, dropped")
    for (d, k), txt in thresholds.items():
        print(f"  {d}/{k:<20} {txt}")
    write_csv(rows, thresholds, drv.FIGURES_DIR / "tfi_perfect_comparison_table.csv")
    write_figure(rows, thresholds, drv.FIGURES_DIR / "tfi_perfect_comparison_table.png")
    print("wrote output/all_simulations_figures/tfi_perfect_comparison_table.csv / .png")


if __name__ == "__main__":
    main()
