#!/usr/bin/env python3
"""descriptor_last_frame_tables.py -- one page per descriptor: every system's
last-frame subparameter values scored against that subparameter's own threshold.

    output/adi_last_frame_comparison_table.{csv,png}
    output/sfi_last_frame_comparison_table.{csv,png}
    output/tfi_last_frame_comparison_table.{csv,png}
    output/vfi_last_frame_comparison_table.{csv,png}
    output/ffi_last_frame_comparison_table.{csv,png}

Renamed and generalised from tfi_perfect_comparison_table.py on 2026-08-23 at the
user's request. The TFI page keeps EXACTLY the seven columns it already had --
including VFI sphericity, which make_tfi_perfect_comparison.py borrows as an
anti-target -- and only its file name changed. The four new pages carry that
descriptor's own subparameters, with the same layout, the same row order, the same
colours and the same sources.

ROWS: the 14 optimizer runs' held-out 800-molecule tests plus the 6
sixff_panel_800mol force fields.

VALUES AND PASS/FAIL ARE READ, NEVER RE-DERIVED. Both come from each system's own
descriptor_subparameter_analysis/last_frame_tables/last_frame_summary.csv, which
already carries value_mean and a `pass` column computed from
threshold_op/threshold_value. Re-implementing the comparison here would be a second
definition of the same rule and could drift from the per-run figures.

COLOUR: green where that system passes the subparameter's own threshold, red where
it does not. There is no +-10 % band -- a threshold is a threshold. No title, no
caption, no legend.

⚑ THREE SUBPARAMETERS CARRY NO THRESHOLD OPERATOR and cannot be scored:
ADI/adaptive_cutoff and FFI/mean_angle record no threshold at all (their own `pass`
column reads "—"), and FFI/fop records a value of 0.1 with no operator, so its
`pass` cannot be re-derived and is taken as written. Those cells are left white.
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

# {descriptor: [(descriptor, subparameter, header), ...]}. The TFI list is the one
# make_tfi_perfect_comparison.py already used, unchanged; the rest are that
# descriptor's own subparameters in the order last_frame_summary.csv reports them.
SPECS = {
    "ADI": [("ADI", "largest_cluster_size", "largest\ncluster size"),
            ("ADI", "adaptive_cutoff", "adaptive\ncutoff")],
    "SFI": [("SFI", "sheet_size", "sheet size"),
            ("SFI", "planarity_rmsd", "planarity\nRMSD"),
            ("SFI", "curvature_rmsd", "curvature\nRMSD")],
    "TFI": [("TFI", "asphericity", "asphericity"),
            ("TFI", "eigenvalue_ratio", "eigenvalue\nratio"),
            ("TFI", "radial_std", "radial_std"),
            ("TFI", "tube_segment_ratio", "tube segment\nratio"),
            ("TFI", "hollow", "hollow"),
            ("TFI", "angular_uniformity", "angular\nuniformity"),
            ("VFI", "sphericity", "VFI\nsphericity")],
    "VFI": [("VFI", "sphericity", "sphericity"),
            ("VFI", "hollowness", "hollowness"),
            ("VFI", "asphericity", "asphericity"),
            ("VFI", "acylindricity", "acylindricity")],
    "FFI": [("FFI", "shape_ratio1", "shape\nratio 1"),
            ("FFI", "shape_ratio2", "shape\nratio 2"),
            ("FFI", "mean_angle", "mean angle"),
            ("FFI", "std_angle", "std angle"),
            ("FFI", "fop", "fop")],
}

GREEN, RED, AMBER, WHITE = "#bbf7d0", "#fecaca", "#fde68a", "#ffffff"
PASS_MARK = "✓"          # what last_frame_summary.csv writes for a pass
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


def as_single(summary):
    """One simulation dressed as a one-replicate record, so rows are uniform."""
    out = {}
    for key, rec in summary.items():
        scored = 1 if rec["threshold_op"] else 0
        out[key] = dict(rec, value_mean=float(rec["value_mean"]), value_sd=0.0,
                        n_seeds=1, n_scored=scored,
                        n_pass=1 if (scored and rec["pass"] == PASS_MARK) else 0)
    return out


def aggregate(summaries):
    """Combine one training's seeded held-out tests into one record per subparameter.

    THE VALUE IS AVERAGED. THE VERDICT IS NOT. Each seed's own pass is read and
    counted, and a subparameter that passes in some seeds and fails in others is
    reported as mixed rather than settled by scoring the mean. Morphology here is a
    draw from a distribution, not a fixed property of the parameter set
    (important.md Q113), so "2 of 3" is the honest answer, and collapsing it to one
    verdict would discard exactly what the replicates were run to measure.
    """
    keys = set()
    for s in summaries:
        keys |= set(s)
    out = {}
    for key in keys:
        recs = [s[key] for s in summaries if key in s]
        mean, sd, n = drv.mean_sd([float(r["value_mean"]) for r in recs])
        scored = [r for r in recs if r["threshold_op"]]
        n_pass = sum(1 for r in scored if r["pass"] == PASS_MARK)
        out[key] = dict(recs[0], value_mean=mean, value_sd=sd, n_seeds=n,
                        n_scored=len(scored), n_pass=n_pass)
        # `pass` is kept so threshold_text and any other reader still works; every
        # colour decision below goes through n_pass / n_scored instead.
        out[key]["pass"] = PASS_MARK if scored and n_pass == len(scored) else "\u2717"
    return out


def collect():
    rows, dropped = [], []
    for d, label, kind in REFERENCE_ROWS:
        s = read_summary(d / "analysis")
        if s is None:
            raise FileNotFoundError(f"{label}: no last_frame_summary.csv under {d}")
        rows.append({"label": label, "kind": kind, "summary": as_single(s)})
    for run in drv.discover_runs()[0]:
        per_seed = [read_summary(t / "analysis") for t in drv.seed_test_dirs(run)]
        per_seed = [s for s in per_seed if s is not None]
        if not per_seed:
            dropped.append(run.name)
            continue
        rows.append({"label": run.name, "kind": "run", "summary": aggregate(per_seed)})
    return rows, dropped


def threshold_text(rows, rows_spec):
    """One threshold per column, taken from the CSV itself and asserted identical
    across every system -- a column whose threshold differed by system would make
    the colours incomparable."""
    out = {}
    for desc, key, _hdr in rows_spec:
        seen = {(r["summary"][(desc, key)]["threshold_op"],
                 r["summary"][(desc, key)]["threshold_value"])
                for r in rows if (desc, key) in r["summary"]}
        if len(seen) != 1:
            raise AssertionError(f"{desc}/{key}: systems disagree on the threshold: {seen}")
        op, val = seen.pop()
        unit = next(r["summary"][(desc, key)]["unit"] for r in rows if (desc, key) in r["summary"])
        if not op:
            # No operator recorded: ADI/adaptive_cutoff and FFI/mean_angle have no
            # threshold at all, FFI/fop has a value but no comparison. Show the unit
            # only; those cells are left white and their pass column is taken as
            # written rather than re-derived.
            out[(desc, key)] = f"({unit})" if unit else "(no threshold)"
        else:
            op = {">=": "≥", "<=": "≤"}.get(op, op)
            out[(desc, key)] = f"({op} {float(val):g}{' ' + unit if unit else ''})"
    return out


def number(key, v):
    if key in ("radial_std", "planarity_rmsd", "curvature_rmsd", "adaptive_cutoff"):
        return f"{v:.2f} Å"
    if key in ("largest_cluster_size", "sheet_size"):
        return f"{v:,.0f}"
    if key in ("mean_angle", "std_angle"):
        return f"{v:.1f}°"
    return f"{v:.3f}"


def fmt(desc, key, rec):
    """The value, then its spread over the seeds, then how many of them passed."""
    text = number(key, float(rec["value_mean"]))
    if rec.get("n_seeds", 1) > 1:
        text += "\n$\\pm$ " + number(key, rec["value_sd"])
        if rec.get("n_scored", 0):
            text += f"\n{rec['n_pass']}/{rec['n_scored']} pass"
    return text


def write_csv(rows, thresholds, rows_spec, path):
    cols = ["row"] + [f"{d}/{k}" for d, k, _ in rows_spec]
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(cols + ["n_seeds"]
                   + [f"sd_{d}/{k}" for d, k, _ in rows_spec]
                   + [f"pass_{d}/{k}" for d, k, _ in rows_spec]
                   + [f"threshold_{d}/{k}" for d, k, _ in rows_spec])
        for r in rows:
            vals, sds, passes = [], [], []
            n_seeds = 1
            for d, k, _ in rows_spec:
                rec = r["summary"].get((d, k))
                vals.append(float(rec["value_mean"]) if rec else "")
                sds.append(rec.get("value_sd", "") if rec else "")
                if not rec:
                    passes.append("")
                elif not rec["threshold_op"]:
                    passes.append("not scored")
                else:
                    passes.append(f"{rec['n_pass']}/{rec['n_scored']}")
                if rec:
                    n_seeds = rec.get("n_seeds", 1)
            w.writerow([r["label"]] + vals + [n_seeds] + sds + passes
                       + [thresholds[(d, k)] for d, k, _ in rows_spec])
    return path


def write_figure(rows, thresholds, rows_spec, path):
    headers = ["row"] + [f"{h}\n{thresholds[(d, k)]}" for d, k, h in rows_spec]
    cells, cellbg, labelbg = [], [], []
    for r in rows:
        line, bg = [r["label"]], []
        for d, k, _ in rows_spec:
            rec = r["summary"].get((d, k))
            if rec is None:
                line.append("—"); bg.append(WHITE); continue
            line.append(fmt(d, k, rec))
            if not rec["threshold_op"]:
                bg.append(WHITE)          # no operator recorded, nothing to score
            else:
                n_pass, n_scored = rec.get("n_pass", 0), rec.get("n_scored", 1)
                bg.append(GREEN if n_pass == n_scored
                          else RED if n_pass == 0 else AMBER)
        cells.append(line)
        cellbg.append(bg)
        labelbg.append(REF_BG if r["kind"] == "reference"
                       else SWAP_BG if r["kind"] == "swap" else WHITE)

    n_rows = len(cells)
    fig_h = 1.9 + 0.66 * n_rows      # cells carry value, spread and pass count
    label_w = 0.30
    data_w = (1.0 - label_w) / len(rows_spec)
    widths = [label_w] + [data_w] * len(rows_spec)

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
    rows, dropped = collect()
    print(f"{len(rows)} row(s): 6 reference + {len(rows) - 6} optimizer test(s)")
    for name in dropped:
        print(f"  -  {name}: no descriptor summary, dropped")
    for desc in ("ADI", "SFI", "TFI", "VFI", "FFI"):
        rows_spec = SPECS[desc]
        thresholds = threshold_text(rows, rows_spec)
        stem = f"{desc.lower()}_last_frame_comparison_table"
        write_csv(rows, thresholds, rows_spec, drv.FIGURES_DIR / f"{stem}.csv")
        write_figure(rows, thresholds, rows_spec, drv.FIGURES_DIR / f"{stem}.png")
        cols = "  ".join(f"{k}{thresholds[(d, k)]}" for d, k, _h in rows_spec)
        print(f"  {desc}: {len(rows_spec)} column(s) -> output/all_simulations_figures/{stem}.png")
        print(f"       {cols}")

    # The old name, superseded. Removed only once the new file exists.
    old_png = drv.FIGURES_DIR / "tfi_perfect_comparison_table.png"
    old_csv = drv.FIGURES_DIR / "tfi_perfect_comparison_table.csv"
    if (drv.FIGURES_DIR / "tfi_last_frame_comparison_table.png").exists():
        for f in (old_png, old_csv):
            if f.exists():
                f.unlink()
                print(f"  removed superseded {f.name}")


if __name__ == "__main__":
    main()
