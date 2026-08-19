#!/usr/bin/env python
"""
make_tfi_perfect_comparison.py

Render a "perfect tube" TFI-subparameter-vs-target comparison table PNG, in the
same style as the (hand-made, not scripted) tfi_target_comparison.png found in
targets/ff_synthtube_perfect_582/. Reads a sim's
descriptor_results/descriptor_subparameter_analysis/last_frame_tables/last_frame_summary.csv
(the standard output of run_descriptor_subparams.sh) and renders:

    Subparameter & TFI threshold | Optimization target | <sim> value | Threshold pass? | Target hit?

for the 7 rows that matter for tube-perfection (TFI: asphericity, eigenvalue_ratio,
radial_std, tube_segment_ratio, hollow; VFI: sphericity; TFI: angular_uniformity).

Usage:
    make_tfi_perfect_comparison.py --descriptor-root DIR --sim-label NAME --out OUT.png
"""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

# (descriptor, subparameter, display name, target text, band-check) - band-check is
# (lo, hi) for a "target hit" band, or None if target hit == threshold pass.
ROWS = [
    ("TFI", "asphericity", "asphericity\n(> 0.5)", "≈ 0.70\n(real tube: 0.64–0.75)", (0.64, 0.75)),
    ("TFI", "eigenvalue_ratio", "eigenvalue_ratio\n(< 0.30)", "redundant with\nasphericity", None),
    ("TFI", "radial_std", "radial_std\n(< 12 Å)", "7–10 Å\n(content-related)", (7.0, 10.0)),
    ("TFI", "tube_segment_ratio", "tube_segment_ratio\n(≥ 0.50)", "secondary\n(1200/1600 FF only)", None),
    ("TFI", "hollow", "hollow\n(> 0.50 frac)", "soft bonus\n(≤ 1, fragile)", None),
    ("TFI", "angular_uniformity", "angular_uniformity\n(> 0.04)", "secondary in focus", None),
    ("VFI", "sphericity", "VFI sphericity\n(≥ 0.50)", "anti-target\nkeep ≤ 0.85", (0.0, 0.85)),
]


def load_summary(csv_path):
    rows = {}
    with open(csv_path) as fh:
        for r in csv.DictReader(fh):
            rows[(r["descriptor"], r["subparameter"])] = r
    return rows


def fmt_value(row, key):
    v = float(row["value_mean"])
    if key == "radial_std":
        return f"{v:.2f} Å"
    if key == "hollow":
        return f"{v:.3f}"
    return f"{v:.3f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--descriptor-root", required=True,
                     help="Sim's descriptor_results dir (contains descriptor_subparameter_analysis/)")
    ap.add_argument("--sim-label", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    csv_path = (Path(args.descriptor_root) / "descriptor_subparameter_analysis"
                / "last_frame_tables" / "last_frame_summary.csv")
    summary = load_summary(csv_path)

    table_rows = []
    for desc, key, disp, target_txt, band in ROWS:
        row = summary.get((desc, key))
        if row is None:
            table_rows.append((disp, target_txt, "—", "—", "—"))
            continue
        val = float(row["value_mean"])
        threshold_pass = (row["pass"] == "✓")
        if band is not None:
            target_hit = "✓" if (threshold_pass and band[0] <= val <= band[1]) else ("~" if threshold_pass else "✗")
        else:
            target_hit = "✓" if threshold_pass else "✗"
        table_rows.append((disp, target_txt, fmt_value(row, key), "✓" if threshold_pass else "✗", target_hit))

    # ---- render (matches tfi_target_comparison.png's visual style) ----
    COLS = ["Subparameter\n& TFI threshold", "Optimization target\n(from TFI_target_suggestions)",
            args.sim_label, "Threshold\npass?", "Target\nhit?"]
    COL_FRAC = [0.26, 0.30, 0.22, 0.11, 0.11]
    FIG_W = 15.5
    FIG_PAD = 0.05
    USABLE = FIG_W - 2 * FIG_PAD
    col_w = [f * USABLE for f in COL_FRAC]
    edges = [FIG_PAD]
    for w in col_w:
        edges.append(edges[-1] + w)

    ROW_H, HEAD_H = 1.05, 0.85
    n_rows = len(table_rows)
    FIG_H = HEAD_H + n_rows * ROW_H + 0.10

    fig, ax = plt.subplots(figsize=(FIG_W, FIG_H))
    ax.set_xlim(0, FIG_W)
    ax.set_ylim(0, FIG_H)
    ax.axis("off")

    def cx(ci):
        return (edges[ci] + edges[ci + 1]) / 2.0

    y_head = FIG_H - HEAD_H
    ax.add_patch(Rectangle((FIG_PAD, y_head), USABLE, HEAD_H, facecolor="#2c3e50", edgecolor="white", lw=0))
    for ci, h in enumerate(COLS):
        ax.text(cx(ci), y_head + HEAD_H / 2, h, ha="center", va="center",
                fontsize=11, fontweight="bold", color="white", linespacing=1.3)

    MARK_COLOR = {"✓": "#1e8449", "✗": "#c0392b", "~": "#af7607", "—": "#888888"}
    y = y_head
    for ri, (disp, target_txt, val_txt, thr_pass, tgt_hit) in enumerate(table_rows):
        y -= ROW_H
        bg = "#f4f6f7" if ri % 2 else "white"
        ax.add_patch(Rectangle((FIG_PAD, y), USABLE, ROW_H, facecolor=bg, edgecolor="#cccccc", lw=0.5))
        ax.text(edges[0] + 0.12, y + ROW_H / 2, disp, ha="left", va="center",
                fontsize=10, fontweight="bold", color="#1a1a1a", linespacing=1.3)
        ax.text(cx(1), y + ROW_H / 2, target_txt, ha="center", va="center",
                fontsize=9.5, color="#333333", linespacing=1.3, multialignment="center")
        ax.text(cx(2), y + ROW_H / 2, val_txt, ha="center", va="center",
                fontsize=12, fontweight="bold", color="#1a5276")
        ax.text(cx(3), y + ROW_H / 2, thr_pass, ha="center", va="center",
                fontsize=15, fontweight="bold", color=MARK_COLOR[thr_pass])
        ax.text(cx(4), y + ROW_H / 2, tgt_hit, ha="center", va="center",
                fontsize=15, fontweight="bold", color=MARK_COLOR[tgt_hit])

    for ci in range(1, len(COLS)):
        ax.plot([edges[ci], edges[ci]], [y, y_head], color="#aaaaaa", lw=0.7, zorder=2)

    plt.tight_layout(pad=0)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(args.out, dpi=200, bbox_inches="tight", facecolor="white")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
