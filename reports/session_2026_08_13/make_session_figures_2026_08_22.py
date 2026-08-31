#!/usr/bin/env python3
"""Figures for Parts XXXII-XXXV of report.pdf, added 22 August 2026.

    python make_session_figures_2026_08_22.py

Three figures, every number read from a run's own log files or from
`FF_self_assembly_PMF/output/condensation_kinetics.json` -- nothing typed in.

    V1_update_rule.png    what the loss asks each group to do, against what the
                          optimizer lets it do, for the two update rules
    V2_condensation.png   largest-cluster growth at one matched box and
                          concentration, now that both Martini 2.1 panel runs
                          start dispersed
    V3_water_water.png    what a tenth trainable group cost, and why its
                          gradient is the noisy one

Colour note: same house palette as make_split_figures.py and make_target_figures.py
-- blue, orange, ink, grey only, with grey reserved for gridlines, reference bands
and out-of-range marks rather than used as a data series next to blue.
"""
from __future__ import annotations

import ast
import csv
import json
import re
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parent
FIG = HERE / "figures"
FIG.mkdir(exist_ok=True)
REPO = HERE.parent.parent
OUT = REPO / "FF_self_assembly_PMF" / "output"
# Written by FF_self_assembly_PMF/analyses/condensation_kinetics.py --with-series,
# one entry per force field; kept here so this script needs no trajectory.
SERIES_JSON = HERE / "condensation_series.json"

BLUE = "#1b6ca8"
ORANGE = "#e08b2a"
INK = "#1a1a1a"
GREY = "#7a7a7a"
PALE = "#d9d9d9"

plt.rcParams.update({
    "font.size": 12, "axes.titlesize": 13, "axes.labelsize": 12,
    "figure.dpi": 160, "savefig.dpi": 160,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.alpha": 0.25, "grid.linewidth": 0.6,
})

# Plain-English names, so no figure asks the reader to decode an internal label.
PRETTY = {
    "S_ring_S_ring": "Small ring ↔ Small ring",
    "S_ring_T_ring": "Small ring ↔ Tiny ring",
    "T_ring_T_ring": "Tiny ring ↔ Tiny ring",
    "S_ring_backbone": "Small ring ↔ backbone",
    "T_ring_backbone": "Tiny ring ↔ backbone",
    "S_ring_water": "Small ring ↔ water",
    "T_ring_water": "Tiny ring ↔ water",
    "backbone_backbone": "backbone ↔ backbone",
    "backbone_water": "backbone ↔ water",
    "water_water": "water ↔ water",
}


def read_weighting(run):
    """Read a run's own analysis/overview/update_rule_weighting.csv."""
    path = OUT / run / "analysis" / "overview" / "update_rule_weighting.csv"
    groups, grad, step = [], [], []
    meta = {}
    with open(path) as fh:
        for row in csv.reader(fh):
            if not row:
                continue
            if row[0] == "group":
                continue
            if len(row) == 2:
                meta[row[0]] = row[1]
                continue
            groups.append(row[0])
            grad.append(float(row[2]))
            step.append(float(row[3]))
    return groups, np.array(grad), np.array(step), meta


def read_gradients(run):
    """Per-iteration gradient vectors from a run's own log/grads.txt."""
    text = (OUT / run / "log" / "grads.txt").read_text()
    rows = []
    for block in re.finditer(r"Array\(\[(.*?)\]", text, re.S):
        rows.append([float(v) for v in block.group(1).replace("\n", " ").split(",")])
    return np.array(rows)


def read_summary(run):
    path = OUT / run / "analysis" / "overview" / "iteration_summary.csv"
    with open(path) as fh:
        return list(csv.DictReader(fh))


# ------------------------------------------------------------------ figure V1
def fig_update_rule():
    ada_groups, ada_grad, ada_step, ada_meta = read_weighting(
        "phase13e-dimer-split_5to9p-50iter")
    sgd_groups, sgd_grad, sgd_step, sgd_meta = read_weighting(
        "phase23-dimer-split_5to9p-50iter-sgd")
    assert ada_groups == sgd_groups, "the two runs must share a group set"
    labels = [PRETTY[g] for g in ada_groups]
    y = np.arange(len(labels))

    fig, axes = plt.subplots(1, 2, figsize=(10.4, 5.0),
                             gridspec_kw={"width_ratios": [1.0, 1.25]})
    lr_ada = float(ada_meta["learning_rate"])

    ax = axes[0]
    ax.barh(y, ada_grad, color=BLUE, height=0.66)
    ax.set_yticks(y); ax.set_yticklabels(labels)
    ax.set_xlabel("mean |∂L/∂log s| (dimensionless)")
    ax.set_title("(a) what the loss asks for")
    ax.set_xlim(0, ada_grad.max() * 1.35)
    ax.set_ylim(len(labels) - 0.4, -2.4)
    ax.annotate("largest ÷ smallest\n"
                f"= {ada_grad.max() / ada_grad.min():.1f}×",
                xy=(0.96, 0.04), xycoords="axes fraction", ha="right",
                fontsize=11.5, color=INK)

    # Both rules in one panel, on one axis: the comparison is the point, and the
    # shared scale is what shows plain gradient descent crossing the ceiling
    # Adagrad's own update can never cross.
    ax = axes[1]
    h = 0.36
    ax.barh(y - h / 2, ada_step, color=BLUE, height=h, label="Adagrad, rate 0.02")
    ax.barh(y + h / 2, sgd_step, color=ORANGE, height=h,
            label="gradient descent, rate 0.005")
    ax.axvline(lr_ada, color=GREY, ls="--", lw=1.3)
    ax.set_yticks(y); ax.set_yticklabels([])
    ax.set_xlabel("mean step per iteration  |Δlog s| (dimensionless)")
    ax.set_title("(b) what each update rule delivers")
    ax.set_xlim(0, max(ada_step.max(), sgd_step.max()) * 1.20)
    ax.set_ylim(len(labels) - 0.4, -2.4)   # inverted, with headroom on top
    # Everything sits in the empty top-right corner: the first five groups take
    # short steps under both rules, so nothing is covered.
    ax.text(lr_ada, -2.2, " learning rate 0.02", color=GREY,
            fontsize=11, va="center", ha="left")
    ax.legend(loc="upper right", frameon=False, fontsize=11,
              bbox_to_anchor=(1.0, 0.93))
    ax.annotate(f"spread {ada_step.max() / ada_step.min():.2f}×"
                f"  against  {sgd_step.max() / sgd_step.min():.2f}×",
                xy=(0.985, 0.70), xycoords="axes fraction", ha="right",
                fontsize=11.5, color=INK)

    fig.tight_layout()
    fig.savefig(FIG / "V1_update_rule.png", bbox_inches="tight")
    plt.close(fig)
    print("V1_update_rule.png  "
          f"adagrad grad spread {ada_grad.max() / ada_grad.min():.2f}x, "
          f"step spread {ada_step.max() / ada_step.min():.2f}x; "
          f"sgd step spread {sgd_step.max() / sgd_step.min():.2f}x "
          f"({len(read_gradients('phase23-dimer-split_5to9p-50iter-sgd'))} iterations)")


# ------------------------------------------------------------------ figure V2
def fig_condensation():
    systems = json.loads(SERIES_JSON.read_text())["systems"]
    wanted = [
        ("phase13f", "optimized Martini 3 (phase13f)", ORANGE, "-", 2.0),
        ("m21E", "Martini 2.1-E", BLUE, "-", 2.0),
        ("m21C", "Martini 2.1-C", BLUE, "--", 1.6),
        ("sc4sc4", "Martini 3 bead swap SC4/SC4-Q4", INK, "--", 1.4),
        ("stock", "stock Martini 3", INK, "-", 1.4),
    ]
    fig, ax = plt.subplots(figsize=(8.4, 5.0))
    for name, label, colour, style, width in wanted:
        data = systems[name]
        t = np.array(data["series"]["time_ns"])
        f = np.array(data["series"]["largest_cluster_fraction"])
        ax.plot(t, f, color=colour, ls=style, lw=width, label=label)
        if data["t25_ns"] is not None:
            ax.plot([data["t25_ns"]], [0.25], "o", color=colour, ms=5.5,
                    mec="white", mew=0.8, zorder=5)

    ax.axhline(0.25, color=GREY, ls=":", lw=1.1)
    ax.text(1150, 0.215, "a quarter of the box in one cluster",
            color=GREY, fontsize=9, ha="right", va="top")
    ax.set_xscale("log")
    ax.set_xlim(1.0, 1300)
    ax.set_ylim(0, 1.04)
    ax.set_xlabel("simulation time t (ns, logarithmic)")
    ax.set_ylabel("largest connected cluster (fraction of the 800 molecules)")
    ax.set_title("Condensation from a dispersed start, one box and one concentration")
    ax.legend(loc="upper left", frameon=True, framealpha=0.92,
              edgecolor="none", fontsize=9)
    fig.tight_layout()
    fig.savefig(FIG / "V2_condensation.png", bbox_inches="tight")
    plt.close(fig)
    print("V2_condensation.png  written")


# ------------------------------------------------------------------ figure V3
def fig_water_water():
    nine = read_summary("phase13e-dimer-split_5to9p-50iter")
    ten = read_summary("phase21-dimer-split_5to10p-50iter")
    grads_ten = read_gradients("phase21-dimer-split_5to10p-50iter")

    fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.4))

    ax = axes[0]
    nine_loss = np.array([float(r["loss"]) for r in nine])
    ten_loss = np.array([float(r["loss"]) for r in ten])
    ax.plot([int(r["iteration"]) for r in nine], nine_loss,
            color=BLUE, lw=1.8, label="nine groups (phase13e)")
    ax.plot([int(r["iteration"]) for r in ten], ten_loss,
            color=ORANGE, lw=1.8, label="ten groups, water added (phase21)")
    ax.axhline(nine_loss[-10:].mean(), color=BLUE, ls=":", lw=1.1)
    ax.axhline(ten_loss[-10:].mean(), color=ORANGE, ls=":", lw=1.1)
    ax.set_yscale("log")
    ax.set_yticks([0.3, 0.5, 1.0, 2.0, 3.0])
    ax.set_yticklabels(["0.3", "0.5", "1.0", "2.0", "3.0"])
    ax.minorticks_off()
    ax.set_xlabel("optimizer iteration")
    ax.set_ylabel("total loss (dimensionless, logarithmic)")
    ax.set_title("(a) ten groups, the same loss as nine")
    ax.legend(loc="upper right", frameon=False, fontsize=9)
    ax.set_xlim(-2, 60)
    ax.text(51, nine_loss[-10:].mean(), f"  {nine_loss[-10:].mean():.3f}",
            color=BLUE, fontsize=11, va="top")
    ax.text(51, ten_loss[-10:].mean(), f"  {ten_loss[-10:].mean():.3f}",
            color=ORANGE, fontsize=11, va="bottom")
    ax.set_xticks([0, 10, 20, 30, 40, 50])

    ax = axes[1]
    it = np.arange(len(grads_ten))
    others = np.median(np.abs(grads_ten[:, :9]), axis=1)
    ax.plot(it, np.abs(grads_ten[:, 9]), color=ORANGE, lw=1.7,
            label="water ↔ water")
    ax.plot(it, others, color=BLUE, lw=1.7,
            label="median of the other nine groups")
    ax.set_yscale("log")
    ax.set_xlabel("optimizer iteration")
    ax.set_ylabel("gradient magnitude  |∂L/∂log s| (dimensionless)")
    ax.set_title("(b) water↔water's gradient never settles")
    ax.legend(loc="upper right", frameon=False, fontsize=9)

    fig.tight_layout()
    fig.savefig(FIG / "V3_water_water.png", bbox_inches="tight")
    plt.close(fig)
    tail = slice(20, None)
    print("V3_water_water.png  water-water |gradient| over iterations 20+: "
          f"{np.abs(grads_ten[tail, 9]).min():.2f} to "
          f"{np.abs(grads_ten[tail, 9]).max():.2f}; "
          f"other nine median {np.median(others[tail]):.3f}")


if __name__ == "__main__":
    fig_update_rule()
    fig_condensation()
    fig_water_water()
