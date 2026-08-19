#!/usr/bin/env python3
"""Figures that exist only for the seminar deck (make_slides_v2.py).

Two of them answer questions the earlier figures could not:
  S1  the equilibration question, old setup vs new setup, in one picture
  S2  the reproducibility experiment -- 2 vs 3 trainable parameters, two starts each
  S3  where the whole thing sits: one measurement, four stages
Run from anywhere; paths are resolved from this file.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
FIG = HERE / "figures"
FIG.mkdir(exist_ok=True)
OUT = REPO / "FF_self_assembly_PMF" / "output"
WEEK = REPO / "equilibrium_measurements_2026_08"

BAD, GOOD, BLUE, ORANGE = "#c1443c", "#2a9d5c", "#1b6ca8", "#e08b2a"
plt.rcParams.update({"font.size": 10.5, "axes.titlesize": 12, "axes.labelsize": 11,
                     "figure.dpi": 160, "savefig.dpi": 160})


def _lastcol(path, pat):
    vals = []
    for line in Path(path).read_text().splitlines():
        if pat in line:
            try:
                vals.append(float(line.split(":")[-1].strip()))
            except ValueError:
                pass
    return np.array(vals)


# ------------------------------------------------------------------ S1
def fig_equilibration():
    """The single most-asked question: is the reference simulation equilibrated?"""
    corr = json.load(open(OUT / "phase5-dimer-estimator-check-stockM3" /
                          "analysis" / "phase5c_correlation_check.json"))
    drift = json.load(open(OUT / "phase5-dimer-estimator-check-stockM3" /
                           "analysis" / "phase5c_drift_check.json"))
    hyst = json.load(open(OUT / "phase5c-dimer-equilibration-reverse" /
                          "analysis" / "phase5c_hysteresis_check.json"))

    fig = plt.figure(figsize=(13.0, 6.9))
    gs = fig.add_gridspec(2, 3, hspace=0.42, wspace=0.30)

    # (a) the old setup: how many correlation times fit in one run
    ax = fig.add_subplot(gs[0, 0])
    ax.bar([0], [0.4], 0.5, color=BAD, edgecolor="0.25", lw=0.8)
    ax.bar([1], [np.mean([w["run_length_over_tau"] for w in corr["windows"]])], 0.5,
           color=GOOD, edgecolor="0.25", lw=0.8)
    ax.set_yscale("log"); ax.set_ylim(0.1, 5000)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["OLD\n1200 molecules,\nself-assembly",
                        "NEW\n2 molecules,\none window"], fontsize=9)
    ax.axhline(1, color="0.4", ls="--", lw=1.2)
    ax.text(1.42, 1.25, "one correlation time", fontsize=8, color="0.35", ha="right")
    ax.text(0, 0.55, "< 1", ha="center", fontsize=13, fontweight="bold", color=BAD)
    ax.text(0.02, 0.03, "old value inferred,\nnot measured", transform=ax.transAxes,
            fontsize=7.4, color="0.45", va="bottom")
    ax.text(1, 1250, "891", ha="center", fontsize=13, fontweight="bold", color=GOOD)
    ax.set_ylabel("run length  /  correlation time")
    ax.set_title("(a) How many times over does the\nsimulation forget where it started?")
    ax.grid(alpha=0.25, axis="y")

    # (b) the old evidence: SASA still falling -- REAL measured series
    ax = fig.add_subplot(gs[0, 1])
    ap = json.load(open(WEEK / "01_optimizer_diagnostics" / "t0_ap_numerator.json"))
    ser = ap["series"]
    xs = (np.arange(len(ser)) + 1) * 0.075        # 75 ns of new sampling per resample
    ys = np.array([s["tail_mean_sasa"] for s in ser])
    ax.plot(xs, ys, "o-", color=BAD, ms=3.8, lw=1.6)
    ax.annotate("still falling\nwhen we stopped", xy=(xs[-1], ys[-1]),
                xytext=(1.35, 150), fontsize=9, color=BAD, ha="center",
                arrowprops=dict(arrowstyle="->", color=BAD, lw=1.3))
    ax.set_xlabel("accumulated simulation  (microseconds)")
    ax.set_ylabel("exposed peptide surface  (nm$^2$)")
    ax.set_title("(b) OLD setup: the thing being\nmeasured never settled")
    ax.grid(alpha=0.25)
    ax.text(0.97, 0.93, f"{ys[0]:.0f} $\\rightarrow$ {ys[-1]:.0f} nm$^2$",
            transform=ax.transAxes, fontsize=10, color=BAD, ha="right", fontweight="bold")

    # (c) within-window drift z-scores
    ax = fig.add_subplot(gs[0, 2])
    z = np.array([abs(w["trend_z_score"]) for w in drift["windows"]])
    r0 = np.array([w["r0_nm"] for w in drift["windows"]])
    ax.bar(r0, z, 0.04, color=GOOD, edgecolor="0.25", lw=0.5)
    ax.axhline(3, color=BAD, ls="--", lw=1.4)
    ax.text(1.78, 3.12, "fail line", fontsize=8.5, color=BAD, ha="right")
    ax.set_xlabel("window position  (nm)")
    ax.set_ylabel("drift, in standard errors")
    ax.set_title(f"(c) NEW: is any window still drifting?\nworst = {drift['max_abs_z']:.2f}, all pass")
    ax.set_ylim(0, 3.6); ax.grid(alpha=0.25, axis="y")

    # (d) forward vs reverse -- the check that can fail
    ax = fig.add_subplot(gs[1, :2])
    g = np.array(hyst["grid_nm"]); wf = np.array(hyst["w_forward_kJ"]); wr = np.array(hyst["w_reverse_kJ"])
    ax.plot(g, wf, "o-", color=BLUE, lw=2.0, ms=4, label="started compressed, pulled apart")
    ax.plot(g, wr, "s--", color=ORANGE, lw=2.0, ms=4, label="started apart, pushed together")
    ax.axhline(0, color="0.8", lw=0.8)
    ax.fill_between(g, wf - 1.0, wf + 1.0, color=BLUE, alpha=0.10, lw=0,
                    label="tolerance, $\\pm$1 kJ/mol")
    ax.set_xlabel("distance between the two molecules  (nm)")
    ax.set_ylabel("free energy  (kJ/mol)")
    ax.set_title("(d) The check that CAN fail: the same measurement, two opposite starting states")
    ax.legend(fontsize=9, loc="upper right"); ax.grid(alpha=0.25)
    ax.annotate("the one point that misses,\nby 6 %", xy=(0.45, wf[0]), xytext=(0.70, 4.6),
                fontsize=9, color=BAD, arrowprops=dict(arrowstyle="->", color=BAD, lw=1.3))
    ax.set_ylim(-2.2, 6.6)

    # (e) where the disagreement sits
    ax = fig.add_subplot(gs[1, 2])
    d = np.abs(np.array(hyst["delta_kJ"]))
    ax.bar(g, d, 0.04, color=[BAD if v > 1.0 else GOOD for v in d], edgecolor="0.25", lw=0.5)
    ax.axhline(1.0, color=BAD, ls="--", lw=1.4)
    ax.set_xlabel("distance  (nm)")
    ax.set_ylabel("difference between the two  (kJ/mol)")
    ax.set_title("(e) ...and it is all in the steep\nrepulsive wall, not in the well")
    ax.grid(alpha=0.25, axis="y")
    ax.axvspan(0.44, 0.76, color=BAD, alpha=0.07, zorder=0)
    ax.set_ylim(0, 1.45)
    ax.text(0.60, 1.33, "wall", ha="center", fontsize=9.5, color=BAD)
    ax.text(1.12, 1.33, "well + plateau", ha="center", fontsize=9.5, color=GOOD)

    fig.suptitle("Is the reference simulation at equilibrium?  The old setup could not answer it. "
                 "The new one can — and one check does not fully pass.", fontsize=12.5)
    fig.tight_layout(rect=[0, 0, 1, 0.945])
    fig.savefig(FIG / "S1_equilibration_answer.png"); plt.close(fig)


# ------------------------------------------------------------------ S2
def fig_reproducibility():
    """2 vs 3 trainable parameters, each started from two different points."""
    runs = {
        "A": ("phase6-dimer-2p-200iter", "2 parameters, start 1", GOOD),
        "B": ("phase6b-dimer-2p-200iter-2ndstart", "2 parameters, start 2", "#8fd3ab"),
        "C": ("phase6b-dimer-3p-oldgroups-200iter", "3 parameters (old space), start 1", ORANGE),
    }
    NAMES = ("aromatic_aromatic", "aromatic_backbone", "aromatic_water", "backbone_water")

    def read_traj(d):
        txt = (OUT / d / "log" / "group_scales.txt").read_text()
        out = []
        for blk in txt.strip().split("Iteration")[1:]:
            vals = {}
            for name in NAMES:
                for line in blk.splitlines():
                    if f"'{name}'" in line:
                        vals[name] = float(line.split(":")[1].strip().rstrip(",").rstrip("}"))
            if len(vals) == 4:
                out.append(vals)
        return out

    traj = {k: read_traj(v[0]) for k, v in runs.items()}
    land = {k: v[-1] for k, v in traj.items()}

    fig, axes = plt.subplots(1, 2, figsize=(12.4, 4.9), gridspec_kw={"width_ratios": [1.15, 1]})

    ax = axes[0]
    for k in ("B", "A"):
        tr = traj[k]
        ax.plot([s["aromatic_aromatic"] for s in tr], [s["aromatic_backbone"] for s in tr],
                "-", color=runs[k][2], lw=1.5, alpha=0.85,
                zorder=2 if k == "B" else 3)
    for k in ("A", "B"):
        v = land[k]
        ax.plot([v["aromatic_aromatic"]], [v["aromatic_backbone"]], "o", ms=15,
                color=runs[k][2], mec="0.2", mew=1.2, zorder=4,
                label=f"{runs[k][1]}  ({v['aromatic_aromatic']:.3f}, {v['aromatic_backbone']:.3f})")
    a, b = land["A"], land["B"]
    ax.plot([a["aromatic_aromatic"], b["aromatic_aromatic"]],
            [a["aromatic_backbone"], b["aromatic_backbone"]], "-", color="0.35", lw=1.6, zorder=3)
    dist = np.hypot(a["aromatic_aromatic"] - b["aromatic_aromatic"],
                    a["aromatic_backbone"] - b["aromatic_backbone"])
    ax.plot([1.00, 1.15], [1.00, 1.15], "k*", ms=13, zorder=4)
    ax.annotate("the two starting\npoints", xy=(1.03, 1.03), xytext=(0.94, 1.14),
                fontsize=9.5, color="0.3", ha="center",
                arrowprops=dict(arrowstyle="->", color="0.4", lw=1.2))
    ax.text(0.985, 0.965, "the paths show all 200 rounds",
            transform=ax.transAxes, ha="right", va="top", fontsize=9, color="0.4")
    ax.plot([1.000], [1.393], "P", ms=13, color=BLUE, zorder=4)
    ax.annotate("published tube-forming set", xy=(1.000, 1.393), xytext=(0.94, 1.50),
                fontsize=9.5, color=BLUE, arrowprops=dict(arrowstyle="->", color=BLUE, lw=1.2))
    ax.set_xlabel("ring-to-ring strength"); ax.set_ylabel("ring-to-backbone strength")
    ax.set_title(f"Two parameters, two starting points:\nthey land {dist:.3f} apart "
                 f"({dist / 0.9 * 100:.1f} % of the allowed range)")
    ax.legend(fontsize=9, loc="lower right"); ax.grid(alpha=0.25)
    ax.set_xlim(0.90, 1.58); ax.set_ylim(0.92, 1.62)

    ax = axes[1]
    names = ["ring\nto ring", "ring to\nbackbone", "ring to\nwater", "backbone\nto water"]
    keys = ["aromatic_aromatic", "aromatic_backbone", "aromatic_water", "backbone_water"]
    x = np.arange(4); w = 0.26
    for i, k in enumerate(("A", "B", "C")):
        v = [land[k][kk] for kk in keys]
        ax.bar(x + (i - 1) * w, v, w, color=runs[k][2], edgecolor="0.25", lw=0.7,
               label=runs[k][1])
    ax.axhline(1.0, color="0.4", ls=":", lw=1.2)
    ax.plot([0, 1], [1.000, 1.393], "P", ms=11, color=BLUE, zorder=5,
            label="published tube-forming set")
    ax.set_xticks(x); ax.set_xticklabels(names, fontsize=9)
    ax.set_ylabel("interaction-strength multiplier")
    ax.set_title("Where each run ended up\n(frozen groups sit exactly at 1.0)")
    ax.legend(fontsize=8.2, loc="upper right"); ax.grid(alpha=0.25, axis="y")
    ax.set_ylim(0, 1.75)

    fig.suptitle("Did the measurement decide the answer, or did the starting guess?", fontsize=12.5)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(FIG / "S2_reproducibility.png"); plt.close(fig)


# ------------------------------------------------------------------ S3
def fig_where_we_are():
    fig, ax = plt.subplots(figsize=(12.6, 3.6))
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    steps = [
        ("STEP 1\nDONE", "Two molecules\nGet the pair free energy right", GOOD, True),
        ("STEP 2\nnext", "Many molecules\nCost of pulling one off an 80-mer", BLUE, False),
        ("STEP 3", "Check\n800 molecules: do tubes appear?", ORANGE, False),
        ("STEP 4", "Generalise\nother peptides", "#7a7a7a", False),
    ]
    w = 0.215
    for i, (tag, txt, col, done) in enumerate(steps):
        x = 0.02 + i * (w + 0.035)
        ax.add_patch(FancyBboxPatch((x, 0.24), w, 0.46,
                                    boxstyle="round,pad=0.012,rounding_size=0.02",
                                    fc="#eaf6ee" if done else "white", ec=col, lw=2.4, zorder=2))
        ax.text(x + w / 2, 0.47, txt, ha="center", va="center", fontsize=10.5, zorder=3,
                linespacing=1.4)
        ax.text(x + w / 2, 0.78, tag, ha="center", fontsize=11.5, fontweight="bold", color=col)
        if i < 3:
            ax.add_patch(FancyArrowPatch((x + w + 0.004, 0.47), (x + w + 0.031, 0.47),
                                         arrowstyle="-|>", mutation_scale=15, lw=1.8, color="0.4"))
    ax.text(0.5, 0.09,
            "Each step is checked before the next one starts.  Step 1 cost about 25 hours of "
            "processor time in total.",
            ha="center", fontsize=10, color="0.3")
    fig.tight_layout(); fig.savefig(FIG / "S3_roadmap.png"); plt.close(fig)


if __name__ == "__main__":
    for f in (fig_equilibration, fig_reproducibility, fig_where_we_are):
        f(); print("  ok:", f.__name__)
    print("figures in", FIG)
