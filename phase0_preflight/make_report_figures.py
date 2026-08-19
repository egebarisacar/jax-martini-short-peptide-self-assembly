#!/usr/bin/env python3
"""Every figure in report_dimer_pmf.pdf, generated from one source so they cannot
drift apart from the numbers.  Run from this directory."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle, Rectangle

HERE = Path(__file__).resolve().parent
FIG = HERE / "figures"
FIG.mkdir(exist_ok=True)
WEEK = HERE.parent / "equilibrium_measurements_2026_08"

BAD = "#c1443c"      # the old way / the problem
GOOD = "#2a9d5c"     # the new way / the fix
BLUE = "#1b6ca8"     # the target
ORANGE = "#e08b2a"
GREY = "#7a7a7a"

plt.rcParams.update({"font.size": 10, "axes.titlesize": 11.5, "axes.labelsize": 10.5,
                     "figure.dpi": 160, "savefig.dpi": 160})


def box(ax, xy, w, h, text, fc="white", ec="0.3", fs=9, lw=1.4, bold=False):
    ax.add_patch(FancyBboxPatch(xy, w, h, boxstyle="round,pad=0.012,rounding_size=0.02",
                                fc=fc, ec=ec, lw=lw, zorder=2))
    ax.text(xy[0] + w / 2, xy[1] + h / 2, text, ha="center", va="center", fontsize=fs,
            zorder=3, fontweight="bold" if bold else "normal", linespacing=1.35)


def arrow(ax, p0, p1, color="0.35", lw=1.6, style="-|>", rad=0.0):
    ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle=style, mutation_scale=13,
                                 lw=lw, color=color, zorder=1,
                                 connectionstyle=f"arc3,rad={rad}"))


def clean(ax):
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")


# --------------------------------------------------------------------- F1 + F2
def fig_old_loop():
    fig, ax = plt.subplots(figsize=(9.6, 5.4)); clean(ax)
    ax.set_title("How the current forks work — and the three places it breaks", pad=12)
    box(ax, (0.03, 0.62), 0.24, 0.20,
        "1. GROMACS runs ONE big box\n1200 FF molecules in water\n1.25 microseconds", fc="#eef3f8")
    box(ax, (0.31, 0.62), 0.24, 0.20,
        "2. Hope they clump together\nby the time we stop watching", fc="#fdecea", ec=BAD)
    box(ax, (0.59, 0.62), 0.24, 0.20,
        "3. Measure how much peptide\nsurface is hidden from water\n(one number: AP)", fc="#fdecea", ec=BAD)
    box(ax, (0.59, 0.30), 0.24, 0.20,
        "4. Loss = (AP - 3.55)$^2$\nOne number, three parameters", fc="#fdecea", ec=BAD)
    box(ax, (0.31, 0.30), 0.24, 0.20,
        "5. Reweight the frozen frames\nunder new epsilons, take the\ngradient, step", fc="#eef3f8")
    box(ax, (0.03, 0.30), 0.24, 0.20,
        "6. Every few steps: re-run\nthe big box\n(12 to 86 HOURS)", fc="#fdecea", ec=BAD)
    for p0, p1 in [((0.27, 0.72), (0.31, 0.72)), ((0.55, 0.72), (0.59, 0.72)),
                   ((0.71, 0.62), (0.71, 0.50)), ((0.59, 0.40), (0.55, 0.40)),
                   ((0.31, 0.40), (0.27, 0.40))]:
        arrow(ax, p0, p1)
    arrow(ax, (0.15, 0.50), (0.15, 0.62), rad=0.0)
    notes = [
        (0.43, 0.90, "PROBLEM 1  the clumping never finishes.\n"
                     "Measured: exposed surface fell 190 to 77 nm$^2$ over 2.1 microseconds\n"
                     "and was still falling at the end."),
        (0.86, 0.16, "PROBLEM 2  one number cannot pin\ndown three parameters.\n"
                     "Two of them moved in lockstep\n(0.885 and 0.887)."),
        (0.15, 0.16, "PROBLEM 3  each new round\nstarts where the last one\nended, so early clumps\nsurvive into later rounds."),
    ]
    for x, y, t in notes:
        ax.text(x, y, t, ha="center", va="center", fontsize=8.4, color=BAD,
                bbox=dict(boxstyle="round,pad=0.4", fc="#fff6f5", ec=BAD, lw=0.9))
    fig.tight_layout(); fig.savefig(FIG / "F1_old_loop.png"); plt.close(fig)


def fig_new_loop(with_notes=True, out="F2_new_loop.png"):
    """with_notes=False drops the three green FIX callouts.

    The plain variant is what the 11.08 merged deck uses on its "The new loop"
    slide -- the three fixes are spoken there rather than printed."""
    fig, ax = plt.subplots(figsize=(9.6, 5.4)); clean(ax)
    ax.set_title("How the new fork works — same optimizer, different measurement", pad=12)
    box(ax, (0.03, 0.62), 0.24, 0.20,
        "1. GROMACS runs 31 TINY boxes\n2 FF molecules each,\na spring holding them apart", fc="#eaf6ee", ec=GOOD)
    box(ax, (0.31, 0.62), 0.24, 0.20,
        "2. Nothing has to happen.\nThe spring holds them there.\n20 nanoseconds each", fc="#eaf6ee", ec=GOOD)
    box(ax, (0.59, 0.62), 0.24, 0.20,
        "3. Build the free-energy CURVE\nfrom how hard each\nspring had to pull", fc="#eaf6ee", ec=GOOD)
    box(ax, (0.59, 0.30), 0.24, 0.20,
        "4. Loss = difference from the\nMartini 2.1-E curve,\nat 21 points", fc="#eaf6ee", ec=GOOD)
    box(ax, (0.31, 0.30), 0.24, 0.20,
        "5. Reweight the frozen frames\nunder new epsilons, take the\ngradient, step\n(UNCHANGED)", fc="#eef3f8")
    box(ax, (0.03, 0.30), 0.24, 0.20,
        "6. Re-run the 31 windows\nfrom the SAME frozen\nstarting structures\n(15 to 25 MINUTES)", fc="#eaf6ee", ec=GOOD)
    for p0, p1 in [((0.27, 0.72), (0.31, 0.72)), ((0.55, 0.72), (0.59, 0.72)),
                   ((0.71, 0.62), (0.71, 0.50)), ((0.59, 0.40), (0.55, 0.40)),
                   ((0.31, 0.40), (0.27, 0.40))]:
        arrow(ax, p0, p1, color=GOOD)
    arrow(ax, (0.15, 0.50), (0.15, 0.62), color=GOOD)
    notes = [
        (0.43, 0.90, "FIX 1  the answer is an equilibrium property by construction.\n"
                     "There is no slow event to wait for."),
        (0.86, 0.16, "FIX 2  a 21-point curve carries\nfar more information than one\nnumber -- though still only\nenough for two parameters."),
        (0.15, 0.16, "FIX 3  every round starts from\nthe same structures, so every\nround asks the same question."),
    ]
    if with_notes:
        for x, y, t in notes:
            ax.text(x, y, t, ha="center", va="center", fontsize=8.4, color=GOOD,
                    bbox=dict(boxstyle="round,pad=0.4", fc="#f2fbf5", ec=GOOD, lw=0.9))
    fig.tight_layout(); fig.savefig(FIG / out); plt.close(fig)


# ------------------------------------------------------------------------- F3
def fig_umbrella_concept():
    fig = plt.figure(figsize=(9.6, 4.6))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.05, 1.0], wspace=0.28)
    ax = fig.add_subplot(gs[0]); clean(ax)
    ax.set_title("What one 'window' is", pad=10)
    ys = [0.80, 0.58, 0.36, 0.14]
    seps = [0.10, 0.20, 0.32, 0.46]
    for y, s, lab in zip(ys, seps, ["window at 0.45 nm", "window at 0.65 nm",
                                    "window at 0.95 nm", "window at 1.35 nm"]):
        x0 = 0.36
        ax.add_patch(Circle((x0, y), 0.032, fc="#4a7ec4", ec="0.25", zorder=3))
        ax.add_patch(Circle((x0 + s, y), 0.032, fc="#4a7ec4", ec="0.25", zorder=3))
        xs = np.linspace(x0 + 0.032, x0 + s - 0.032, 200)
        ax.plot(xs, y + 0.020 * np.sin(np.linspace(0, 9 * np.pi, 200)), color=BAD, lw=1.4, zorder=2)
        ax.text(0.31, y, lab, ha="right", va="center", fontsize=8.6)
        ax.text(x0 + s / 2, y - 0.070, "spring", ha="center", fontsize=7.5, color=BAD)
    ax.text(0.5, 0.985, "two FF molecules, a spring between them,\n"
                        "one short simulation per chosen distance",
            ha="center", va="top", fontsize=8.6, color="0.3")
    ax2 = fig.add_subplot(gs[1])
    z = np.load(WEEK / "03_dimer_free_energy/pmf_results/pmf_m21E.npz")
    r, w = z["r"], z["w_jac"]
    m = (r >= 0.40) & (r <= 1.70)
    r, w = r[m], w[m]
    for c in np.arange(0.50, 1.46, 0.15):
        i = int(np.argmin(np.abs(r - c)))
        j = min(max(i, 3), len(r) - 4)
        slope = (w[j + 3] - w[j - 3]) / (r[j + 3] - r[j - 3])
        dx = 0.05
        ax2.plot([r[i] - dx, r[i] + dx], [w[i] - slope * dx, w[i] + slope * dx],
                 color=BAD, lw=2.6, solid_capstyle="round", zorder=3)
        ax2.plot([r[i]], [w[i]], "o", ms=4.5, color=BAD, zorder=4,
                 mec="white", mew=0.8)
    ax2.plot(r, w, color=BLUE, lw=2.0, zorder=2, alpha=0.9)
    ax2.set_ylim(-9.5, 1.5)
    ax2.set_title("Each window measures the SLOPE at one point (red).\n"
                  "Stitch the slopes together and you have the curve.")
    ax2.set_xlabel("distance between the two molecules  (nm)")
    ax2.set_ylabel("free energy  (kJ/mol)")
    ax2.axhline(0, color="0.75", lw=0.8); ax2.grid(alpha=0.25); ax2.set_ylim(-9, 9)
    fig.tight_layout(); fig.savefig(FIG / "F3_umbrella_concept.png"); plt.close(fig)


# ------------------------------------------------------------------------- F4
def fig_molecule_groups():
    fig = plt.figure(figsize=(11.0, 4.9))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.0, 1.15], wspace=0.05)
    ax = fig.add_subplot(gs[0]); clean(ax)
    ax.set_title("One FF molecule = 8 beads", pad=8, fontsize=11)

    def draw_mol(cx, cy):
        bb = [(cx, cy), (cx + 0.22, cy)]
        sc = [(cx - 0.03, cy + 0.20), (cx - 0.10, cy + 0.34), (cx + 0.05, cy + 0.34),
              (cx + 0.19, cy + 0.20), (cx + 0.12, cy + 0.34), (cx + 0.27, cy + 0.34)]
        for p in bb:
            ax.plot([p[0], p[0] - 0.03], [p[1], p[1] + 0.20], color="0.45", lw=1.2, zorder=3)
        ax.plot([bb[0][0], bb[1][0]], [bb[0][1], bb[1][1]], color="0.45", lw=1.8, zorder=3)
        for p in sc:
            ax.add_patch(Circle(p, 0.045, fc="#5b9bd5", ec="0.2", zorder=4))
            ax.text(p[0], p[1], "SC", ha="center", va="center", fontsize=6.5,
                    color="white", zorder=5)
        for p in bb:
            ax.add_patch(Circle(p, 0.052, fc="#d95f5f", ec="0.2", zorder=4))
            ax.text(p[0], p[1], "BB", ha="center", va="center", fontsize=6.5,
                    color="white", zorder=5)
        return bb, sc

    draw_mol(0.16, 0.24)
    draw_mol(0.16, 0.24)
    ax.text(0.5, 0.86, "BB  =  backbone bead, type Q5, carries a charge\n"
                       "SC  =  side-chain beads, the phenyl ring, types SC4 / TC5",
            ha="center", va="top", fontsize=9)
    ax.text(0.5, 0.10, "Two of these molecules can touch each other\n"
                       "in exactly three ways  -->",
            ha="center", va="center", fontsize=9.5, color="0.3")

    ax = fig.add_subplot(gs[1]); clean(ax)
    ax.set_title("The five interaction families, and which ones the optimizer can change",
                 pad=8, fontsize=11)
    rows = [("ring  <->  ring", "aromatic_aromatic", "yes", GOOD, "1.000"),
            ("ring  <->  backbone", "aromatic_backbone", "NO", BAD, "1.393"),
            ("backbone <-> backbone", "-- none --", "no", GREY, "not needed"),
            ("ring  <->  water", "aromatic_water", "yes", GOOD, "1.000 / 0.824"),
            ("backbone <-> water", "backbone_water", "yes", GOOD, "0.897")]
    xa, xb, xc, xd = 0.02, 0.36, 0.68, 0.99
    y = 0.90
    ax.text(xa, y, "what touches what", fontsize=9, fontweight="bold")
    ax.text(xb, y, "name in the code", fontsize=9, fontweight="bold")
    ax.text(xc, y, "trainable?", fontsize=9, fontweight="bold", ha="center")
    ax.text(xd, y, "needs to be", fontsize=9, fontweight="bold", ha="right")
    ax.plot([xa, xd], [y - 0.055, y - 0.055], color="0.5", lw=1.0)
    y -= 0.135
    for lab, grp, tr, col, mult in rows:
        if col == BAD:
            ax.add_patch(Rectangle((xa - 0.012, y - 0.038), xd - xa + 0.024, 0.078,
                                   fc="#fdecea", ec=BAD, lw=1.0, zorder=0))
        ax.text(xa, y, lab, fontsize=9, va="center")
        ax.text(xb, y, grp, fontsize=8.4, va="center", family="monospace")
        ax.text(xc, y, tr, fontsize=9, va="center", ha="center", color=col,
                fontweight="bold" if col == BAD else "normal")
        ax.text(xd, y, mult, fontsize=8.8, va="center", ha="right",
                color=BAD if col == BAD else "0.25",
                fontweight="bold" if col == BAD else "normal")
        y -= 0.105
    ax.text(xa, y - 0.02,
            "The single biggest change the published tube-forming\n"
            "parameter set needs is ring <-> backbone, x 1.393.\n"
            "That family has no group in the code, so the optimizer\n"
            "cannot touch it. Meanwhile it has been raising\n"
            "ring <-> ring, which should stay at 1.000.",
            fontsize=8.6, va="top",
            bbox=dict(boxstyle="round,pad=0.45", fc="#fff6f5", ec=BAD, lw=1.0))
    fig.tight_layout(); fig.savefig(FIG / "F4_molecule_groups.png"); plt.close(fig)


# ------------------------------------------------------------------------- F5
def fig_estimator_check():
    S = json.load(open(HERE / "preflight_pmf_sensitivity.json"))
    g = np.array(S["grid"]); ui = np.array(S["w_stock_m3"]); wham = np.array(S["wham_m3"])
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.0), gridspec_kw={"width_ratios": [1.35, 1]})
    ax = axes[0]
    ax.plot(g, wham, lw=3.4, color="0.65", label="gmx wham  (the campaign's own analysis)")
    ax.plot(g, ui, lw=1.7, color=GOOD, ls="--", label="umbrella integration  (what the new fork will use)")
    ax.set_xlim(0.40, 1.60); ax.set_ylim(-2, 8)
    ax.set_xlabel("distance  (nm)"); ax.set_ylabel("free energy  (kJ/mol)")
    ax.set_title("The differentiable method reproduces the standard one\n(stock Martini 3, same 39 windows)")
    ax.legend(fontsize=8.4); ax.grid(alpha=0.25); ax.axhline(0, color="0.8", lw=0.8)
    ax = axes[1]
    band = (g >= 0.40) & (g <= 1.50)
    ax.plot(g[band], (ui - wham)[band], color=BAD, lw=1.6)
    ax.axhspan(-1, 1, color="0.9", zorder=0)
    ax.text(0.75, 0.82, "the 1 kJ/mol uncertainty\nthe campaign measured", fontsize=8, color="0.35")
    ax.set_xlabel("distance  (nm)"); ax.set_ylabel("difference  (kJ/mol)")
    ax.set_title("difference\nrms 0.22, worst 0.52 kJ/mol")
    ax.grid(alpha=0.25); ax.set_ylim(-1.2, 1.2)
    fig.tight_layout(); fig.savefig(FIG / "F5_estimator_check.png"); plt.close(fig)


# ------------------------------------------------------------------------- F6
def fig_sensitivity():
    S = json.load(open(HERE / "preflight_pmf_sensitivity.json"))
    rows = S["sensitivity"]
    groups = ["aromatic_aromatic", "aromatic_backbone", "aromatic_water", "backbone_water"]
    lab = ["ring\nto ring", "ring to\nbackbone", "ring to\nwater", "backbone\nto water"]
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.2))
    ax = axes[0]
    x = np.arange(4); wdt = 0.36
    for j, step in enumerate((0.10, 0.30)):
        v = [max(r["d_max"] for r in rows if r["group"] == g and abs(r["step"]) == step) for g in groups]
        ax.bar(x + (j - 0.5) * wdt, v, wdt, label=f"{int(step*100)} % change",
               color=[GOOD, BLUE][j], edgecolor="0.3", lw=0.7)
    ax.axhline(1.0, color=BAD, ls="--", lw=1.4,
               label="1 kJ/mol = the measurement uncertainty")
    ax.set_xticks(x); ax.set_xticklabels(lab, fontsize=8.6)
    ax.set_ylabel("how far the curve moves  (kJ/mol)")
    ax.set_title("Every family moves the curve by more\nthan the measurement uncertainty")
    ax.legend(fontsize=8.0, loc="upper left"); ax.grid(alpha=0.25, axis="y")
    ax.set_ylim(0, 16.5)
    ax = axes[1]
    for j, step in enumerate((0.10, 0.30)):
        v = [min(r["min_neff_frac"] for r in rows if r["group"] == g and abs(r["step"]) == step) for g in groups]
        ax.bar(x + (j - 0.5) * wdt, v, wdt, label=f"{int(step*100)} % change",
               color=[GOOD, BLUE][j], edgecolor="0.3", lw=0.7)
    ax.axhline(0.5, color=BAD, ls="--", lw=1.4,
               label="below this line the frames must be re-simulated")
    ax.set_xticks(x); ax.set_xticklabels(lab, fontsize=8.6)
    ax.set_ylabel("fraction of the frames still usable")
    ax.set_title("How far you can step before the frames\nhave to be regenerated")
    ax.set_ylim(0, 1.28); ax.legend(fontsize=8.0, loc="upper right"); ax.grid(alpha=0.25, axis="y")
    fig.tight_layout(); fig.savefig(FIG / "F6_sensitivity.png"); plt.close(fig)


# ------------------------------------------------------------------------- F7
def fig_identifiability():
    I = json.load(open(HERE / "preflight_identifiability.json"))
    C = json.load(open(HERE / "preflight_contacts.json"))
    D = json.load(open(HERE / "preflight_degeneracy_demo.json"))
    g = np.array(I["grid"]); J = np.array(I["J"])
    names = ["ring to ring", "ring to backbone", "ring to water", "backbone to water"]
    cols = [GOOD, "#7b4fa8", BLUE, ORANGE]
    fig, axes = plt.subplots(2, 2, figsize=(11.2, 8.0))

    ax = axes[0, 0]
    for i2 in range(4):
        ax.plot(g, J[:, i2], lw=2.0, color=cols[i2], label=names[i2])
    ax.axhline(0, color="0.8", lw=0.8)
    ax.set_xlabel("distance  (nm)"); ax.set_ylabel("kJ/mol per unit change")
    ax.set_title("(a) How much each family moves the curve\n"
                 "sizes differ, two go up and two go down")
    ax.legend(fontsize=8); ax.grid(alpha=0.25)

    ax = axes[0, 1]
    gg = np.array(D["grid"]); A, B = D["sets"]
    ax.plot(gg, D["w_stock"], lw=2.0, color=BAD, label=f"stock Martini 3   depth {D['depth_stock']:.2f}")
    ax.plot(gg, A["w"], lw=3.6, color=GOOD,
            label=f"ring-ring x{A['mult']:.3f} only        depth {A['depth']:.2f}")
    ax.plot(gg, B["w"], lw=1.8, color="#7b4fa8", ls="--",
            label=f"ring-backbone x{B['mult']:.3f} only  depth {B['depth']:.2f}")
    ax.axvspan(0.45, 1.45, color="0.85", alpha=0.4, zorder=0)
    ax.axhline(0, color="0.8", lw=0.8)
    ax.set_xlim(0.40, 1.7); ax.set_ylim(-3.6, 6)
    ax.set_xlabel("distance  (nm)"); ax.set_ylabel("free energy  (kJ/mol)")
    ax.set_title("(b) THE PROBLEM, shown directly: two DIFFERENT\n"
                 "parameter sets give the SAME curve")
    ax.legend(fontsize=7.8, loc="upper right")
    ax.text(0.50, -3.1, f"green and dashed purple differ by at most\n"
                        f"{D['max_curve_diff']:.2f} kJ/mol -- the tolerance is 1.00",
            fontsize=8.2, color="0.25",
            bbox=dict(boxstyle="round,pad=0.35", fc="white", ec="0.7", lw=0.8))
    ax.grid(alpha=0.25)

    ax = axes[1, 0]
    Sp = np.array(I["singular"]); Sb = np.array(C["S_both"])
    x = np.arange(4); wdt = 0.38
    ax.bar(x - wdt / 2, Sp, wdt, color=BAD, edgecolor="0.3", lw=0.7,
           label="free-energy curve only")
    ax.bar(x + wdt / 2, Sb, wdt, color="0.75", edgecolor="0.3", lw=0.7,
           label="+ contact share (later rejected)")
    ax.set_yscale("log"); ax.axhline(1.0, color="0.4", ls="--", lw=1.2)
    ax.set_xticks(x)
    ax.set_xticklabels(["combination\n1", "combination\n2",
                        "combination\n3", "combination\n4"], fontsize=8.2)
    ax.set_ylabel("how clearly the measurement sees it")
    ax.set_title("(c) How many things can the curve tell us?\n"
                 "84, then 4.6 / 2.7 / 0.6 -- so: about one")
    ax.set_ylim(0.35, 400)
    ax.text(0.02, 0.05, "below the dashed line: invisible to the data",
            transform=ax.transAxes, fontsize=7.8, color="0.35")
    ax.legend(fontsize=7.6, loc="upper right"); ax.grid(alpha=0.25, axis="y")

    ax = axes[1, 1]
    v = [D["f_stock"], A["f"], B["f"]]
    lab = ["stock\nMartini 3", f"ring-ring\nx{A['mult']:.3f}", f"ring-backbone\nx{B['mult']:.3f}"]
    ax.bar(np.arange(3), v, 0.55, color=[BAD, GOOD, "#7b4fa8"], edgecolor="0.3", lw=0.8)
    for i2, vv in enumerate(v):
        ax.text(i2, vv + 0.004, f"{vv:.4f}", ha="center", fontsize=9.5, fontweight="bold")
    ax.annotate("", xy=(1, A["f"] + 0.020), xytext=(2, B["f"] + 0.020),
                arrowprops=dict(arrowstyle="<|-|>", color="0.3", lw=1.6))
    ax.text(1.5, max(v) * 1.13, f"they differ by {D['contact_diff']:.3f}\n"
                                "-- 10x the resolution", ha="center", fontsize=8.6, color="0.25")
    ax.set_xticks(np.arange(3)); ax.set_xticklabels(lab, fontsize=8.6)
    ax.set_ylabel("ring-to-backbone share of the contacts")
    ax.set_title("(d) ...but the SAME two sets are easy to tell\n"
                 "apart on a different measurement")
    ax.set_ylim(0, max(v) * 1.32); ax.grid(alpha=0.25, axis="y")

    fig.tight_layout(); fig.savefig(FIG / "F7_identifiability.png"); plt.close(fig)


# ------------------------------------------------------------------------- F8
def fig_subset_table():
    import itertools
    I = json.load(open(HERE / "preflight_identifiability.json"))
    C = json.load(open(HERE / "preflight_contacts.json"))
    Jpn = np.array(I["J"]) / np.array(I["s_r"])[:, None]
    Jc = (np.array(C["J_contacts"]) / 0.005)[None, :]
    G = ["ring-ring", "ring-backbone", "ring-water", "backbone-water"]
    labs, cp, cb = [], [], []
    for k in (2, 3, 4):
        for combo in itertools.combinations(range(4), k):
            labs.append(" + ".join(G[i] for i in combo))
            S1 = np.linalg.svd(Jpn[:, combo], compute_uv=False)
            S2 = np.linalg.svd(np.vstack([Jpn, Jc])[:, combo], compute_uv=False)
            cp.append(S1[0] / S1[-1]); cb.append(S2[0] / S2[-1])
    order = np.argsort(cb)
    labs = [labs[i] for i in order]; cp = np.array(cp)[order]; cb = np.array(cb)[order]
    y = np.arange(len(labs))
    fig, ax = plt.subplots(figsize=(9.6, 5.6))
    ax.barh(y - 0.2, cp, 0.4, color=BAD, edgecolor="0.3", lw=0.6, label="free-energy curve only")
    ax.barh(y + 0.2, cb, 0.4, color=GOOD, edgecolor="0.3", lw=0.6, label="curve + contact balance")
    ax.axvline(10, color="0.35", ls="--", lw=1.3)
    ax.set_xscale("log"); ax.set_xlim(1.4, 500)
    ax.set_yticks(y); ax.set_yticklabels(labs, fontsize=8.6)
    ax.invert_yaxis()
    ax.text(10, len(labs) - 0.15, "well posed  <--  |  -->  under-determined", ha="center",
            va="top", fontsize=8.6, color="0.3")
    ax.set_ylim(len(labs) - 0.3, -0.7)
    ax.set_xlabel("condition number  (lower is better; 1 is perfect)")
    ax.set_title("Which set of parameters can this measurement actually determine?\n"
                 "Sorted best to worst")
    ax.legend(fontsize=8.6, loc="upper right"); ax.grid(alpha=0.25, axis="x")
    for i, (a, b) in enumerate(zip(cp, cb)):
        ax.text(b * 1.12, i + 0.2, f"{b:.1f}", va="center", fontsize=7.6, color=GOOD)
    fig.tight_layout(); fig.savefig(FIG / "F8_subsets.png"); plt.close(fig)


# ------------------------------------------------------------------------- F9
def fig_tolerance():
    I = json.load(open(HERE / "preflight_identifiability.json"))
    g = np.array(I["grid"]); dEC = np.array(I["dEC"]); err = np.array(I["errE"])
    fig, ax = plt.subplots(figsize=(8.6, 4.2))
    ax.plot(g, dEC, "o-", color=ORANGE, lw=1.6, ms=4, label="difference between Martini 2.1-E and 2.1-C")
    ax.plot(g, err, "s-", color=BLUE, lw=1.6, ms=4, label="statistical error bar of the target")
    ax.axhline(1.0, color=BAD, lw=2.0, label="protocol uncertainty (1.0 kJ/mol) -- always the largest")
    ax.set_xlabel("distance  (nm)"); ax.set_ylabel("kJ/mol")
    ax.set_title("What sets how tightly we should fit?\n"
                 "The Martini 2.1-E vs 2.1-C difference never wins -- so it can be dropped")
    ax.set_ylim(0, 1.35); ax.legend(fontsize=8.6); ax.grid(alpha=0.25)
    fig.tight_layout(); fig.savefig(FIG / "F9_tolerance.png"); plt.close(fig)


# ------------------------------------------------------------------------ F10
def fig_cost():
    fig, ax = plt.subplots(figsize=(8.0, 3.8))
    labels = ["current fork\n(1200 molecules,\none big box)", "new fork\n(31 tiny boxes,\n2 molecules each)"]
    lo, hi = [12 * 60, 15], [86 * 60, 25]
    x = np.arange(2)
    ax.bar(x, hi, 0.5, color=[BAD, GOOD], edgecolor="0.3", lw=0.8)
    ax.bar(x, lo, 0.5, color=["#e08a84", "#8fd3ab"], edgecolor="0.3", lw=0.8)
    ax.set_yscale("log"); ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylabel("minutes to regenerate the reference frames")
    ax.set_title("Cost of one round of simulation")
    for i, (a, b) in enumerate(zip(lo, hi)):
        ax.text(i, b * 1.25, f"{a/60:.0f}-{b/60:.0f} hours" if i == 0 else f"{a:.0f}-{b:.0f} minutes",
                ha="center", fontsize=9.5, fontweight="bold")
    ax.set_ylim(5, 20000); ax.grid(alpha=0.25, axis="y")
    fig.tight_layout(); fig.savefig(FIG / "F10_cost.png"); plt.close(fig)


# ------------------------------------------------------------------------ F11
def fig_campaign_summary():
    """The equilibrium_measurements_2026_08 dimer work, in one panel."""
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.2), gridspec_kw={"width_ratios": [1.3, 1]})
    ax = axes[0]
    for lab, f, col, ls in [("Martini 2.1-E (builds tubes)", "pmf_m21E.npz", BLUE, "-"),
                            ("Martini 2.1-C (builds tubes)", "pmf_m21C.npz", "#6aa9d8", "--"),
                            ("Martini 3 (does not aggregate)", "pmf_m3.npz", BAD, "-")]:
        z = np.load(WEEK / "03_dimer_free_energy/pmf_results" / f)
        r, w, e = z["r"], z["w_jac"], z["err"]
        m = (r >= 0.36) & (r <= 2.15)
        ax.plot(r[m], w[m], color=col, lw=2.1, ls=ls, label=lab)
        ax.fill_between(r[m], (w - e)[m], (w + e)[m], color=col, alpha=0.15, lw=0)
    ax.axhline(0, color="0.8", lw=0.8)
    ax.set_xlabel("distance between the two molecules  (nm)")
    ax.set_ylabel("free energy of association  (kJ/mol)")
    ax.set_title("What the August campaign measured\n39 windows per force field, 150 ns each")
    ax.legend(fontsize=8.4); ax.grid(alpha=0.25); ax.set_xlim(0.35, 2.0)
    ax = axes[1]
    names = ["Martini\n2.1-E", "Martini\n2.1-C", "Martini 3"]
    dep = [7.80, 7.41, 0.55]; err = [0.45, 0.43, 0.44]
    ax.bar(np.arange(3), dep, 0.55, yerr=err, capsize=5,
           color=[BLUE, "#6aa9d8", BAD], edgecolor="0.3", lw=0.8)
    ax.axhline(2.52, color="0.4", ls="--", lw=1.3)
    ax.text(2.42, 2.75, "thermal energy at 303 K", fontsize=8, color="0.35", ha="right")
    ax.set_xticks(np.arange(3)); ax.set_xticklabels(names, fontsize=9)
    ax.set_ylabel("depth of the well  (kJ/mol)")
    ax.set_title("The two Martini 2.1 variants are\nidentical; Martini 3 has no well")
    ax.grid(alpha=0.25, axis="y")
    fig.tight_layout(); fig.savefig(FIG / "F11_campaign.png"); plt.close(fig)


# ------------------------------------------------------------------------ F12
def fig_roadmap():
    fig, ax = plt.subplots(figsize=(9.8, 3.4)); clean(ax)
    ax.set_title("Where this fits: one step at a time", pad=10)
    steps = [("STEP 1\nnow", "Two molecules\nGet the pair free energy right\n(this fork)", GOOD),
             ("STEP 2", "Many molecules\nAdd the cost of pulling one\nmolecule off an 80-mer", BLUE),
             ("STEP 3", "Check\nRun the full 1200-molecule\nassembly and look for tubes", ORANGE),
             ("STEP 4", "Generalise\nOther peptides, keep\nGGG and GHK soluble", GREY)]
    w = 0.215
    for i, (tag, txt, col) in enumerate(steps):
        x = 0.02 + i * (w + 0.035)
        box(ax, (x, 0.28), w, 0.44, txt, fc="white", ec=col, lw=2.0, fs=8.5)
        ax.text(x + w / 2, 0.78, tag, ha="center", fontsize=9.5, fontweight="bold", color=col)
        if i < 3:
            arrow(ax, (x + w + 0.004, 0.50), (x + w + 0.031, 0.50), color="0.4")
    ax.text(0.5, 0.14, "Each step is checked before the next one starts. "
                       "Step 1 costs about 20 hours of computer time in total.",
            ha="center", fontsize=8.8, color="0.3")
    fig.tight_layout(); fig.savefig(FIG / "F12_roadmap.png"); plt.close(fig)


# ------------------------------------------------------------------------ F13
def fig_pstar():
    """Direct simulations under the new fork's own protocol (if they finished)."""
    src = HERE / "pstar" / "pstar_results.json"
    if not src.exists():
        print("  (F13 skipped: pstar_results.json not present yet)")
        return
    D = json.load(open(src))
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.2), gridspec_kw={"width_ratios": [1.35, 1]})
    ax = axes[0]
    style = {"m21E": (BLUE, "-", "Martini 2.1-E  -- the target"),
             "sc4sc4q4": ("#7c3aed", "-", "M3 SC4/SC4-Q4 real beads  -- the paper's BEST set"),
             "routeA": (GOOD, "-", "Martini 3 + the four epsilon multipliers"),
             "stock": (BAD, "-", "stock Martini 3  -- the starting point")}
    for k in ("m21E", "sc4sc4q4", "routeA", "stock"):
        if k not in D:
            continue
        col, ls, lab = style[k]
        g = np.array(D[k]["grid"]); w = np.array(D[k]["w"])
        ax.plot(g, w, color=col, ls=ls, lw=2.2, label=f"{lab}   depth {D[k]['depth']:.2f}")
    ax.axhline(0, color="0.8", lw=0.8)
    ax.axvspan(0.45, 1.45, color=BLUE, alpha=0.05, zorder=0)
    ax.set_xlabel("distance between the two molecules  (nm)")
    ax.set_ylabel("free energy of association  (kJ/mol)")
    ax.set_title("Direct simulation under the new fork's own protocol\n"
                 "31 windows, 20 ns each, identical protocol for every force field")
    ax.legend(fontsize=8.4); ax.grid(alpha=0.25); ax.set_xlim(0.38, 1.8)
    ax = axes[1]
    ks = [k for k in ("m21E", "sc4sc4q4", "routeA", "stock") if k in D]
    ax.bar(np.arange(len(ks)), [D[k]["depth"] for k in ks], 0.55,
           color=[style[k][0] for k in ks], edgecolor="0.3", lw=0.8)
    ax.set_xticks(np.arange(len(ks)))
    ax.set_xticklabels([{"m21E": "Martini\n2.1-E", "sc4sc4q4": "M3 SC4/SC4-Q4\nthe best set",
                         "routeA": "Martini 3\n+ multipliers", "stock": "stock\nMartini 3"}[k]
                        for k in ks], fontsize=8.5)
    if "m21E" in D:
        # Floor = the paper's BEST set (SC4/SC4-Q4, real beads, tube fraction 0.58),
        # not the marginal SC3/TC3-Q3 -- see FINDINGS-2026-08-08 SS13.
        lo = D["sc4sc4q4"]["depth"] if "sc4sc4q4" in D else D["routeA"]["depth"]
        hi = D["m21E"]["depth"]
        ax.axhspan(lo, hi, color=GOOD, alpha=0.12, zorder=0)
        ax.set_ylim(0, hi * 1.30)
        ax.text(len(ks) - 0.5, (lo + hi) / 2,
                f"success band\n{lo:.1f} to {hi:.1f} kJ/mol",
                fontsize=8.6, color="#1d6e42", ha="right", va="center")
    ax.set_ylabel("depth of the well  (kJ/mol)")
    ax.set_title("Measured, not extrapolated")
    ax.grid(alpha=0.25, axis="y")
    fig.tight_layout(); fig.savefig(FIG / "F13_pstar.png"); plt.close(fig)


# ------------------------------------------------------------------------ F14
def fig_windows():
    """Sampling quality of the P* runs: where each window actually sat."""
    src = HERE / "pstar" / "pstar_results.json"
    if not src.exists():
        print("  (F14 skipped)")
        return
    D = json.load(open(src))
    style = {"m21E": (BLUE, "Martini 2.1-E"), "routeA": (GOOD, "Martini 3 + multipliers"),
             "stock": (BAD, "stock Martini 3")}
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.0))
    ax = axes[0]
    for k in ("m21E", "routeA", "stock"):
        if k not in D:
            continue
        c = np.array(D[k]["centres"]); mu = np.array(D[k]["mu"])
        ax.plot(c, mu - c, "o-", ms=4, lw=1.4, color=style[k][0], label=style[k][1])
    ax.axhline(0, color="0.7", lw=0.9)
    ax.set_xlabel("where the spring was set  (nm)")
    ax.set_ylabel("where the molecules actually sat, minus that  (nm)")
    ax.set_title("The signal: how far the spring was stretched\n"
                 "in each window (this IS the slope of the curve)")
    ax.legend(fontsize=8.4); ax.grid(alpha=0.25)
    ax = axes[1]
    for k in ("m21E", "routeA", "stock"):
        if k not in D:
            continue
        c = np.array(D[k]["centres"]); v = np.sqrt(np.array(D[k]["var"]))
        ax.plot(c, v, "o-", ms=4, lw=1.4, color=style[k][0], label=style[k][1])
    ax.axhline(np.sqrt(2.519 / 1000.0), color="0.4", ls="--", lw=1.2,
               label="width a perfectly harmonic window would have")
    ax.set_xlabel("where the spring was set  (nm)")
    ax.set_ylabel("width of each window  (nm)")
    ax.set_title("Sampling quality: every window is about\none standard deviation wide, as designed")
    ax.legend(fontsize=8.0); ax.grid(alpha=0.25); ax.set_ylim(0, None)
    fig.tight_layout(); fig.savefig(FIG / "F14_windows.png"); plt.close(fig)


# ------------------------------------------------------------------------ F15
def fig_contact_share():
    """The second observable, measured directly under protocol P*."""
    src = HERE / "pstar" / "contact_share.json"
    if not src.exists():
        print("  (F15 skipped)")
        return
    D = json.load(open(src))
    order = [k for k in ("m21E", "routeA", "stock") if k in D]
    lab = {"m21E": "Martini 2.1-E\n(the target)",
           "routeA": "Martini 3\n+ multipliers",
           "stock": "stock\nMartini 3"}
    col = {"m21E": BLUE, "routeA": GOOD, "stock": BAD}
    fig, axes = plt.subplots(1, 2, figsize=(10.0, 4.1))
    ax = axes[0]
    x = np.arange(len(order))
    bottom = np.zeros(len(order))
    for key, name, c in (("f_SCSC", "ring to ring", "#5b9bd5"),
                         ("f_SCBB", "ring to backbone", "#7b4fa8"),
                         ("f_BBBB", "backbone to backbone", "#d95f5f")):
        v = np.array([D[k][key] for k in order])
        ax.bar(x, v, 0.55, bottom=bottom, label=name, edgecolor="0.25", lw=0.7,
               color=c)
        for i, (b, vi) in enumerate(zip(bottom, v)):
            if vi > 0.05:
                ax.text(i, b + vi / 2, f"{vi:.3f}", ha="center", va="center",
                        fontsize=8.2, color="white", fontweight="bold")
        bottom += v
    ax.set_xticks(x); ax.set_xticklabels([lab[k] for k in order], fontsize=9)
    ax.set_ylabel("share of the contacts between the two molecules")
    ax.set_title("What KIND of contact the two molecules make")
    ax.axhline(0, color="none")
    ax.legend(fontsize=8.2, loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=3)
    ax.set_ylim(0, 1.0); ax.grid(alpha=0.25, axis="y")
    ax = axes[1]
    v = [D[k]["f_SCBB"] for k in order]
    ax.bar(x, v, 0.55, color=[col[k] for k in order], edgecolor="0.25", lw=0.8)
    for i, vi in enumerate(v):
        ax.text(i, vi + 0.006, f"{vi:.3f}", ha="center", fontsize=10, fontweight="bold")
    ax.set_xticks(x); ax.set_xticklabels([lab[k] for k in order], fontsize=9)
    ax.set_ylabel("ring-to-backbone share")
    ax.set_title("...but the target and the starting point are\n"
                 "THE SAME here: 0.269 against 0.271")
    ax.set_ylim(0, max(v) * 1.35); ax.grid(alpha=0.25, axis="y")
    ax.annotate("", xy=(0.15, max(v) * 1.13), xytext=(1.85, max(v) * 1.13),
                arrowprops=dict(arrowstyle="<|-|>", color=BAD, lw=1.6))
    ax.text(1.0, max(v) * 1.17, "no difference to fit", ha="center", fontsize=8.6, color=BAD)
    fig.tight_layout(); fig.savefig(FIG / "F15_contact_share.png"); plt.close(fig)


# ------------------------------------------------------------------------ F16
def fig_physical_meaning():
    """What raising the ring<->backbone strength means physically."""
    fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.4))
    for ax, title, sub in zip(axes,
            ["stock Martini 3", "with a stronger ring-backbone attraction"],
            ["the charged backbone stays wrapped in water,\n"
             "so the molecules only meet ring-on-ring",
             "the backbone can tuck against the neighbour's rings,\n"
             "so the whole molecule sticks in a definite arrangement"]):
        ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
        ax.set_title(title, fontsize=11)
        ax.text(0.5, 0.03, sub, ha="center", va="bottom", fontsize=8.8, color="0.3")

    def mol(ax, cx, cy, ang=0.0, flip=False):
        import math
        s = -1 if flip else 1
        bb = [(cx, cy), (cx + 0.16 * s, cy)]
        sc = [(cx + 0.02 * s, cy + 0.15), (cx + 0.14 * s, cy + 0.15)]
        for p_ in bb:
            ax.plot([p_[0], p_[0] + 0.02 * s], [p_[1], p_[1] + 0.15], color="0.5", lw=1.1, zorder=2)
        ax.plot([bb[0][0], bb[1][0]], [bb[0][1], bb[1][1]], color="0.5", lw=1.6, zorder=2)
        for p_ in sc:
            ax.add_patch(Circle(p_, 0.048, fc="#5b9bd5", ec="0.25", zorder=4))
        for p_ in bb:
            ax.add_patch(Circle(p_, 0.05, fc="#d95f5f", ec="0.25", zorder=4))
        return bb, sc

    # left: rings facing rings, backbones pointing outward into water
    ax = axes[0]
    for wx, wy in [(0.13, 0.30), (0.13, 0.55), (0.87, 0.30), (0.87, 0.55),
                   (0.22, 0.16), (0.78, 0.16), (0.32, 0.72), (0.68, 0.72),
                   (0.34, 0.16), (0.66, 0.16), (0.44, 0.16), (0.56, 0.16)]:
        ax.add_patch(Circle((wx, wy), 0.030, fc="#bcd8ef", ec="#8fbede", zorder=1))
    bbA, scA = mol(ax, 0.26, 0.34)
    bbB, scB = mol(ax, 0.74, 0.34, flip=True)
    ax.annotate("", xy=(scB[0][0], scB[0][1]), xytext=(scA[1][0], scA[1][1]),
                arrowprops=dict(arrowstyle="<|-|>", color=GOOD, lw=2.0))
    ax.text(0.5, 0.62, "rings meet rings", ha="center", fontsize=9, color=GOOD)
    ax.text(0.5, 0.86, "water everywhere, including\nbetween the two molecules",
            ha="center", fontsize=8.6, color="#5f93bd")

    # right: backbone of one against rings of the other
    ax = axes[1]
    for wx, wy in [(0.10, 0.72), (0.90, 0.72), (0.5, 0.86)]:
        ax.add_patch(Circle((wx, wy), 0.030, fc="#bcd8ef", ec="#8fbede", zorder=1))
    bbA, scA = mol(ax, 0.22, 0.30)
    bbB, scB = mol(ax, 0.72, 0.44, flip=True)
    ax.annotate("", xy=(bbB[0][0], bbB[0][1]), xytext=(scA[1][0], scA[1][1]),
                arrowprops=dict(arrowstyle="<|-|>", color="#7b4fa8", lw=2.4))
    ax.text(0.50, 0.68, "ring meets charged backbone", ha="center", fontsize=9, color="#7b4fa8")
    ax.text(0.5, 0.96, "less water squeezed in between", ha="center", fontsize=8.6, color="#5f93bd")

    fig.suptitle("What the missing interaction does, in pictures\n"
                 "(red = charged backbone bead, blue = phenyl ring beads, pale blue = water)",
                 fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.90])
    fig.savefig(FIG / "F16_physical_meaning.png"); plt.close(fig)


# ------------------------------------------------------------------------ F17
def fig_gpu():
    """Measured 2026-08-09 on free cards (GPU 2 and 3). No estimates left."""
    CPUC, GPUC, BADC = "#1b6ca8", "#e08b2a", "#c1443c"
    fig, axes = plt.subplots(1, 3, figsize=(13.6, 4.4))

    ax = axes[0]
    lab = ["2 CPU\nthreads", "1 GPU\nto itself", "1 GPU\nshared by 2"]
    val = [13885, 23350, 3422]
    col = [CPUC, GPUC, BADC]
    ax.bar(np.arange(3), val, 0.6, color=col, edgecolor="0.3", lw=0.8)
    for i2, v in enumerate(val):
        ax.text(i2, v + 700, f"{v:,}", ha="center", fontsize=9.5, fontweight="bold")
    ax.set_xticks(np.arange(3)); ax.set_xticklabels(lab, fontsize=8.8)
    ax.set_ylabel("nanoseconds per day")
    ax.set_title("(a) ONE dimer window, ~1000 beads\n"
                 "a card to itself is 1.7x faster --\nbut two windows must never share one")
    ax.set_ylim(0, 28000); ax.grid(alpha=0.25, axis="y")

    ax = axes[1]
    lab = ["31 windows\non 62 CPU cores", "4 windows\n1 per card", "8 windows\n2 per card"]
    val = [31 * 13885, 4 * 23350, 8 * 3422]
    col = [CPUC, GPUC, BADC]
    ax.bar(np.arange(3), val, 0.6, color=col, edgecolor="0.3", lw=0.8)
    for i2, v in enumerate(val):
        ax.text(i2, v + 11000, f"{v:,}", ha="center", fontsize=9.5, fontweight="bold")
    ax.text(0, 31 * 13885 * 0.5, "WINNER", ha="center", fontsize=11,
            fontweight="bold", color="white")
    ax.set_xticks(np.arange(3)); ax.set_xticklabels(lab, fontsize=8.8)
    ax.set_ylabel("nanoseconds per day, all windows together")
    ax.set_title("(b) ALL 31 windows -- what the fork\nactually has to finish.\n"
                 "The processors win by 4.6x")
    ax.set_ylim(0, 520000); ax.grid(alpha=0.25, axis="y")

    ax = axes[2]
    lab = ["2 CPU", "8 CPU", "16 CPU", "32 CPU", "GPU\n+8 CPU", "GPU\n+16 CPU"]
    val = [725, 2200, 3234, 3135, 4905, 5227]
    col = [CPUC] * 4 + [GPUC] * 2
    ax.bar(np.arange(6), val, 0.65, color=col, edgecolor="0.3", lw=0.8)
    for i2, v in enumerate(val):
        ax.text(i2, v + 130, f"{v:,}", ha="center", fontsize=8.6, fontweight="bold")
    ax.text(5, 5227 * 0.5, "WINNER", ha="center", fontsize=10,
            fontweight="bold", color="white", rotation=90)
    ax.set_xticks(np.arange(6)); ax.set_xticklabels(lab, fontsize=8.4)
    ax.set_ylabel("nanoseconds per day")
    ax.set_title("(c) ONE 400-molecule box, ~39900 beads\n"
                 "the opposite answer: here the card wins,\nand the processors stop scaling at 16")
    ax.set_ylim(0, 6300); ax.grid(alpha=0.25, axis="y")

    fig.suptitle("Processors or graphics cards? It depends entirely on the size and shape of the job",
                 fontsize=11.5)
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    fig.savefig(FIG / "F17_gpu.png"); plt.close(fig)


# ------------------------------------------------------------------------ F18
def fig_landscape():
    """Is the loss landscape a bowl with traps, or one long valley?"""
    src = HERE / "preflight_loss_landscape.json"
    if not src.exists():
        print("  (F18 skipped)"); return
    D = json.load(open(src))
    aa = np.array(D["aa"]); ab = np.array(D["ab"])
    L = np.array(D["loss"]); N = np.array(D["neff"]); Dep = np.array(D["depth"])
    fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.8))

    ax = axes[0]
    lv = np.linspace(L.min(), min(L.max(), 4.0), 22)
    cs = ax.contourf(aa, ab, L.T, levels=lv, cmap="viridis_r")
    ax.contour(aa, ab, L.T, levels=[L.min() + 0.10], colors="white", linewidths=2.2)
    plt.colorbar(cs, ax=ax, label="loss  (tolerance units)")
    ax.plot(*D["best"], "*", ms=18, color="white", mec="k", mew=1.0,
            label=f"best in this box  ({D['best'][0]:.2f}, {D['best'][1]:.2f})")
    ax.plot(1.0, 1.393, "o", ms=10, color=ORANGE, mec="k", mew=1.0,
            label="published fix  (1.000, 1.393)")
    ax.plot(1.0, 1.0, "s", ms=9, color=BAD, mec="k", mew=1.0, label="start  (1, 1)")
    ax.set_xlabel("ring-to-ring multiplier"); ax.set_ylabel("ring-to-backbone multiplier")
    ax.set_title("(a) The loss surface over the two trained families\n"
                 "white line = within 0.10 of the best")
    ax.legend(fontsize=8, loc="lower left", framealpha=0.9)

    ax = axes[1]
    cs = ax.contourf(aa, ab, N.T, levels=np.linspace(0, 1, 21), cmap="RdYlGn")
    plt.colorbar(cs, ax=ax, label="fraction of snapshots still usable")
    ax.contour(aa, ab, N.T, levels=[0.5], colors="k", linewidths=2.0, linestyles="--")
    cd = ax.contour(aa, ab, Dep.T, levels=[5.50, 7.24], colors="#1b6ca8", linewidths=2.0)
    ax.clabel(cd, fmt={5.50: "depth 5.5", 7.24: "depth 7.2"}, fontsize=8)
    ax.plot(*D["best"], "*", ms=18, color="white", mec="k", mew=1.0)
    ax.plot(1.0, 1.393, "o", ms=10, color=ORANGE, mec="k", mew=1.0)
    ax.plot(1.0, 1.0, "s", ms=9, color=BAD, mec="k", mew=1.0)
    ax.set_xlabel("ring-to-ring multiplier"); ax.set_ylabel("ring-to-backbone multiplier")
    ax.set_title("(b) Where re-weighting is still trustworthy (dashed = one half)\n"
                 "and where the success band 5.5-7.2 kJ/mol lies (blue)")

    fig.suptitle("The landscape the optimiser has to walk: one long valley, no traps",
                 fontsize=11.5)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(FIG / "F18_landscape.png"); plt.close(fig)


if __name__ == "__main__":
    only = sys.argv[1] if len(sys.argv) > 1 else None
    funcs = [fig_old_loop, fig_new_loop, fig_umbrella_concept, fig_molecule_groups,
             fig_estimator_check, fig_sensitivity, fig_identifiability, fig_subset_table,
             fig_tolerance, fig_cost, fig_campaign_summary, fig_roadmap, fig_pstar,
             fig_windows, fig_contact_share, fig_physical_meaning, fig_gpu, fig_landscape]
    for f in funcs:
        if only and only not in f.__name__:
            continue
        f(); print("  ok:", f.__name__)
    if not only or "new_loop" in only:
        fig_new_loop(with_notes=False, out="F2_new_loop_plain.png")
        print("  ok: fig_new_loop (plain variant)")
    print("figures in", FIG)
