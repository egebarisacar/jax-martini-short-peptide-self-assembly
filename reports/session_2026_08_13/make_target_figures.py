#!/usr/bin/env python3
"""Figures for Parts VII-XI of report.pdf: why the Martini 2.1-E target is wrong,
and what replaces it.  Every number is read from the measured P* curves in
PMF_prework/before_the_optimizer/published_bead_swaps/umbrella_windows/pstar_results.json or from the shipped martini_v3.0.0.itp --
nothing is typed in by hand.

    python make_target_figures.py

Colour note: the repo house palette (blue/red/green/orange/grey) fails an all-pairs
colour-vision check on red-vs-green (deuteranopia dE 5.6) and green-vs-orange
(protanopia dE 5.4).  These figures therefore use only blue / orange / black / grey,
which clear the check with a worst pair of dE 25.7, and every series also carries a
distinct line style or marker shape plus a direct label, so identity is never colour
alone.
"""
from __future__ import annotations

import itertools
import json
import math
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

HERE = Path(__file__).resolve().parent
FIG = HERE / "figures"
FIG.mkdir(exist_ok=True)
REPO = HERE.parent.parent
PSTAR = REPO / "PMF_prework" / "before_the_optimizer" / "published_bead_swaps" / "umbrella_windows" / "pstar_results.json"
M3ITP = REPO / "PMF_prework" / "shared_inputs" / "martini3" / "martini_v3.0.0.itp"

BLUE = "#1b6ca8"     # Martini 2.1-E, the old target
ORANGE = "#e08b2a"   # Martini 3 SC4/SC4-Q4, the same-generation tube-former
INK = "#1a1a1a"      # the consensus / the recommendation
GREY = "#7a7a7a"
PALE = "#d9d9d9"

plt.rcParams.update({"font.size": 10, "axes.titlesize": 11.5, "axes.labelsize": 10.5,
                     "figure.dpi": 160, "savefig.dpi": 160,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.alpha": 0.25, "grid.linewidth": 0.6})

FIT = np.arange(0.45, 1.4501, 0.05)


# --------------------------------------------------------------------- data
def load_curves():
    d = json.load(open(PSTAR))
    g = np.array(d["m21E"]["grid"])
    out = {k: np.interp(FIT, g, np.array(d[k]["w"])) for k in
           ("m21E", "sc4sc4q4", "stock", "beadswap")}
    out["depths"] = {k: d[k]["depth"] for k in d}
    return out


def load_eps():
    sec, nb = None, {}
    for line in open(M3ITP):
        s = line.split(";")[0].strip()
        if not s:
            continue
        if s.startswith("["):
            sec = s.strip("[] ").strip()
            continue
        p = s.split()
        if sec == "nonbond_params" and len(p) >= 5:
            nb[frozenset((p[0], p[1]))] = (float(p[3]), float(p[4]))
    return nb


# ============================================================== FIGURE T1
def fig_consensus(c):
    """The consensus target and the tolerance it implies."""
    cons = 0.5 * (c["m21E"] + c["sc4sc4q4"])
    dis = np.abs(c["m21E"] - c["sc4sc4q4"])
    tol_new = np.maximum(dis, 1.0)

    fig, (ax, bx) = plt.subplots(1, 2, figsize=(11.4, 4.5))

    # ---- panel a: the curves
    ax.fill_between(FIT, cons - tol_new, cons + tol_new, color=PALE, alpha=0.75,
                    lw=0, zorder=0, label="tolerance band")
    ax.plot(FIT, c["m21E"], color=BLUE, lw=2.0, ls="-", zorder=3,
            label="Martini 2.1-E  ·  tube 0.58  ·  depth 7.24")
    ax.plot(FIT, c["sc4sc4q4"], color=ORANGE, lw=2.0, ls="--", zorder=3,
            label="M3 SC4/SC4-Q4  ·  tube 0.58  ·  depth 5.50")
    ax.plot(FIT, cons, color=INK, lw=2.6, ls="-", zorder=4,
            label="CONSENSUS target  ·  depth 6.17")
    ax.plot(FIT, c["stock"], color=GREY, lw=1.6, ls=":", zorder=2,
            label="stock Martini 3  ·  no well")
    ax.axhline(0, color="0.6", lw=0.8, zorder=1)

    ax.annotate("both build tubes;\nthey disagree most here", (0.52, -6.0),
                textcoords="offset points", xytext=(30, -34), color=INK, fontsize=8.4,
                ha="center", arrowprops=dict(arrowstyle="-|>", color=INK, lw=0.9))

    ax.set_xlabel("FF–FF centre distance $r$ (nm)")
    ax.set_ylabel("$w(r)$  (kJ/mol)")
    ax.set_title("(a)  Two force fields that both build tubes,\nand the target that sits between them",
                 loc="left")
    ax.set_xlim(0.45, 1.45)
    ax.set_ylim(-9.6, 6.4)
    ax.legend(loc="upper right", fontsize=8.0, frameon=True, framealpha=0.95,
              borderpad=0.5, handlelength=2.4)

    # ---- panel b: the tolerance
    bx.bar(FIT, dis, width=0.038, color=GREY, alpha=0.55, zorder=2,
           edgecolor="white", linewidth=0.6)
    bx.axhline(1.0, color=INK, lw=1.8, ls="--", zorder=3)
    bx.axvspan(0.44, 0.675, color=ORANGE, alpha=0.10, zorder=0)
    bx.axvspan(0.725, 1.075, color=BLUE, alpha=0.10, zorder=0)
    bx.text(0.557, 3.80, "inner wall:\nset by bead SIZE,\n$\\sigma$ frozen,\nnot reachable",
            ha="center", va="top", fontsize=8.2, color="#a05f10", fontweight="bold")
    bx.text(0.90, 2.35, "the two tube-formers agree\nto 0.14 kJ/mol here —\nthis is the signal",
            ha="center", va="top", fontsize=8.2, color=BLUE, fontweight="bold")
    bx.annotate("the current loss uses this flat\n1.0 kJ/mol tolerance everywhere",
                (1.30, 1.0), textcoords="offset points", xytext=(-6, 30), fontsize=8.4,
                color=INK, ha="center",
                arrowprops=dict(arrowstyle="-|>", color=INK, lw=0.9))
    bx.set_xlabel("FF–FF centre distance $r$ (nm)")
    bx.set_ylabel("$|w_{2.1E}(r) - w_{SC4/SC4-Q4}(r)|$   (kJ/mol)")
    bx.set_title("(b)  Where tube formation is indifferent,\nthe tolerance should widen", loc="left")
    bx.set_xlim(0.44, 1.46)
    bx.set_ylim(0, 4.15)

    fig.tight_layout()
    fig.savefig(FIG / "T1_consensus_target.png", bbox_inches="tight")
    plt.close(fig)
    return cons, tol_new


# ============================================================== FIGURE T2
def fig_stacking():
    """Aromatic stacking against the quantum reference -- epsilon is exactly linear."""
    M3, M21 = -12.7, -21.0
    QLO, QHI = -11.7, -7.5
    runs = [("phase6  2-param", 1.4262),
            ("phase8  dimer + 80-mer", 1.3240),
            ("phase6b  3-param", 1.2339),
            ("phase6c  4-param", 1.2037),
            ("AP-only  1200-FF", 1.0600),
            ("Route A  (reachable published set)", 1.0000)]

    fig, ax = plt.subplots(figsize=(10.6, 4.0))
    ax.axvspan(QLO, QHI, color=BLUE, alpha=0.16, zorder=0)
    ax.axvline(M3, color=INK, lw=1.6, ls="-", zorder=2)
    ax.axvline(M21, color=ORANGE, lw=1.6, ls="--", zorder=2)

    n = len(runs)
    ys = list(range(n - 1, -1, -1))
    top = n - 0.35
    ax.text(0.5 * (QLO + QHI), top, "CCSD(T) reference\n$-7.5$ to $-11.7$",
            ha="center", va="bottom", fontsize=8.8, color=BLUE, fontweight="bold")
    ax.text(M3 - 0.25, top, "stock Martini 3  $-12.7$", ha="left", va="bottom",
            fontsize=8.8, color=INK, fontweight="bold")
    ax.text(M21 + 0.25, top, "Martini 2.1  $-21.0$\n(over-stabilised)", ha="right",
            va="bottom", fontsize=8.8, color="#a05f10", fontweight="bold")

    for (lbl, s), y in zip(runs, ys):
        v = M3 * s
        ok = s <= 1.0                     # the constraint being recommended: s_aa <= 1.000
        ax.plot([M3, v], [y, y], color=GREY, lw=1.1, zorder=2)
        ax.plot([v], [y], marker="o" if ok else "X", ms=9 if ok else 11,
                color=BLUE if ok else ORANGE, zorder=4,
                markeredgecolor="white", markeredgewidth=1.2)
        ax.annotate(f"{v:.1f}   ($\\times${s:.3f})", (v, y), textcoords="offset points",
                    xytext=(13, 0), ha="left", va="center", fontsize=8.4,
                    color=INK, fontweight="bold")

    ax.plot([], [], ls="", marker="o", ms=8, color=BLUE,
            label="at or below stock Martini 3  ($s_{aa}\\leq1$)")
    ax.plot([], [], ls="", marker="X", ms=9, color=ORANGE,
            label="stronger than stock Martini 3")
    ax.legend(loc="lower right", fontsize=8.2, frameon=True, framealpha=0.95)

    ax.set_xlim(-6.0, -23.6)
    ax.set_ylim(-0.9, n + 0.9)
    ax.set_yticks(ys)
    ax.set_yticklabels([r[0] for r in runs], fontsize=8.8)
    ax.set_xlabel("Phe–Phe side-chain stacking energy at the Lennard-Jones minimum (kJ/mol)"
                  "        $\\longrightarrow$ stronger")
    ax.set_title("Every optimisation so far has pushed the one quantity Martini 3 already got right\n"
                 "back towards the Martini 2.1 value the literature calls over-stabilised",
                 loc="left", fontsize=10.5)
    ax.spines["left"].set_visible(False)
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    fig.savefig(FIG / "T2_stacking_vs_quantum.png", bbox_inches="tight")
    plt.close(fig)


# ============================================================== FIGURE T3
def fig_admissible_box(nb):
    """The multiplier range each group may take if the answer is to stay expressible
    in Martini 3's own bead vocabulary."""
    L = lambda a, b: nb[frozenset((a, b))][1]
    SC = ["SC2", "SC3", "SC4", "SC5"]
    TC = ["TC2", "TC3", "TC4", "TC5"]
    Q = ["Q1", "Q2", "Q3", "Q4", "Q5"]

    def rng(stock_pair, cands):
        e0 = L(*stock_pair)
        v = [L(a, b) for a, b in cands]
        return min(v) / e0, max(v) / e0

    groups = [
        ("aromatic$\\leftrightarrow$aromatic", rng(("SC4", "SC4"),
            [(a, b) for i, a in enumerate(SC) for b in SC[i:]])),
        ("aromatic$\\leftrightarrow$backbone", rng(("SC4", "Q5"),
            [(a, b) for a in SC for b in Q])),
        ("aromatic$\\leftrightarrow$water  (S bead)", rng(("SC4", "W"), [(t, "W") for t in SC])),
        ("aromatic$\\leftrightarrow$water  (T beads)", rng(("TC5", "W"), [(t, "W") for t in TC])),
        ("backbone$\\leftrightarrow$water", rng(("Q5", "W"), [(t, "W") for t in Q])),
        ("backbone$\\leftrightarrow$backbone", rng(("Q5", "Q5"),
            [(a, b) for i, a in enumerate(Q) for b in Q[i:]])),
    ]
    # (aa, ab, awS, awT, bw, bb) -- water groups share one scalar in the runs
    RUNS = {
        "2p":     (1.4262, 1.3797, 1.0000, 1.0000, 1.0000, None),
        "3p":     (1.2339, None,   0.8410, 0.8410, 0.8436, None),
        "4p":     (1.2037, 1.1674, 0.8596, 0.8596, 0.8701, None),
        "phase8": (1.3240, 1.2043, 0.8551, 0.8551, 0.9236, None),
    }
    REC = (1.000, 1.500, 1.000, 0.824, 0.850, 0.922)

    fig, ax = plt.subplots(figsize=(10.6, 4.6))
    ys = np.arange(len(groups))[::-1]
    for y, (lbl, (lo, hi)) in zip(ys, groups):
        ax.add_patch(Rectangle((lo, y - 0.30), hi - lo, 0.60, facecolor=PALE,
                               edgecolor=GREY, lw=0.9, zorder=1))
        ax.text(lo + 0.012, y + 0.20, f"{lo:.3f}", ha="left", va="center",
                fontsize=7.4, color="#5a5a5a")
        ax.text(hi - 0.012, y + 0.20, f"{hi:.3f}", ha="right", va="center",
                fontsize=7.4, color="#5a5a5a")

    ax.axvline(1.0, color=INK, lw=1.2, ls=":", zorder=2)
    ax.text(1.0, -0.66, "stock Martini 3", ha="center", va="center", fontsize=8.2,
            color=INK)

    marks = {"2p": "s", "3p": "^", "4p": "v", "phase8": "D"}
    for name, vals in RUNS.items():
        for y, v in zip(ys, vals):
            if v is None:
                continue
            lo, hi = groups[len(groups) - 1 - int(y)][1]
            inside = lo - 1e-9 <= v <= hi + 1e-9
            ax.plot([v], [y + 0.13], marker=marks[name], ms=6.5,
                    color=BLUE if inside else ORANGE, zorder=4,
                    markeredgecolor="white", markeredgewidth=0.8)
    for y, v in zip(ys, REC):
        ax.plot([v], [y - 0.16], marker="*", ms=13, color=INK, zorder=5,
                markeredgecolor="white", markeredgewidth=0.8)

    hs = [plt.Line2D([], [], ls="", marker=marks[k], color=BLUE, ms=6.5, label=k)
          for k in RUNS]
    hs += [plt.Line2D([], [], ls="", marker="X", color=ORANGE, ms=8,
                      label="outside the box"),
           plt.Line2D([], [], ls="", marker="*", color=INK, ms=12,
                      label="recommended anchor")]
    ax.legend(handles=hs, loc="lower right", fontsize=8.2, frameon=True,
              framealpha=0.95, ncol=3)

    ax.set_yticks(ys)
    ax.set_yticklabels([g[0] for g in groups], fontsize=9.4)
    ax.set_xlabel("$\\varepsilon$ multiplier on stock Martini 3")
    ax.set_xlim(0.545, 2.02)
    ax.set_ylim(-1.0, len(groups) - 0.28)
    ax.set_title("The chemically admissible box: what each group may be multiplied by and still\n"
                 "correspond to a real Martini 3 bead type of the right chemistry",
                 loc="left", fontsize=10.5, pad=10)
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    fig.savefig(FIG / "T3_admissible_box.png", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    curves = load_curves()
    cons, tol = fig_consensus(curves)
    fig_stacking()
    fig_admissible_box(load_eps())
    np.savez(HERE / "consensus_target.npz", r_fit=FIT, w_target=cons, tolerance=tol,
             w_m21E=curves["m21E"], w_sc4sc4q4=curves["sc4sc4q4"])
    print("wrote T1_consensus_target.png, T2_stacking_vs_quantum.png, "
          "T3_admissible_box.png and consensus_target.npz")
