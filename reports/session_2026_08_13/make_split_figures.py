#!/usr/bin/env python3
"""Figures for Part XIII of report.pdf: does splitting the ring groups into their
Small-bead and Tiny-bead halves make sense?

    python make_split_figures.py

Every number is read from the shipped martini_v3.0.0.itp or from the measured
sensitivity matrix computed on the 39-window Martini-3 umbrella dataset --
nothing is typed in by hand.

Colour note: same house palette and rationale as make_target_figures.py -- blue /
orange / ink / grey only.  Re-validated for this session in OKLab with Machado
CVD simulation: blue-vs-orange worst-case dE 25.7 (deuteranopia 33.5, protanopia
25.7, tritanopia 30.8), well above the 8 floor.  Grey is used only for gridlines,
reference bands and out-of-range marks -- never as a data series beside blue,
whose separation from it (13.7) is below the normal-vision floor.
"""
from __future__ import annotations

import itertools
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
FIG = HERE / "figures"
FIG.mkdir(exist_ok=True)
REPO = HERE.parent.parent
M3ITP = REPO / "FF_self_assembly_PMF" / "targets" / "ff_dimer_303K" / "martini_v3.0.0.itp"
SVD_JSON = HERE / "split_identifiability.json"

BLUE = "#1b6ca8"     # the Small (S) ring bead, SC1
ORANGE = "#e08b2a"   # the Tiny (T) ring beads, SC2/SC3
INK = "#1a1a1a"      # shared / backbone / stock reference
GREY = "#7a7a7a"
PALE = "#d9d9d9"

plt.rcParams.update({"font.size": 10, "axes.titlesize": 11.5, "axes.labelsize": 10.5,
                     "figure.dpi": 160, "savefig.dpi": 160,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.alpha": 0.25, "grid.linewidth": 0.6})

# ----------------------------------------------------------------- parameters
eps, sig = {}, {}
_inb = False
for _L in open(M3ITP):
    _s = _L.strip()
    if _s.startswith("["):
        _inb = "nonbond_params" in _s
        continue
    if not _inb or not _s or _s.startswith(";"):
        continue
    _p = _s.split()
    if len(_p) >= 5:
        eps[frozenset((_p[0], _p[1]))] = float(_p[4])
        sig[frozenset((_p[0], _p[1]))] = float(_p[3])
E = lambda a, b: eps[frozenset((a, b))]
S = lambda a, b: sig[frozenset((a, b))]

S0, T0, Q0 = "SC4", "TC5", "Q5"
# the grid the assessment paper screened (C2-C5), matching Part IX's admissible box
SL = [f"SC{i}" for i in range(2, 6)]
TL = [f"TC{i}" for i in range(2, 6)]
QL = [f"Q{i}" for i in range(1, 6)]

ROWS = [
    ("ring S-S",  lambda a, b, q: (E(a, a), S(a, a)),        BLUE,   "aromatic_aromatic"),
    ("ring S-T",  lambda a, b, q: (E(a, b), S(a, b)),        INK,    "aromatic_aromatic"),
    ("ring T-T",  lambda a, b, q: (E(b, b), S(b, b)),        ORANGE, "aromatic_aromatic"),
    ("ring S-BB", lambda a, b, q: (E(a, q), S(a, q)),        BLUE,   "aromatic_backbone"),
    ("ring T-BB", lambda a, b, q: (E(b, q), S(b, q)),        ORANGE, "aromatic_backbone"),
    ("ring S-W",  lambda a, b, q: (E(a, "W"), S(a, "W")),    BLUE,   "aromatic_water"),
    ("ring T-W",  lambda a, b, q: (E(b, "W"), S(b, "W")),    ORANGE, "aromatic_water"),
    ("BB-BB",     lambda a, b, q: (E(q, q), S(q, q)),        INK,    "backbone_backbone"),
    ("BB-W",      lambda a, b, q: (E(q, "W"), S(q, "W")),    INK,    "backbone_water"),
]

SAFE = [(a, b, q) for a, b, q in itertools.product(SL, TL, QL)
        if max(abs(f(a, b, q)[1] / f(S0, T0, Q0)[1] - 1) for _, f, _, _ in ROWS) <= 0.03]
RANGE = {}
for name, f, _c, _g in ROWS:
    v = [f(a, b, q)[0] / f(S0, T0, Q0)[0] for a, b, q in SAFE]
    RANGE[name] = (min(v), max(v))


def fig_admissible():
    """U1 -- how much room each half of each group actually has."""
    order = ["ring S-S", "ring S-T", "ring T-T", "ring S-BB", "ring T-BB",
             "ring S-W", "ring T-W", "BB-BB", "BB-W"]
    colour = {n: c for n, _f, c, _g in ROWS}
    fig, ax = plt.subplots(figsize=(8.6, 5.0))
    for i, n in enumerate(order):
        y = len(order) - 1 - i
        lo, hi = RANGE[n]
        if hi - lo < 1e-9:
            ax.plot([lo], [y], "D", color=colour[n], ms=8, zorder=3)
            ax.annotate("frozen by chemistry: only 1.000 is reachable",
                        (lo, y), xytext=(10, 0), textcoords="offset points",
                        va="center", fontsize=8.5, color=GREY)
        else:
            ax.plot([lo, hi], [y, y], "-", color=colour[n], lw=6, alpha=0.85,
                    solid_capstyle="round", zorder=2)
            ax.annotate(f"{lo:.3f}", (lo, y), xytext=(-6, 0), textcoords="offset points",
                        ha="right", va="center", fontsize=8.5, color=INK)
            ax.annotate(f"{hi:.3f}", (hi, y), xytext=(6, 0), textcoords="offset points",
                        ha="left", va="center", fontsize=8.5, color=INK)
    ax.axvline(1.0, color=GREY, ls="--", lw=1.1, zorder=1)
    ax.annotate("stock Martini 3", (1.0, len(order) - 0.35), xytext=(4, 0),
                textcoords="offset points", fontsize=8.5, color=GREY)
    # the two shared-scalar intersections
    for lab, a, b, y0, y1, dy in [("ring$\\leftrightarrow$backbone", "ring S-BB", "ring T-BB", 4, 5, -0.60),
                                  ("ring$\\leftrightarrow$water", "ring S-W", "ring T-W", 2, 3, +0.60)]:
        lo = max(RANGE[a][0], RANGE[b][0]); hi = min(RANGE[a][1], RANGE[b][1])
        ax.fill_betweenx([y0 - 0.42, y1 + 0.42], lo, hi, color=PALE, alpha=0.75, zorder=0)
        ax.annotate(f"one shared scalar would leave a range of width {hi-lo:.3f}",
                    (max(hi, 1.30) + 0.06, y0 + dy + (0.5 if dy > 0 else 0)),
                    ha="left", fontsize=8.5, color=GREY)
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels(order[::-1])
    ax.set_xlabel("admissible $\\varepsilon$ multiplier (bead must stay a real Martini 3 bead of its own size)")
    ax.set_title("What each half of each group can legally reach\n"
                 "blue = Small ring bead (SC1)   orange = Tiny ring beads (SC2/SC3)   black = no S/T split exists")
    ax.set_xlim(0.42, 3.05)
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    fig.savefig(FIG / "U1_split_admissible.png")
    plt.close(fig)
    print("wrote figures/U1_split_admissible.png")


def fig_identifiability():
    """U2 -- how many directions the dimer PMF can actually determine."""
    if not SVD_JSON.exists():
        print(f"SKIP U2: {SVD_JSON.name} not found (run the identifiability script first)")
        return
    d = json.load(open(SVD_JSON))
    labels = list(d["groupings"].keys())
    fig, ax = plt.subplots(figsize=(8.6, 4.7))
    for i, lab in enumerate(labels):
        sv = np.asarray(d["groupings"][lab]["singular"])
        above = sv > 1.0
        ax.plot(np.full(above.sum(), i), sv[above], "o", ms=9, color=INK, zorder=3)
        ax.plot(np.full((~above).sum(), i), sv[~above], "o", ms=7, color=GREY,
                markerfacecolor="white", zorder=3)
        ax.annotate(f"{int(above.sum())} resolvable", (i, 160), ha="center", fontsize=9.5,
                    color=INK, fontweight="bold")
    ax.axhline(1.0, color=ORANGE, ls="--", lw=1.4, zorder=1)
    ax.annotate("1 kJ/mol = the fitting tolerance.\nbelow this line a direction moves $w(r)$\n"
                "by less than the data can resolve",
                (len(labels) - 0.45, 1.0), xytext=(0, -46), textcoords="offset points",
                ha="right", fontsize=8.5, color=ORANGE)
    ax.set_yscale("log")
    ax.set_ylim(0.05, 400)
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels([l.replace(" = ", "\n= ") for l in labels], fontsize=9)
    ax.set_ylabel("singular value of $\\partial w(r)/\\partial \\log s$  (kJ/mol)")
    ax.set_title("Splitting adds parameters faster than it adds information\n"
                 "directions of the dimer PMF: filled = resolvable, open = decided by the prior, not the measurement")
    ax.grid(axis="x", visible=False)
    fig.tight_layout()
    fig.savefig(FIG / "U2_split_identifiability.png")
    plt.close(fig)
    print("wrote figures/U2_split_identifiability.png")


if __name__ == "__main__":
    fig_admissible()
    fig_identifiability()
