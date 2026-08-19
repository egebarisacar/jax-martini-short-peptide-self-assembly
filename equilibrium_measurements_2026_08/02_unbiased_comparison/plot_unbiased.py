#!/usr/bin/env python3
"""SUPERSEDED -- do not run.

This script produced a MULTI-PANEL figure. Every result it drew is now a separate
single-quantity figure in equilibrium_measurements_2026_08/figures/, produced by make_figures.py,
because one PNG must contain exactly one plot. Kept only as a record of how the
first pass was made; its output files have been deleted.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

SERIES = [
    ("m21E_1200", "Martini 2.1-E", "#2a78d6", "-"),
    ("m21C_1200", "Martini 2.1-C", "#eb6834", "--"),
    ("m3_1200",   "Martini 3",     "#1baf7a", "-."),
]
INK = "#0b0b0b"
INK2 = "#52514e"
GRID = "#d9d8d4"
SURFACE = "#fcfcfb"


def style(ax):
    ax.set_facecolor(SURFACE)
    ax.grid(True, color=GRID, linewidth=0.6, alpha=0.9)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=9)
    ax.xaxis.label.set_color(INK2)
    ax.yaxis.label.set_color(INK2)


def main():
    here = Path(__file__).resolve().parent
    summary = {r["label"]: r for r in json.loads((here / "D_summary.json").read_text())}
    data = {k: np.load(here / f"D_{k}.npz") for k, *_ in SERIES}

    fig = plt.figure(figsize=(12.5, 8.4), facecolor=SURFACE)
    gs = fig.add_gridspec(2, 2, hspace=0.34, wspace=0.24,
                          left=0.07, right=0.98, top=0.90, bottom=0.175)

    # --- (a) side-chain intermolecular RDF -------------------------------
    ax = fig.add_subplot(gs[0, 0]); style(ax)
    for key, label, colour, ls in SERIES:
        d = data[key]
        ax.plot(d["r"], d["g_sc"], color=colour, ls=ls, lw=2.0, label=label)
        pk = summary[key]["rdf_sidechain_first_peak_nm"]
        ax.axvline(pk, color=colour, ls=":", lw=1.0, alpha=0.55)
    ax.set_xlim(0.3, 1.5); ax.set_xlabel("distance (nm)")
    ax.set_ylabel("g(r), side-chain centres")
    ax.set_title("(a)  Side-chain packing distance", color=INK, fontsize=11.5, loc="left", pad=8)
    top = ax.get_ylim()[1]
    for i, (key, label, colour, ls) in enumerate(SERIES):
        pk = summary[key]["rdf_sidechain_first_peak_nm"]
        # stagger vertically and alternate side so the labels never collide
        ax.annotate(f"{pk:.3f}", xy=(pk, top * (0.60 - 0.09 * i)),
                    xytext=(6 if key == "m3_1200" else -6, 0), textcoords="offset points",
                    color=colour, fontsize=9.5, fontweight="bold",
                    ha="left" if key == "m3_1200" else "right", va="center")
    ax.legend(frameon=False, fontsize=9.5, labelcolor=INK2, loc="upper right")


    # --- (b) backbone intermolecular RDF ---------------------------------
    ax = fig.add_subplot(gs[0, 1]); style(ax)
    for key, label, colour, ls in SERIES:
        d = data[key]
        ax.plot(d["r"], d["g_bb"], color=colour, ls=ls, lw=2.0, label=label)
        pk = summary[key]["rdf_backbone_first_peak_nm"]
        ax.axvline(pk, color=colour, ls=":", lw=1.0, alpha=0.55)
    ax.set_xlim(0.3, 1.5); ax.set_xlabel("distance (nm)")
    ax.set_ylabel("g(r), backbone beads")
    ax.set_title("(b)  Backbone packing distance", color=INK, fontsize=11.5, loc="left", pad=8)
    top = ax.get_ylim()[1]
    for i, (key, label, colour, ls) in enumerate(SERIES):
        pk = summary[key]["rdf_backbone_first_peak_nm"]
        ax.annotate(f"{pk:.3f}", xy=(pk, top * (0.60 - 0.09 * i)),
                    xytext=(6 if key == "m3_1200" else -6, 0), textcoords="offset points",
                    color=colour, fontsize=9.5, fontweight="bold",
                    ha="left" if key == "m3_1200" else "right", va="center")
    ax.legend(frameon=False, fontsize=9.5, labelcolor=INK2, loc="upper right")
    sep21 = (summary["m21E_1200"]["rdf_sidechain_first_peak_nm"]
             - summary["m21E_1200"]["rdf_backbone_first_peak_nm"])
    sep3 = (summary["m3_1200"]["rdf_sidechain_first_peak_nm"]
            - summary["m3_1200"]["rdf_backbone_first_peak_nm"])
    ax.annotate(f"side-chain minus backbone\npeak separation:\n"
                f"Martini 2.1-E   {sep21*1000:.0f} pm\nMartini 3        {sep3*1000:.0f} pm",
                xy=(0.97, 0.55), xycoords="axes fraction", fontsize=8.8, color=INK,
                va="top", ha="right", bbox=dict(boxstyle="round,pad=0.35", fc=SURFACE, ec=GRID, lw=0.7, alpha=0.95))

    # --- (c) BB-BB bond length distribution ------------------------------
    ax = fig.add_subplot(gs[1, 0]); style(ax)
    ks = {"m21E_1200": 1250, "m21C_1200": 400, "m3_1200": 4000}
    bins = np.linspace(0.20, 0.50, 160)
    for key, label, colour, ls in SERIES:
        b = data[key]["bond_bb_bb"]
        h, e = np.histogram(b, bins=bins, density=True)
        ax.plot(0.5 * (e[1:] + e[:-1]), h, color=colour, ls=ls, lw=2.0,
                label=f"{label}   k = {ks[key]}")
    ax.axvline(0.35, color=INK2, lw=1.0, ls=":")
    ax.annotate("itp equilibrium\n0.350 nm", xy=(0.35, ax.get_ylim()[1] * 0.75),
                xytext=(6, 0), textcoords="offset points", color=INK2, fontsize=9)
    ax.set_xlabel("BB-BB bond length (nm)"); ax.set_ylabel("probability density")
    ax.set_title("(c)  Backbone bond stiffness  (validation)", color=INK, fontsize=11.5,
                 loc="left", pad=8)
    ax.legend(frameon=False, fontsize=9.5, labelcolor=INK2, loc="upper left")

    # --- (d) contact composition -----------------------------------------
    ax = fig.add_subplot(gs[1, 1]); style(ax)
    cats = ["SC-SC", "SC-BB", "BB-BB"]
    keys = ["f_SC_SC", "f_SC_BB", "f_BB_BB"]
    x = np.arange(len(cats)); w = 0.26
    for i, (key, label, colour, ls) in enumerate(SERIES):
        vals = [summary[key]["contacts"][k] for k in keys]
        bars = ax.bar(x + (i - 1) * w, vals, w * 0.92, color=colour, label=label,
                      edgecolor=SURFACE, linewidth=2.0)
        for b, v in zip(bars, vals):
            ax.annotate(f"{v:.3f}", xy=(b.get_x() + b.get_width() / 2, v),
                        xytext=(0, 3), textcoords="offset points",
                        ha="center", fontsize=8.5, color=INK2)
    ax.set_xticks(x); ax.set_xticklabels(cats)
    ax.set_ylabel("fraction of intermolecular contacts")
    ax.set_ylim(0, 0.92)
    ax.set_title("(d)  Contact-type composition  (0.65 nm cutoff)", color=INK,
                 fontsize=11.5, loc="left", pad=8)
    ax.legend(frameon=False, fontsize=9.5, labelcolor=INK2, loc="upper right")
    per_mol = "   ".join(
        f"{lab} {summary[k]['contacts']['contacts_per_molecule']:.1f}"
        for k, lab, *_ in SERIES)
    ax.annotate("Intermolecular contacts per molecule:\n" + per_mol,
                xy=(0.0, -0.115), xycoords="axes fraction", fontsize=9, color=INK, va="top")
    ax.annotate("Fractions are conditional on a contact existing. Martini 3 makes 20x fewer of them,\n"
                "so its composition describes transient encounters in solution, not packing in an aggregate.",
                xy=(0.0, -0.325), xycoords="axes fraction", fontsize=8.4, color=INK2)

    fig.suptitle("Martini 2.1 vs Martini 3 — unbiased 1200-FF trajectories, tail window "
                 "(20 frames from the last 125 ns of 1.25 µs)",
                 color=INK, fontsize=13, x=0.07, ha="left", y=0.965)
    fig.text(0.07, 0.022,
             "(a), (b): Martini 3 is dissolved over this window, so its peak HEIGHTS are not comparable with the two Martini 2.1 runs.\n"
             "The peak POSITIONS still report the preferred contact distance, which is what the separation in panel (b) contrasts.",
             fontsize=8.6, color=INK2, ha="left", va="bottom")
    out = here / "fig_D_unbiased.png"
    fig.savefig(out, dpi=170, facecolor=SURFACE)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()

