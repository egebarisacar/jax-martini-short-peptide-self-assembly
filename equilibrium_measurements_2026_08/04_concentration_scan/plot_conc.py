#!/usr/bin/env python3
"""SUPERSEDED -- do not run.

This script produced a MULTI-PANEL figure. Every result it drew is now a separate
single-quantity figure in equilibrium_measurements_2026_08/figures/, produced by make_figures.py,
because one PNG must contain exactly one plot. Kept only as a record of how the
first pass was made; its output files have been deleted.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

FF_COLOUR = {"m21E": "#2a78d6", "m3": "#1baf7a"}
FF_NAME = {"m21E": "Martini 2.1-E", "m3": "Martini 3"}
START_STYLE = {"dispersed": dict(ls="-", marker="o", mfc=None),
               "seeded":    dict(ls="--", marker="s", mfc="none")}
INK, INK2, GRID, SURFACE = "#0b0b0b", "#52514e", "#d9d8d4", "#fcfcfb"
DRIFT_CUT = 0.15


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


def series(rows, ff, start, key):
    sel = sorted([r for r in rows if r["ff"] == ff and r["start"] == start],
                 key=lambda r: r["concentration_mM"])
    x = np.array([r["concentration_mM"] for r in sel])
    y = np.array([r["tail_mean"][key] for r in sel])
    e = np.array([r["tail_mean"][key + "_sd"] for r in sel])
    d = np.array([r["plateau"][key]["rel_drift"] for r in sel])
    return x, y, e, d


def draw(ax, x, y, e, colour, start, label, drift=None):
    st = START_STYLE[start]
    ax.errorbar(x, y, yerr=e, color=colour, ls=st["ls"], lw=2.0, marker=st["marker"],
                ms=6.5, capsize=3, label=label,
                markerfacecolor=SURFACE if st["mfc"] == "none" else colour,
                markeredgecolor=colour, markeredgewidth=1.6)
    if drift is not None:
        bad = np.isfinite(drift) & (drift > DRIFT_CUT)
        if bad.any():
            ax.plot(x[bad], y[bad], marker="o", ms=14, mfc="none", mec=INK2,
                    mew=1.3, ls="none", zorder=6)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results", default="conc_results.json")
    p.add_argument("--csat", default="csat.json")
    p.add_argument("--out", default="fig_B_concentration.png")
    p.add_argument("--timeseries-N", type=int, default=120)
    a = p.parse_args()

    rows = json.loads(Path(a.results).read_text())
    ffs = [f for f in ("m21E", "m3") if any(r["ff"] == f for r in rows)]

    fig = plt.figure(figsize=(13.2, 8.9), facecolor=SURFACE)
    gs = fig.add_gridspec(2, 2, hspace=0.38, wspace=0.24,
                          left=0.075, right=0.98, top=0.885, bottom=0.145)

    # --- Row 1: one panel per force field -------------------------------
    for j, ff in enumerate(ffs):
        ax = fig.add_subplot(gs[0, j]); style(ax)
        for start in ("dispersed", "seeded"):
            x, y, e, d = series(rows, ff, start, "largest_cluster_fraction")
            draw(ax, x, y, e, FF_COLOUR[ff], start, f"{start} start", d)
        ax.set_xscale("log"); ax.set_ylim(-0.05, 1.12)
        ax.set_xlabel("FF concentration (mM)")
        ax.set_ylabel("largest-cluster fraction")
        ax.set_title(f"({'ab'[j]})  {FF_NAME[ff]}", color=INK, fontsize=11.5, loc="left", pad=8)
        ax.legend(frameon=False, fontsize=9.5, labelcolor=INK2, loc="center right")
        xd, yd, _, _ = series(rows, ff, "dispersed", "largest_cluster_fraction")
        xs, ys, _, _ = series(rows, ff, "seeded", "largest_cluster_fraction")
        if len(xd) == len(xs) and len(xd):
            ax.annotate(f"largest hysteresis gap: {np.max(np.abs(ys - yd)):.2f}",
                        xy=(0.03, 0.96), xycoords="axes fraction",
                        fontsize=9.5, color=INK, va="top", fontweight="bold")

    # --- Row 2a: free monomer -------------------------------------------
    ax = fig.add_subplot(gs[1, 0]); style(ax)
    for ff in ffs:
        for start in ("dispersed", "seeded"):
            x, y, e, _ = series(rows, ff, start, "c_free_mM")
            draw(ax, x, np.maximum(y, 0.2), np.minimum(e, y * 0.9),
                 FF_COLOUR[ff], start, f"{FF_NAME[ff]}, {start}")
    lim = np.array([5.0, 700.0])
    ax.plot(lim, lim, color=INK2, lw=1.0, ls=":")
    ax.annotate("all free monomer", xy=(70, 88), fontsize=8.6, color=INK2,
                rotation=30, ha="center", va="bottom")
    try:
        cs = json.loads(Path(a.csat).read_text())
        for ff, va in (("m21E", "top"), ("m3", "bottom")):
            v = cs["by_force_field"][ff]["c_sat_mM"]
            sym = {"upper": r"$\leq$", "lower": r"$\geq$", "resolved": "="}[
                cs["by_force_field"][ff]["c_sat_bound_direction"]]
            ax.axhline(v, color=FF_COLOUR[ff], lw=1.2, ls=":")
            ax.annotate(rf"$c_{{sat}}$ {sym} {v:.1f} mM",
                        xy=(0.985 if ff == "m3" else 0.015, v),
                        xycoords=("axes fraction", "data"),
                        xytext=(0, 5 if va == "bottom" else -13), textcoords="offset points",
                        ha="right" if ff == "m3" else "left", va="bottom", fontsize=9,
                        color=FF_COLOUR[ff], fontweight="bold")
        ax.annotate(rf"$\Delta\Delta G_{{transfer}} \geq$ "
                    rf"{cs['delta_delta_G_transfer_kJ_per_mol']:.1f} kJ/mol "
                    rf"({cs['delta_delta_G_transfer_kT']:.1f} $k_BT$)",
                    xy=(0.34, 0.955), xycoords="axes fraction", fontsize=10, color=INK,
                    fontweight="bold", va="top")
    except FileNotFoundError:
        pass
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlim(6, 800); ax.set_ylim(0.25, 900)
    ax.set_xlabel("total FF concentration (mM)")
    ax.set_ylabel("free monomer concentration (mM)")
    ax.set_title("(c)  Free monomer — the plateau is $c_{sat}$", color=INK,
                 fontsize=11.5, loc="left", pad=8)
    # No legend here: colour is already keyed by the panel titles of (a) and (b),
    # and a four-entry box collides with the data. A compact style key instead.
    ax.annotate("filled + solid = dispersed start\nopen + dashed = seeded start",
                xy=(0.985, 0.40), xycoords="axes fraction", fontsize=8.6, color=INK2,
                va="bottom", ha="right")
    for ff, dy in (("m21E", 0.0), ("m3", -0.062)):
        ax.annotate(FF_NAME[ff], xy=(0.025, 0.975 + dy), xycoords="axes fraction",
                    ha="left", va="top", fontsize=9.5, color=FF_COLOUR[ff], fontweight="bold")

    # --- Row 2b: time series --------------------------------------------
    ax = fig.add_subplot(gs[1, 1]); style(ax)
    for ff in ffs:
        for start in ("dispersed", "seeded"):
            m = [r for r in rows if r["ff"] == ff and r["start"] == start
                 and r["n_molecules"] == a.timeseries_N]
            if not m:
                continue
            r = m[0]
            ax.plot(r["t_ns"], r["largest_cluster_fraction"], color=FF_COLOUR[ff],
                    ls=START_STYLE[start]["ls"], lw=1.8,
                    label=f"{FF_NAME[ff]}, {start}")
    ax.set_ylim(-0.05, 1.12)
    ax.set_xlabel("time (ns)"); ax.set_ylabel("largest-cluster fraction")
    ax.set_title(f"(d)  Time series at N = {a.timeseries_N} (~75 mM)",
                 color=INK, fontsize=11.5, loc="left", pad=8)
    ax.annotate("neither Martini 2.1-E curve has converged", xy=(0.03, 0.80),
                xycoords="axes fraction", fontsize=9, color=INK, va="top")
    ax.legend(frameon=False, fontsize=8.4, labelcolor=INK2, loc="lower right")

    fig.suptitle("Concentration scan — 14 nm box, 200 ns per point, every concentration run from "
                 "a dispersed AND a preformed-aggregate start",
                 color=INK, fontsize=13, x=0.075, ha="left", y=0.955)
    fig.text(0.075, 0.022,
             "Colour is the force field and line style is the starting state, in every panel. "
             "The gap between the two starts is hysteresis: what a fixed-length run\n"
             "from a random start cannot see, measured rather than argued. Grey rings mark points still "
             "drifting by more than 15 % over their second half, i.e. not\nconverged even at 200 ns. "
             "In (c), error bars are clipped at the plotted floor and one free monomer in this box is 0.65 mM.",
             fontsize=8.8, color=INK2, ha="left", va="bottom")
    fig.savefig(a.out, dpi=170, facecolor=SURFACE)
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()

