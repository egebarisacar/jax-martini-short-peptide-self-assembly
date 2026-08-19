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
import textwrap
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PAL = ["#2a78d6", "#eb6834", "#1baf7a"]
LS = ["-", "--", "-."]
INK, INK2, GRID, SURFACE = "#0b0b0b", "#52514e", "#d9d8d4", "#fcfcfb"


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


def read_hist(path: Path):
    cols = []
    for line in Path(path).read_text().splitlines():
        if line.startswith(("#", "@")):
            continue
        parts = line.split()
        if len(parts) >= 2:
            cols.append([float(v) for v in parts])
    arr = np.array(cols)
    return arr[:, 0], arr[:, 1:]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dir", required=True, help="dir holding pmf_<label>.npz / .json")
    p.add_argument("--labels", required=True, help="comma-separated labels")
    p.add_argument("--names", required=True, help="comma-separated display names")
    p.add_argument("--title", required=True)
    p.add_argument("--xlabel", default="centre-to-centre distance (nm)")
    p.add_argument("--reference-note", default="")
    p.add_argument("--out", required=True)
    a = p.parse_args()

    d = Path(a.dir).resolve()
    labels = a.labels.split(",")
    names = a.names.split(",")

    fig = plt.figure(figsize=(13.2, 4.7), facecolor=SURFACE)
    gs = fig.add_gridspec(1, 3, wspace=0.26, left=0.06, right=0.985, top=0.80, bottom=0.30)

    ax1 = fig.add_subplot(gs[0, 0]); style(ax1)
    ax2 = fig.add_subplot(gs[0, 1]); style(ax2)
    ax3 = fig.add_subplot(gs[0, 2]); style(ax3)

    depth_lines = []
    for i, (lab, name) in enumerate(zip(labels, names)):
        npz = d / f"pmf_{lab}.npz"
        js = d / f"pmf_{lab}.json"
        if not npz.exists():
            print(f"[plot] missing {npz}, skipping")
            continue
        z = np.load(npz)
        meta = json.loads(js.read_text())
        r, w_jac, w_raw, err = z["r"], z["w_jac"], z["w_raw"], z["err"]
        c, ls = PAL[i % len(PAL)], LS[i % len(LS)]

        ax1.plot(r, w_jac, color=c, ls=ls, lw=2.2, label=name)
        if np.any(err > 0):
            ax1.fill_between(r, w_jac - err, w_jac + err, color=c, alpha=0.18, linewidth=0)
        ax2.plot(r, w_raw, color=c, ls=ls, lw=2.2, label=name)

        edge = "  [inner edge: lower bound]" if meta.get("minimum_at_inner_edge") else ""
        e = meta.get("w_min_err_kJ_per_mol")
        err_s = f" +/- {e:.2f}" if e else ""
        depth_lines.append(f"{name}: {meta['w_min_depth_kJ_per_mol']:.2f}{err_s} kJ/mol "
                           f"({meta['w_min_depth_kT']:.2f} kT) at {meta['w_min_r_nm']:.3f} nm{edge}")
        ax1.plot([meta["w_min_r_nm"]], [-meta["w_min_depth_kJ_per_mol"]], marker="o", ms=8,
                 color=c, markeredgecolor=SURFACE, markeredgewidth=2, zorder=5)
        # shade the region excluded from the minimum search
        if "trusted" in z:
            tr = z["trusted"].astype(bool)
            if (~tr).any():
                for ax in (ax1, ax2):
                    lo = r[tr].min(); hi = r[tr].max()
                    ax.axvspan(r.min(), lo, color=INK2, alpha=0.07, lw=0)
                    ax.axvspan(hi, r.max(), color=INK2, alpha=0.07, lw=0)

        hist = d / f"histo_{lab}.xvg"
        if hist.exists() and i == 0:
            hr, hy = read_hist(hist)
            for j in range(hy.shape[1]):
                ax3.plot(hr, hy[:, j], color=c, lw=0.9, alpha=0.65)
            ax3.set_title(f"(c)  Window overlap — {name}", color=INK, fontsize=11,
                          loc="left", pad=8)

    ax1.axhline(0, color=INK2, lw=1.0, ls=":")
    ax1.set_xlabel(a.xlabel)
    ax1.set_ylabel("association free energy (kJ/mol)")
    ax1.set_title("(a)  With Jacobian correction $W(r)+2k_BT\\ln r$", color=INK,
                  fontsize=11, loc="left", pad=8)
    ax1.legend(frameon=False, fontsize=9.5, labelcolor=INK2, loc="lower right")

    ax2.axhline(0, color=INK2, lw=1.0, ls=":")
    ax2.set_xlabel(a.xlabel); ax2.set_ylabel("raw PMF $W(r)$ (kJ/mol)")
    ax2.set_title("(b)  Raw PMF (no Jacobian)", color=INK, fontsize=11, loc="left", pad=8)
    ax2.legend(frameon=False, fontsize=9.5, labelcolor=INK2, loc="upper right")

    ax3.set_xlabel(a.xlabel); ax3.set_ylabel("counts")

    fig.suptitle(a.title, color=INK, fontsize=13, x=0.06, ha="left", y=0.945)
    note = "Well depth of w(r):  " + "      ".join(depth_lines)
    note += "\nShaded bands are excluded from the minimum search: gmx wham's outermost bins are edge artifacts, "\
            "and w(r) is only referenced where it is genuinely flat."
    if a.reference_note:
        note += "\n" + "\n".join(textwrap.wrap(a.reference_note, 165))
    fig.text(0.06, 0.02, note, fontsize=8.8, color=INK, ha="left", va="bottom")
    fig.savefig(a.out, dpi=170, facecolor=SURFACE)
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()

