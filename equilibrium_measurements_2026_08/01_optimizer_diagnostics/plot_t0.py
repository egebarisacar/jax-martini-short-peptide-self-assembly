#!/usr/bin/env python3
"""plot_t0.py -- the three zero-cost diagnostics of the existing optimizer run."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

C1, C2, C3 = "#2a78d6", "#eb6834", "#1baf7a"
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


def main():
    here = Path(__file__).resolve().parent
    ap = json.loads((here / "t0_ap_numerator.json").read_text())
    cov = json.loads((here / "t0_gradient_support.json").read_text())
    neff_path = here.parents[1] / "output" / "phase8-ff50-prescreen-3Msteps-100iter" / "log" / "n_effs.txt"
    neffs = []
    for line in neff_path.read_text().splitlines():
        if "Array(" in line:
            neffs.append(float(line.split("Array(")[1].split(",")[0]))

    it = np.array([r["iteration"] for r in ap["series"]])
    num = np.array([r["numerator_used"] for r in ap["series"]])
    den = np.array([r["tail_mean_sasa"] for r in ap["series"]])
    ap_rep = np.array([r["ap_as_reported"] for r in ap["series"]])
    ap_fix = np.array([r["ap_fixed_numerator"] for r in ap["series"]])

    fig = plt.figure(figsize=(12.6, 8.6), facecolor=SURFACE)
    gs = fig.add_gridspec(2, 2, hspace=0.36, wspace=0.24,
                          left=0.07, right=0.98, top=0.885, bottom=0.19)

    # (a) the two SASA series
    ax = fig.add_subplot(gs[0, 0]); style(ax)
    ax.plot(it, num, color=C1, lw=2.0, marker="o", ms=4.5,
            label="numerator actually used\n(frame at 1.25 ns of THIS iteration)")
    ax.plot(it, den, color=C2, lw=2.0, ls="--", marker="s", ms=4.5,
            label="denominator (reweighted tail mean)")
    ax.axhline(ap["fixed_sasa0_nm2"], color=INK2, lw=1.2, ls=":")
    ax.annotate(f"dispersed start, measured once: {ap['fixed_sasa0_nm2']:.1f} nm$^2$",
                xy=(2, ap["fixed_sasa0_nm2"]), xytext=(0, 5), textcoords="offset points",
                fontsize=8.8, color=INK2)
    ax.set_xlabel("optimizer iteration"); ax.set_ylabel("peptide SASA (nm$^2$)")
    ax.set_ylim(0, 225)
    ax.set_title("(a)  Both ends of the AP ratio fall together", color=INK,
                 fontsize=11.5, loc="left", pad=8)
    ax.legend(frameon=False, fontsize=8.8, labelcolor=INK2, loc="lower left")

    # (b) AP as reported vs AP with a fixed numerator
    ax = fig.add_subplot(gs[0, 1]); style(ax)
    ax.axhspan(3.3, 3.8, color=C3, alpha=0.13)
    ax.annotate("AP target band 3.3-3.8", xy=(0.985, 3.55), xycoords=("axes fraction", "data"),
                fontsize=8.8, color=INK2, va="center", ha="right")
    ax.plot(it, ap_rep, color=C1, lw=2.0, marker="o", ms=4.5, label="AP as reported by the run")
    ax.plot(it, ap_fix, color=C2, lw=2.0, ls="--", marker="s", ms=4.5,
            label="AP with the fixed, literature-standard numerator")
    ax.axhline(1.0, color=INK2, lw=1.0, ls=":")
    ax.set_xlabel("optimizer iteration"); ax.set_ylabel("aggregation propensity")
    ax.set_ylim(0.6, 4.1)
    ax.set_title("(b)  The same trajectories, two numerators", color=INK,
                 fontsize=11.5, loc="left", pad=8)
    ax.legend(frameon=False, fontsize=8.8, labelcolor=INK2, loc="upper left")
    ax.annotate(f"{ap_fix[-1]:.2f}", xy=(it[-1], ap_fix[-1]), xytext=(-6, 8),
                textcoords="offset points", color=C2, fontsize=10, fontweight="bold", ha="right")
    ax.annotate(f"{ap_rep[-1]:.2f}", xy=(it[-1], ap_rep[-1]), xytext=(-6, -14),
                textcoords="offset points", color=C1, fontsize=10, fontweight="bold", ha="right")

    # (c) N_eff
    ax = fig.add_subplot(gs[1, 0]); style(ax)
    n = len(neffs)
    ax.plot(np.arange(n), neffs, color=C1, lw=1.8)
    ax.axhline(30, color=INK2, lw=1.0, ls=":")
    ax.annotate("N = 30 reference states (the maximum)", xy=(0.985, 30),
                xycoords=("axes fraction", "data"), xytext=(0, 6),
                textcoords="offset points", fontsize=8.8, color=INK2, ha="right")
    ax.axhline(27, color=C2, lw=1.2, ls="--")
    ax.annotate("resample threshold 0.90 N — never reached, so all 28 resamples\n"
                "were triggered by the iteration counter, not by the weights",
                xy=(0.015, 27), xycoords=("axes fraction", "data"), xytext=(0, -8),
                textcoords="offset points", fontsize=8.8, color=C2, va="top")
    ax.set_ylim(25.2, 30.7)
    ax.set_xlabel("optimizer iteration"); ax.set_ylabel("effective sample size $N_{eff}$")
    ax.set_title("(c)  $N_{eff}$ never falls — the weights stay uniform", color=INK,
                 fontsize=11.5, loc="left", pad=8)

    # (d) gradient support
    ax = fig.add_subplot(gs[1, 1]); style(ax)
    r = [x for x in cov if x["tag"].startswith("iter95")][0]
    obs = ["SASA", "asphericity_swm", "sphericity_swm", "radial_std_swm",
           "extent_fraction", "dominant_fraction"]
    nice = ["SASA\n(drives AP)", "asphericity", "sphericity", "radial std",
            "ADI extent", "dominant\nfraction"]
    groups = r["groups"]
    x = np.arange(len(obs)); w = 0.26
    for i, (g, colour) in enumerate(zip(groups, (C1, C2, C3))):
        vals = [abs(r["covariance"][o][g]["corr"]) for o in obs]
        bars = ax.bar(x + (i - 1) * w, vals, w * 0.92, color=colour,
                      label=g, edgecolor=SURFACE, linewidth=2.0)
        for b, v in zip(bars, vals):
            ax.annotate(f"{v:.2f}", xy=(b.get_x() + b.get_width() / 2, v),
                        xytext=(0, 3), textcoords="offset points",
                        ha="center", fontsize=8, color=INK2)
    ax.set_xticks(x); ax.set_xticklabels(nice, fontsize=8.6)
    ax.set_ylabel("| correlation with group energy $U_g$ |")
    ax.set_ylim(0, 1.08)
    ax.axhline(0.5, color=INK2, lw=1.0, ls=":")
    ax.set_title("(d)  Gradient support: $d\\langle O\\rangle/ds_g = -\\beta\\,Cov(O, U_g)$",
                 color=INK, fontsize=11.5, loc="left", pad=8)
    ax.legend(frameon=False, fontsize=8.8, labelcolor=INK2, loc="upper right", ncol=1)
    ax.annotate("AP's observable is strongly coupled to every trainable group.\n"
                "Every morphology axis — the ones the loss is built on — is not.",
                xy=(0.0, -0.235), xycoords="axes fraction", fontsize=8.8, color=INK, va="top")

    fig.suptitle("T0 — three diagnostics of the existing 50-FF optimizer run, "
                 "computed from data already on disk",
                 color=INK, fontsize=13, x=0.07, ha="left", y=0.955)
    fig.text(0.07, 0.022,
             "Run: output/phase8-ff50-prescreen-3Msteps-100iter (100 iterations, 28 reference resamples, 30 reference states each). "
             "Panels (a)-(c) use every resample;\n(d) uses the iteration-95 reference trajectory, recomputed with the fork's own "
             "compute_group_base_energies and observables/shape.py.",
             fontsize=8.4, color=INK2, ha="left", va="bottom")
    out = here / "fig_01_optimizer_diagnostics.png"
    fig.savefig(out, dpi=170, facecolor=SURFACE)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
