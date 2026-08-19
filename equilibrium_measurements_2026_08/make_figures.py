#!/usr/bin/env python3
"""
make_figures.py -- one figure per result, each showing a single quantity.

Every figure is a single axes. Where several curves appear together it is because
they are the SAME quantity measured under different conditions, which is the only
case in which putting them on one axes helps rather than hides.

Encoding, identical in every figure:
    colour        Martini 2.1-E  blue   #2a78d6
                  Martini 2.1-C  orange #eb6834
                  Martini 3      aqua   #1baf7a
    line style    solid  = dispersed start / free / as-reported
                  dashed = seeded start / restrained / corrected
Every figure carries axis names with units, a legend whenever more than one series
is drawn, a title stating what is plotted, and a one-line provenance note.

Colours are slots 1-3 of the reference categorical palette, used in fixed order.
"""

from __future__ import annotations

import json
import textwrap
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent

# Each figure is written into the folder of the task that produced it, so a task
# directory is self-contained: inputs, scripts, data and plots together. The
# prefix of the figure name decides where it lands.
FIG_DIRS = [
    ("P1-", "01_optimizer_diagnostics"),
    ("T0-", "01_optimizer_diagnostics"),
    ("D-",  "02_unbiased_comparison"),
    ("A-",  "03_dimer_free_energy"),
    ("B-",  "04_concentration_scan"),
    ("C1",  "05_assembly_free_energy"),
    ("C2-", "05_assembly_free_energy"),
    ("M-",  "05_assembly_free_energy"),
    ("R-",  "06_atomistic_replication"),
    ("S-",  "07_summary"),
    ("AL-", "08_assembly_alternatives"),
    ("PL-", "09_rg_umbrella_plumed"),
]


def out_dir(name):
    for prefix, task in FIG_DIRS:
        if name.startswith(prefix):
            d = HERE / task / "figures"
            d.mkdir(parents=True, exist_ok=True)
            return d
    raise KeyError(f"no task folder registered for figure {name!r}")

M21E, M21C, M3 = "#2a78d6", "#eb6834", "#1baf7a"
NAME = {"m21E": "Martini 2.1-E", "m21C": "Martini 2.1-C", "m3": "Martini 3"}
COL = {"m21E": M21E, "m21C": M21C, "m3": M3}
INK, INK2, GRID, SURFACE = "#0b0b0b", "#52514e", "#d9d8d4", "#fcfcfb"
KT = 2.519282173254           # kJ/mol at 303 K


def new_fig(w=7.6, h=5.2):
    fig, ax = plt.subplots(figsize=(w, h), facecolor=SURFACE)
    ax.set_facecolor(SURFACE)
    ax.grid(True, color=GRID, linewidth=0.6, alpha=0.9)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=10)
    ax.xaxis.label.set_color(INK)
    ax.yaxis.label.set_color(INK)
    return fig, ax


def finish(fig, ax, name, title, note=None, subtitle=None):
    """Title, axes, legend -- nothing else.

    The provenance note and the one-line reading that used to sit on every figure
    are gone on purpose: these figures are shown in a talk, and the speaker says
    those sentences out loud. They survive as arguments so the call sites stay
    self-documenting, and they are collected into SPEAKER_NOTES.md instead.
    """
    ax.set_title(title, color=INK, fontsize=13.5, loc="left", pad=10)
    fig.tight_layout()
    p = out_dir(name) / f"{name}.png"
    fig.savefig(p, dpi=170, facecolor=SURFACE)
    plt.close(fig)
    print(f"  {p.relative_to(HERE)}")


# ----------------------------------------------------------------------------
# P1 -- the sampling objection, measured on the optimizer's own reference frames
# ----------------------------------------------------------------------------
def sampling_figures():
    """DiffTRe reweights frames drawn from a reference ensemble, which is only an
    estimate of anything if those frames are a sample of the force field's
    Boltzmann distribution. These two figures test that, and the interesting part
    is that they disagree: the local test passes and the global one fails."""
    D = HERE / "01_optimizer_diagnostics"
    ap = json.loads((D / "t0_ap_numerator.json").read_text())
    it = np.array([r["iteration"] for r in ap["series"]])
    den = np.array([r["tail_mean_sasa"] for r in ap["series"]])

    # ---- P1-1: the system never reaches a stationary state ----
    fig, ax = new_fig(7.8, 5.2)
    ax.plot(it, den, color=M21E, lw=2.2, marker="o", ms=5.5, mec=SURFACE, mew=1.4,
            label="reweighted tail-mean peptide SASA")
    ax.annotate(f"{den[0]:.0f} nm²", xy=(it[0], den[0]), xytext=(8, 8),
                textcoords="offset points", fontsize=10.5, color=INK, fontweight="bold")
    ax.annotate(f"{den[-1]:.0f} nm²", xy=(it[-1], den[-1]), xytext=(-8, -20),
                textcoords="offset points", fontsize=10.5, color=INK, fontweight="bold",
                ha="right")
    ax.set_xlabel("optimizer iteration  (28 reference resamples over 100 iterations)")
    ax.set_ylabel("peptide SASA of the reference ensemble  (nm²)")
    ax.set_ylim(0, 210)
    ax.legend(frameon=False, fontsize=9.5, labelcolor=INK2, loc="lower left")
    finish(fig, ax, "P1-1_no_stationary_state",
           "The reference ensemble never settles anywhere",
           "Source: output/phase8-ff50-prescreen-3Msteps-100iter. Each resample runs 3×10⁶ steps "
           "at 25 fs = 75 ns and warm-starts from the previous iteration's last frame, so the 28 "
           "resamples are one continuous 2.1 µs relaxation. Each point is the reweighted mean over "
           "that iteration's reference frames.",
           "It is still falling at iteration 95 — so no iteration ever sampled a converged state")

    # ---- P1-2: why the problem is invisible from inside one window ----
    eq = json.loads((D / "t0_equilibration.json").read_text())
    rows = eq["per_iteration"]
    x = np.array([r["iteration"] for r in rows])
    z = np.array([r["observables"]["SASA"]["drift_z"] for r in rows])
    fig, ax = new_fig(7.8, 5.2)
    ax.axhspan(-2, 2, color=GRID, alpha=0.75, lw=0)
    ax.annotate("inside this band a split-half test calls the window 'equilibrated'",
                xy=(0.985, -1.80), xycoords=("axes fraction", "data"), ha="right",
                fontsize=9.5, color=INK2)
    ok = np.abs(z) < 2
    ax.scatter(x[ok], z[ok], s=64, color=M21E, edgecolor=SURFACE, linewidth=1.4, zorder=3,
               label=f"passes the local test  ({ok.sum()} of {len(z)})")
    ax.scatter(x[~ok], z[~ok], s=64, color=M21C, edgecolor=SURFACE, linewidth=1.4, zorder=3,
               label=f"fails the local test  ({(~ok).sum()} of {len(z)})")
    ax.axhline(0, color=INK2, lw=0.9, ls=":")
    ax.set_xlabel("optimizer iteration")
    ax.set_ylabel("within-window drift of SASA  (standard errors, first half vs second)")
    ax.legend(frameon=False, fontsize=9.5, labelcolor=INK2, loc="upper right")
    finish(fig, ax, "P1-2_local_test_is_blind",
           "Each individual window looks equilibrated — and that is the trap",
           "Source: all 28 retained reference trajectories, 31 frames each, at FIXED parameters, "
           "so the equilibrium distribution is not moving within a window. Frames inside a window "
           "are correlated, which understates the standard error and makes this test conservative "
           "in the direction of calling things equilibrated.",
           "Median |z| = 0.79. A 75 ns window cannot resolve a drift whose timescale is the whole run")


# ----------------------------------------------------------------------------
# T0 -- diagnostics of the existing optimizer run
# ----------------------------------------------------------------------------
def t0_figures():
    ap = json.loads((HERE / "01_optimizer_diagnostics" / "t0_ap_numerator.json").read_text())
    cov = json.loads((HERE / "01_optimizer_diagnostics" / "t0_gradient_support.json").read_text())
    it = np.array([r["iteration"] for r in ap["series"]])
    num = np.array([r["numerator_used"] for r in ap["series"]])
    den = np.array([r["tail_mean_sasa"] for r in ap["series"]])
    rep = np.array([r["ap_as_reported"] for r in ap["series"]])
    fix = np.array([r["ap_fixed_numerator"] for r in ap["series"]])
    src = "Source: output/phase8-ff50-prescreen-3Msteps-100iter (50 FF, 100 iterations, 28 reference resamples)."

    # T0-1 the two SASA series
    fig, ax = new_fig()
    ax.plot(it, num, color=M21E, lw=2.0, marker="o", ms=5,
            label="AP numerator actually used\n(frame at 1.25 ns of each iteration's own run)")
    ax.plot(it, den, color=M21C, lw=2.0, ls="--", marker="s", ms=5,
            label="AP denominator (reweighted tail mean)")
    ax.axhline(ap["fixed_sasa0_nm2"], color=INK2, lw=1.3, ls=":")
    ax.annotate(f"dispersed start, measured once: {ap['fixed_sasa0_nm2']:.1f} nm²",
                xy=(0.5, ap["fixed_sasa0_nm2"]), xytext=(0, 6), textcoords="offset points",
                fontsize=9, color=INK2)
    ax.set_xlabel("optimizer iteration"); ax.set_ylabel("peptide SASA  (nm²)")
    ax.set_ylim(0, 230)
    ax.legend(frameon=False, fontsize=9, labelcolor=INK2, loc="lower left")
    finish(fig, ax, "T0-1_sasa_numerator_and_denominator",
           "Both ends of the aggregation-propensity ratio fall together",
           src, "The numerator is not fixed: it condenses along with the system, by a factor of 2.6")

    # T0-2 AP two ways
    fig, ax = new_fig()
    ax.axhspan(3.3, 3.8, color=M3, alpha=0.13)
    ax.annotate("AP target band 3.3 – 3.8", xy=(0.98, 3.55), xycoords=("axes fraction", "data"),
                ha="right", va="center", fontsize=9, color=INK2)
    ax.plot(it, rep, color=M21E, lw=2.0, marker="o", ms=5, label="AP as reported by the run")
    ax.plot(it, fix, color=M21C, lw=2.0, ls="--", marker="s", ms=5,
            label="AP recomputed with a fixed numerator")
    ax.axhline(1.0, color=INK2, lw=1.0, ls=":")
    for y, c, dy in ((fix[-1], M21C, 10), (rep[-1], M21E, -16)):
        ax.annotate(f"{y:.2f}", xy=(it[-1], y), xytext=(-8, dy), textcoords="offset points",
                    color=c, fontsize=11, fontweight="bold", ha="right")
    ax.set_xlabel("optimizer iteration"); ax.set_ylabel("aggregation propensity  (dimensionless)")
    ax.set_ylim(0.6, 4.15)
    ax.legend(frameon=False, fontsize=9.5, labelcolor=INK2, loc="upper left")
    finish(fig, ax, "T0-2_aggregation_propensity_two_numerators",
           "The same trajectories, scored with two different numerators",
           src, "The run buried 62 % of its peptide surface area while reporting AP ≈ 1.0")

    # T0-3 N_eff
    neff = []
    for line in (HERE.parent / "output" / "phase8-ff50-prescreen-3Msteps-100iter" /
                 "log" / "n_effs.txt").read_text().splitlines():
        if "Array(" in line:
            neff.append(float(line.split("Array(")[1].split(",")[0]))
    fig, ax = new_fig()
    ax.plot(np.arange(len(neff)), neff, color=M21E, lw=1.8, label="effective sample size")
    ax.axhline(30, color=INK2, lw=1.1, ls=":")
    ax.annotate("N = 30 reference states (the maximum)", xy=(0.98, 30),
                xycoords=("axes fraction", "data"), xytext=(0, 6),
                textcoords="offset points", ha="right", fontsize=9, color=INK2)
    ax.axhline(27, color=M21C, lw=1.4, ls="--", label="resample threshold, 0.90 N")
    ax.set_ylim(25.5, 30.8)
    ax.set_xlabel("optimizer iteration")
    ax.set_ylabel("effective sample size $N_{eff}$  (number of frames)")
    ax.legend(frameon=False, fontsize=9.5, labelcolor=INK2, loc="lower left")
    finish(fig, ax, "T0-3_effective_sample_size",
           "The effective sample size never falls below its resample threshold",
           src, "All 28 resamples were triggered by the iteration counter, not by the weights")

    # T0-4 gradient support
    r = [x for x in cov if x["tag"].startswith("iter95")][0]
    obs = ["SASA", "asphericity_swm", "sphericity_swm", "radial_std_swm",
           "extent_fraction", "dominant_fraction"]
    nice = ["SASA\n(drives AP)", "asphericity", "sphericity", "radial\nstd",
            "ADI\nextent", "dominant\nfraction"]
    fig, ax = new_fig(8.4, 5.2)
    x = np.arange(len(obs)); w = 0.26
    for i, (g, c) in enumerate(zip(r["groups"], (M21E, M21C, M3))):
        v = [abs(r["covariance"][o][g]["corr"]) for o in obs]
        b = ax.bar(x + (i - 1) * w, v, w * 0.9, color=c, label=g,
                   edgecolor=SURFACE, linewidth=2)
        for bb, vv in zip(b, v):
            ax.annotate(f"{vv:.2f}", xy=(bb.get_x() + bb.get_width() / 2, vv),
                        xytext=(0, 3), textcoords="offset points", ha="center",
                        fontsize=8.4, color=INK2)
    ax.set_xticks(x); ax.set_xticklabels(nice, fontsize=9)
    ax.set_ylabel(r"$|\,\mathrm{corr}(O,\;U_g)\,|$  (dimensionless)")
    ax.set_xlabel("observable")
    ax.set_ylim(0, 1.1)
    ax.legend(frameon=False, fontsize=9.5, labelcolor=INK2, loc="upper right",
              title="trainable ε group", title_fontsize=9)
    finish(fig, ax, "T0-4_gradient_support",
           r"Gradient support:  $d\langle O\rangle/ds_g = -\beta\,\mathrm{Cov}(O, U_g)$",
           src + "  Iteration-95 reference trajectory, 31 frames.",
           "Only the observable behind AP is coupled to the parameters; every morphology axis is not")


# ----------------------------------------------------------------------------
# D -- Martini 2.1 vs Martini 3 on the unbiased 1200-FF trajectories
# ----------------------------------------------------------------------------
def d_figures():
    S = {r["label"]: r for r in
         json.loads((HERE / "02_unbiased_comparison" / "D_summary_unbiased.json").read_text())}
    Z = {k: np.load(HERE / "02_unbiased_comparison" / f"D_{k}.npz")
         for k in ("m21E_1200", "m21C_1200", "m3_1200")}
    ser = [("m21E_1200", "m21E", "-"), ("m21C_1200", "m21C", "--"), ("m3_1200", "m3", "-.")]
    src = ("Source: three unbiased 1200-FF trajectories, 24.5 nm box, 20 frames from the last "
           "125 ns of 1.25 µs. Intermolecular pairs only.")

    for key, gk, ylab, fname, title, sub in (
        ("g_sc", "rdf_sidechain_first_peak_nm",
         "normalised $g(r)$, side-chain centres  (peak = 1)",
         "D-1_rdf_sidechain", "Side-chain packing distance",
         "Martini 3's side chains prefer to sit 80 pm closer together than Martini 2.1's"),
        ("g_bb", "rdf_backbone_first_peak_nm",
         "normalised $g(r)$, backbone beads  (peak = 1)",
         "D-2_rdf_backbone", "Backbone packing distance",
         "The backbone distance is almost the same in both force fields"),
    ):
        fig, ax = new_fig()
        for lab, ff, ls in ser:
            r, g = Z[lab]["r"], Z[lab][key]
            # Each curve is scaled by its own maximum inside the plotted window,
            # so all three peak at 1. Martini 3 is dissolved in these runs, so
            # its g(r) amplitude reflects how little structure there is, not
            # where the structure sits -- and only the position is comparable.
            # Normalising says that in the axis rather than in a caveat.
            win = (r >= 0.3) & (r <= 1.5)
            ax.plot(r, g / g[win].max(), color=COL[ff], ls=ls, lw=2.1,
                    label=f"{NAME[ff]}   first peak {S[lab][gk]:.3f} nm")
            ax.axvline(S[lab][gk], color=COL[ff], ls=":", lw=1.0, alpha=0.5)
        ax.set_xlim(0.3, 1.5); ax.set_ylim(0, 1.08)
        ax.set_xlabel("separation  (nm)"); ax.set_ylabel(ylab)
        ax.legend(frameon=False, fontsize=9.5, labelcolor=INK2, loc="upper right")
        finish(fig, ax, fname, title,
               src + "  Each curve is normalised to its own maximum over the plotted range, so "
                     "all three peak at 1: Martini 3 is dissolved here, so its peak HEIGHT is not "
                     "comparable and only the peak POSITION is.", sub)

    # D-3 peak separation (the derived headline)
    fig, ax = new_fig(6.6, 5.0)
    labs = ["m21E_1200", "m21C_1200", "m3_1200"]
    sep = [(S[l]["rdf_sidechain_first_peak_nm"] - S[l]["rdf_backbone_first_peak_nm"]) * 1000
           for l in labs]
    b = ax.bar(range(3), sep, 0.55, color=[COL["m21E"], COL["m21C"], COL["m3"]],
               edgecolor=SURFACE, linewidth=2)
    for bb, v in zip(b, sep):
        ax.annotate(f"{v:.0f} pm", xy=(bb.get_x() + bb.get_width() / 2, v), xytext=(0, 4),
                    textcoords="offset points", ha="center", fontsize=11,
                    fontweight="bold", color=INK)
    ax.set_xticks(range(3)); ax.set_xticklabels([NAME["m21E"], NAME["m21C"], NAME["m3"]])
    ax.set_ylabel("side-chain peak minus backbone peak  (pm)")
    ax.set_xlabel("force field"); ax.set_ylim(0, 130)
    finish(fig, ax, "D-3_peak_separation",
           "How far the side-chain shell sits outside the backbone shell",
           src, "The 110 pm separation of Martini 2.1 collapses to 20 pm in Martini 3")

    # D-4 bond length distribution
    fig, ax = new_fig()
    k = {"m21E_1200": 1250, "m21C_1200": 400, "m3_1200": 4000}
    bins = np.linspace(0.20, 0.50, 160)
    for lab, ff, ls in ser:
        h, e = np.histogram(Z[lab]["bond_bb_bb"], bins=bins, density=True)
        ax.plot(0.5 * (e[1:] + e[:-1]), h, color=COL[ff], ls=ls, lw=2.1,
                label=f"{NAME[ff]}   k = {k[lab]} kJ mol⁻¹ nm⁻²   "
                      f"s.d. {S[lab]['bond_BB_BB_nm']['std']*1000:.1f} pm")
    ax.axvline(0.35, color=INK2, lw=1.1, ls=":")
    ax.annotate("topology equilibrium\n0.350 nm", xy=(0.352, ax.get_ylim()[1] * 0.80),
                fontsize=9, color=INK2)
    ax.set_xlabel("backbone–backbone bond length  (nm)")
    ax.set_ylabel("probability density  (nm⁻¹)")
    ax.legend(frameon=False, fontsize=9, labelcolor=INK2, loc="upper left")
    finish(fig, ax, "D-4_bond_length_distribution",
           "Backbone bond-length distribution  (validation)",
           src, "Widths track the force constants; all three means sit at the topology value")

    # D-5 contact composition (fractions)
    fig, ax = new_fig(7.6, 5.2)
    cats, keys = ["SC – SC", "SC – BB", "BB – BB"], ["f_SC_SC", "f_SC_BB", "f_BB_BB"]
    x = np.arange(3); w = 0.26
    for i, (lab, ff, _) in enumerate(ser):
        v = [S[lab]["contacts"][kk] for kk in keys]
        b = ax.bar(x + (i - 1) * w, v, w * 0.9, color=COL[ff], label=NAME[ff],
                   edgecolor=SURFACE, linewidth=2)
        for bb, vv in zip(b, v):
            ax.annotate(f"{vv:.3f}", xy=(bb.get_x() + bb.get_width() / 2, vv), xytext=(0, 3),
                        textcoords="offset points", ha="center", fontsize=8.6, color=INK2)
    ax.set_xticks(x); ax.set_xticklabels(cats)
    ax.set_xlabel("contact type"); ax.set_ylabel("fraction of intermolecular contacts")
    ax.set_ylim(0, 0.93)
    ax.legend(frameon=False, fontsize=9.5, labelcolor=INK2, loc="upper right")
    finish(fig, ax, "D-5_contact_composition",
           "Intermolecular contact composition  (0.65 nm cutoff)",
           src + "  Fractions are conditional on a contact existing.",
           "Martini 3 is dissolved, so these describe encounters in solution, not packing")

    # D-6 contacts per molecule (different scale -- its own figure)
    fig, ax = new_fig(6.6, 5.0)
    v = [S[l]["contacts"]["contacts_per_molecule"] for l in labs]
    b = ax.bar(range(3), v, 0.55, color=[COL["m21E"], COL["m21C"], COL["m3"]],
               edgecolor=SURFACE, linewidth=2)
    for bb, vv in zip(b, v):
        ax.annotate(f"{vv:.1f}", xy=(bb.get_x() + bb.get_width() / 2, vv), xytext=(0, 4),
                    textcoords="offset points", ha="center", fontsize=12,
                    fontweight="bold", color=INK)
    ax.set_xticks(range(3)); ax.set_xticklabels([NAME["m21E"], NAME["m21C"], NAME["m3"]])
    ax.set_ylabel("intermolecular contacts per molecule  (count)")
    ax.set_xlabel("force field"); ax.set_ylim(0, 52)
    finish(fig, ax, "D-6_contacts_per_molecule",
           "How many intermolecular contacts each molecule actually makes",
           src, "This, not the composition, is where the two force fields differ by 20-fold")


# ----------------------------------------------------------------------------
# PMFs (Task A and Task C2)
# ----------------------------------------------------------------------------
def read_hist(p):
    rows = [[float(v) for v in l.split()] for l in Path(p).read_text().splitlines()
            if not l.startswith(("#", "@")) and l.split()]
    a = np.array(rows)
    return a[:, 0], a[:, 1:]


def pmf_figures(dirname, labels, prefix, xlabel, titles, src, xlim=None):
    d = HERE / dirname / "pmf_results"
    Z = {l: np.load(d / f"pmf_{l}.npz") for l in labels}
    M = {l: json.loads((d / f"pmf_{l}.json").read_text()) for l in labels}
    # Map each series label onto its force-field colour key. Task C uses the
    # "_r" suffix for the restrained variants; everything else is the key
    # itself. The old positional mapping silently broke once a third force
    # field was added.
    ffk = {l: (l[:-2] if l.endswith("_r") else l) for l in labels}

    for key, ylab, fname, title, sub in (
        ("w_jac", "association free energy  $w(r)$  (kJ/mol)", f"{prefix}-1_pmf_corrected",
         titles[0], titles[1]),
        ("w_raw", "free energy along the coordinate  $G(r)$  (kJ/mol)",
         f"{prefix}-2_pmf_raw", titles[2], titles[3]),
    ):
        fig, ax = new_fig()
        for i, l in enumerate(labels):
            z, m = Z[l], M[l]
            ls = "-" if i == 0 else "--"
            lbl = NAME[ffk[l]]
            if key == "w_jac":
                edge = " (inner edge: lower bound)" if m.get("minimum_at_inner_edge") else ""
                lbl += (f"   depth {m['w_min_depth_kJ_per_mol']:.2f}"
                        f" ± {m['w_min_err_kJ_per_mol']:.2f} kJ/mol{edge}")
            ax.plot(z["r"], z[key], color=COL[ffk[l]], ls=ls, lw=2.2, label=lbl)
            if np.any(z["err"] > 0):
                ax.fill_between(z["r"], z[key] - z["err"], z[key] + z["err"],
                                color=COL[ffk[l]], alpha=0.18, lw=0)
            if key == "w_jac":
                ax.plot([m["w_min_r_nm"]], [-m["w_min_depth_kJ_per_mol"]], marker="o", ms=9,
                        color=COL[ffk[l]], mec=SURFACE, mew=2, zorder=5)
            tr = z["trusted"].astype(bool)
            if i == 0 and (~tr).any():
                ax.axvspan(z["r"].min(), z["r"][tr].min(), color=INK2, alpha=0.07, lw=0)
                ax.axvspan(z["r"][tr].max(), z["r"].max(), color=INK2, alpha=0.07, lw=0)
        ax.axhline(0, color=INK2, lw=1.0, ls=":")
        if xlim:
            ax.set_xlim(*xlim)
        ax.set_xlabel(xlabel); ax.set_ylabel(ylab)
        ax.legend(frameon=False, fontsize=9, labelcolor=INK2,
                  loc="lower right" if key == "w_jac" else "upper right")
        finish(fig, ax, fname, title,
               src + "  Shaded bands at the edges are excluded from the minimum search.", sub)

    # window overlap, one figure per force field
    for l in labels:
        h = d / f"histo_{l}.xvg"
        if not h.exists():
            continue
        hr, hy = read_hist(h)
        fig, ax = new_fig()
        for j in range(hy.shape[1]):
            ax.plot(hr, hy[:, j], color=COL[ffk[l]], lw=1.0, alpha=0.75)
        ax.set_xlabel(xlabel); ax.set_ylabel("samples per bin  (count)")
        if xlim:
            ax.set_xlim(*xlim)
        finish(fig, ax, f"{prefix}-3_window_overlap_{ffk[l]}",
               f"Umbrella window overlap — {NAME[ffk[l]]}",
               src, f"{hy.shape[1]} windows; adjacent histograms must overlap for WHAM to be valid")


# ----------------------------------------------------------------------------
# B -- concentration scan
# ----------------------------------------------------------------------------
def b_per_ff_figures():
    """One panel per force field for the three crowded concentration plots.

    The combined versions carry six series each, which is too many to read from
    the back of a room. These are the same data split one force field per file,
    so a slide can show three side by side and the two starting states stay the
    only thing being compared inside each panel.
    """
    rows = json.loads((HERE / "04_concentration_scan" / "conc_results.json").read_text())
    cs = json.loads((HERE / "04_concentration_scan" / "csat.json").read_text())

    def get(ff, start, key):
        s = sorted([r for r in rows if r["ff"] == ff and r["start"] == start],
                   key=lambda r: r["concentration_mM"])
        return (np.array([r["concentration_mM"] for r in s]),
                np.array([r["tail_mean"][key] for r in s]),
                np.array([r["tail_mean"][key + "_sd"] for r in s]))

    STARTS = (("dispersed", "-", "o", True), ("seeded", "--", "s", False))

    for ff in ("m21E", "m21C", "m3"):
        # ---- largest-cluster fraction ----
        fig, ax = new_fig(4.9, 5.1)
        for start, ls, mk, fill in STARTS:
            x, y, e = get(ff, start, "largest_cluster_fraction")
            ax.errorbar(x, y, yerr=e, color=COL[ff], ls=ls, lw=2.0, marker=mk, ms=6,
                        capsize=3, mfc=COL[ff] if fill else SURFACE, mec=COL[ff], mew=1.6,
                        label=f"{start} start")
        ax.set_xscale("log"); ax.set_ylim(-0.05, 1.15)
        ax.set_xlabel("total FF concentration  (mM)")
        ax.set_ylabel("largest-cluster fraction")
        ax.legend(frameon=False, fontsize=9.5, labelcolor=INK2,
                  loc="upper left" if ff == "m3" else "lower right")
        finish(fig, ax, f"B-1{'abc'[('m21E','m21C','m3').index(ff)]}_largest_cluster_{ff}",
               NAME[ff])

        # ---- free monomer ----
        fig, ax = new_fig(4.9, 5.1)
        for start, ls, mk, fill in STARTS:
            x, y, e = get(ff, start, "c_free_mM")
            ax.errorbar(x, np.maximum(y, 0.2), yerr=np.minimum(e, y * 0.9), color=COL[ff],
                        ls=ls, lw=2.0, marker=mk, ms=6, capsize=3,
                        mfc=COL[ff] if fill else SURFACE, mec=COL[ff], mew=1.6,
                        label=f"{start} start")
        ax.plot([6, 800], [6, 800], color=INK2, lw=1.0, ls=":")
        v = cs["by_force_field"][ff]["c_sat_mM"]
        sym = {"upper": "\u2264", "lower": "\u2265", "resolved": "="}[
            cs["by_force_field"][ff]["c_sat_bound_direction"]]
        ax.axhline(v, color=COL[ff], lw=1.3, ls=":")
        ax.annotate(f"c_sat {sym} {v:.1f} mM", xy=(0.03, v), xycoords=("axes fraction", "data"),
                    xytext=(0, 5), textcoords="offset points", fontsize=9.5,
                    color=COL[ff], fontweight="bold")
        ax.set_xscale("log"); ax.set_yscale("log")
        ax.set_xlim(6, 800); ax.set_ylim(0.25, 900)
        ax.set_xlabel("total FF concentration  (mM)")
        ax.set_ylabel("free monomer  (mM)")
        ax.legend(frameon=False, fontsize=9.5, labelcolor=INK2, loc="lower right")
        finish(fig, ax, f"B-3{'abc'[('m21E','m21C','m3').index(ff)]}_free_monomer_{ff}",
               NAME[ff])

        # ---- time series at 120 FF ----
        fig, ax = new_fig(4.9, 5.1)
        for start, ls, mk, fill in STARTS:
            r = [q for q in rows if q["ff"] == ff and q["start"] == start
                 and q["n_molecules"] == 120]
            if not r:
                continue
            r = r[0]
            ax.plot(r["t_ns"], r["largest_cluster_fraction"], color=COL[ff], ls=ls, lw=1.6,
                    label=f"{start} start")
        ax.set_ylim(-0.05, 1.05)
        ax.set_xlabel("time  (ns)")
        ax.set_ylabel("largest-cluster fraction")
        ax.legend(frameon=False, fontsize=9.5, labelcolor=INK2,
                  loc="upper left" if ff == "m3" else "lower right")
        finish(fig, ax, f"B-4{'abc'[('m21E','m21C','m3').index(ff)]}_time_series_{ff}",
               NAME[ff])


def b_figures():
    rows = json.loads((HERE / "04_concentration_scan" / "conc_results.json").read_text())
    cs = json.loads((HERE / "04_concentration_scan" / "csat.json").read_text())
    src = ("Source: 32 runs, 14.0 nm box held fixed, 200 ns each; means over the second 100 ns. "
           "Cluster cutoff 6 Å at bead level.")

    def get(ff, start, key):
        s = sorted([r for r in rows if r["ff"] == ff and r["start"] == start],
                   key=lambda r: r["concentration_mM"])
        return (np.array([r["concentration_mM"] for r in s]),
                np.array([r["tail_mean"][key] for r in s]),
                np.array([r["tail_mean"][key + "_sd"] for r in s]),
                np.array([r["plateau"][key]["rel_drift"] for r in s]))

    # B-1 largest cluster fraction
    fig, ax = new_fig(8.0, 5.4)
    for ff in ("m21E", "m21C", "m3"):
        for start, ls, mk, fill in (("dispersed", "-", "o", True), ("seeded", "--", "s", False)):
            x, y, e, dr = get(ff, start, "largest_cluster_fraction")
            ax.errorbar(x, y, yerr=e, color=COL[ff], ls=ls, lw=2.0, marker=mk, ms=6.5,
                        capsize=3, mfc=COL[ff] if fill else SURFACE, mec=COL[ff], mew=1.6,
                        label=f"{NAME[ff]}, {start} start")
            bad = np.isfinite(dr) & (dr > 0.15)
            if bad.any():
                ax.plot(x[bad], y[bad], "o", ms=14, mfc="none", mec=INK2, mew=1.3, ls="none")
    ax.set_xscale("log"); ax.set_ylim(-0.05, 1.32)
    ax.set_xlabel("total FF concentration  (mM)")
    ax.set_ylabel("largest-cluster fraction  (dimensionless)")
    # Six entries collided with the curves wherever they were placed inside the
    # data, so the legend goes in a headroom band opened above the plateau.
    ax.legend(frameon=False, fontsize=8.6, labelcolor=INK2, loc="upper left",
              ncol=3, columnspacing=1.1, handlelength=1.6, borderaxespad=0.2)
    finish(fig, ax, "B-1_largest_cluster_fraction",
           "Largest-cluster fraction against concentration, from two different starts",
           src + "  Grey rings mark points still drifting by more than 15 % over their second half.",
           "Martini 2.1's two starts disagree by up to 0.57; Martini 3's agree to within 0.006")

    # B-2 hysteresis gap
    fig, ax = new_fig(7.6, 5.0)
    for ff in ("m21E", "m21C", "m3"):
        x, yd, _, _ = get(ff, "dispersed", "largest_cluster_fraction")
        _, ys, _, _ = get(ff, "seeded", "largest_cluster_fraction")
        ax.plot(x, ys - yd, color=COL[ff], lw=2.2, marker="o", ms=6.5, mec=SURFACE, mew=1.5,
                label=NAME[ff])
    ax.axhline(0, color=INK2, lw=1.1, ls=":")
    ax.set_xscale("log")
    ax.set_xlabel("total FF concentration  (mM)")
    ax.set_ylabel("seeded minus dispersed  (largest-cluster fraction)")
    ax.legend(frameon=False, fontsize=10, labelcolor=INK2, loc="upper right")
    finish(fig, ax, "B-2_hysteresis_gap",
           "How far a 200 ns run from a random start is from equilibrium",
           src, "The gap is zero for the force field that does not aggregate, and large for the one that does")

    # B-3 free monomer
    fig, ax = new_fig(8.0, 5.4)
    for ff in ("m21E", "m21C", "m3"):
        for start, ls, mk, fill in (("dispersed", "-", "o", True), ("seeded", "--", "s", False)):
            x, y, e, _ = get(ff, start, "c_free_mM")
            ax.errorbar(x, np.maximum(y, 0.2), yerr=np.minimum(e, y * 0.9), color=COL[ff],
                        ls=ls, lw=2.0, marker=mk, ms=6.5, capsize=3,
                        mfc=COL[ff] if fill else SURFACE, mec=COL[ff], mew=1.6,
                        label=f"{NAME[ff]}, {start} start")
    ax.plot([5, 700], [5, 700], color=INK2, lw=1.0, ls=":")
    ax.annotate("all molecules free", xy=(75, 92), fontsize=9, color=INK2, rotation=30)
    for ff in ("m21E", "m21C", "m3"):
        v = cs["by_force_field"][ff]["c_sat_mM"]
        sym = {"upper": r"$\leq$", "lower": r"$\geq$", "resolved": "="}[
            cs["by_force_field"][ff]["c_sat_bound_direction"]]
        ax.axhline(v, color=COL[ff], lw=1.3, ls=":")
        ax.annotate(rf"$c_{{sat}}$ {sym} {v:.1f} mM", xy=(0.015, v),
                    xycoords=("axes fraction", "data"), xytext=(0, 6),
                    textcoords="offset points", fontsize=10, color=COL[ff], fontweight="bold")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlim(6, 800); ax.set_ylim(0.25, 900)
    ax.set_xlabel("total FF concentration  (mM)")
    ax.set_ylabel("free monomer concentration  (mM)")
    ax.legend(frameon=False, fontsize=8.8, labelcolor=INK2, loc="upper left",
              bbox_to_anchor=(0.02, 0.99))
    finish(fig, ax, "B-3_free_monomer",
           "Free monomer concentration — the plateau is the saturation concentration",
           src + "  One free monomer in this box is 0.65 mM, which is the counting floor.",
           "Free monomer converges in 200 ns where the largest-cluster fraction does not")

    # B-4 time series
    fig, ax = new_fig(8.0, 5.2)
    for ff in ("m21E", "m21C", "m3"):
        for start, ls in (("dispersed", "-"), ("seeded", "--")):
            m = [r for r in rows if r["ff"] == ff and r["start"] == start
                 and r["n_molecules"] == 120]
            if m:
                ax.plot(m[0]["t_ns"], m[0]["largest_cluster_fraction"], color=COL[ff],
                        ls=ls, lw=1.8, label=f"{NAME[ff]}, {start} start")
    ax.set_ylim(-0.05, 1.15)
    ax.set_xlabel("simulation time  (ns)")
    ax.set_ylabel("largest-cluster fraction  (dimensionless)")
    ax.legend(frameon=False, fontsize=9, labelcolor=INK2, loc="center right")
    finish(fig, ax, "B-4_time_series_120FF",
           "Time series at 120 FF molecules (about 75 mM)",
           src, "Neither Martini 2.1 curve has converged after 200 ns; both Martini 3 curves have")


# ----------------------------------------------------------------------------
# C1 -- seed stability
# ----------------------------------------------------------------------------
def c1_figure():
    d = json.loads((HERE / "05_assembly_free_energy" / "C1_seed_stability.json").read_text())
    fig, ax = new_fig()
    for ff, ls in (("m21E", "-"), ("m3", "--")):
        ax.plot(d[ff]["t_ns"], d[ff]["largest_fraction"], color=COL[ff], ls=ls, lw=2.4,
                marker="o", ms=6, mec=SURFACE, mew=1.5, label=NAME[ff])
    ax.set_ylim(-0.05, 1.1)
    ax.set_xlabel("simulation time  (ns)")
    ax.set_ylabel("largest-cluster fraction of the 80-molecule seed")
    ax.legend(frameon=False, fontsize=10.5, labelcolor=INK2, loc="center left")
    ax.annotate("13 fragments,\nlargest 6 of 80", xy=(5.0, 0.07), xytext=(-10, 40),
                textcoords="offset points", ha="right", fontsize=9.5, color=COL["m3"],
                arrowprops=dict(arrowstyle="->", color=COL["m3"], lw=1.2))
    finish(fig, ax, "C1_seed_stability",
           "Does a preformed 80-FF aggregate survive?",
           "Source: identical carved aggregate from a real Martini 2.1-E trajectory, 14 nm box, "
           "5 ns each. Cluster cutoff 6 Å at bead level.",
           "Dissolving a preformed aggregate crosses no nucleation barrier — so this is thermodynamics, not kinetics")


# ----------------------------------------------------------------------------
# Matched-state comparison, and the summary of free energies
# ----------------------------------------------------------------------------
def matched_and_summary():
    S = {r["label"]: r for r in
         json.loads((HERE / "02_unbiased_comparison" / "D_summary_matched.json").read_text())}
    src = ("Source: the outermost umbrella window (r = 5.0 nm) of the restrained detachment "
           "systems — same 80-molecule aggregate, same restraints, only the force field differs.")

    fig, ax = new_fig(7.6, 5.2)
    cats, keys = ["SC – SC", "SC – BB", "BB – BB"], ["f_SC_SC", "f_SC_BB", "f_BB_BB"]
    x = np.arange(3); w = 0.34
    for i, (lab, ff) in enumerate((("m21E_agg80", "m21E"), ("m3_agg80", "m3"))):
        v = [S[lab]["contacts"][k] for k in keys]
        b = ax.bar(x + (i - 0.5) * w, v, w * 0.9, color=COL[ff], label=NAME[ff],
                   edgecolor=SURFACE, linewidth=2)
        for bb, vv in zip(b, v):
            ax.annotate(f"{vv:.3f}", xy=(bb.get_x() + bb.get_width() / 2, vv), xytext=(0, 3),
                        textcoords="offset points", ha="center", fontsize=9, color=INK2)
    ax.annotate("−24 %", xy=(1.0, 0.235), ha="center", fontsize=13, fontweight="bold",
                color=INK)
    ax.set_xticks(x); ax.set_xticklabels(cats)
    ax.set_xlabel("contact type"); ax.set_ylabel("fraction of intermolecular contacts")
    ax.set_ylim(0, 0.95)
    ax.legend(frameon=False, fontsize=10, labelcolor=INK2, loc="upper right")
    finish(fig, ax, "M-1_matched_contact_composition",
           "Contact composition inside the same aggregate, matched between force fields",
           src + f"  Total contacts per molecule: "
                 f"{S['m21E_agg80']['contacts']['contacts_per_molecule']:.1f} vs "
                 f"{S['m3_agg80']['contacts']['contacts_per_molecule']:.1f}.",
           "At equal total contacts, Martini 3 under-populates side-chain-to-backbone contacts")

    # Summary: the three independent free-energy differences
    a = json.loads((HERE / "03_dimer_free_energy" / "pmf_results" / "pmf_m21E.json").read_text())
    a3 = json.loads((HERE / "03_dimer_free_energy" / "pmf_results" / "pmf_m3.json").read_text())
    cs = json.loads((HERE / "04_concentration_scan" / "csat.json").read_text())
    zc = {l: np.load(HERE / "05_assembly_free_energy" / "pmf_results" / f"pmf_{l}.npz")
          for l in ("m21E_r", "m3_r")}
    i = int(np.argmin(abs(zc["m21E_r"]["r"] - 2.77)))
    j = int(np.argmin(abs(zc["m3_r"]["r"] - 2.77)))
    vals = [a["w_min_depth_kJ_per_mol"] - a3["w_min_depth_kJ_per_mol"],
            -zc["m21E_r"]["w_jac"][i] + zc["m3_r"]["w_jac"][j],
            cs["delta_delta_G_transfer_kJ_per_mol"]]
    names = ["dimer PMF\n(39 windows × 150 ns)",
             "monomer detachment\n(24 windows × 50 ns)",
             "coexistence $c_{sat}$\n(32 × 200 ns)"]
    fig, ax = new_fig(7.8, 5.2)
    # One neutral colour: the categories here are MEASUREMENTS, not force fields,
    # so colouring them from the force-field palette would imply a mapping that
    # does not exist. The x axis already carries the identity.
    b = ax.bar(range(3), vals, 0.5, color="#6b6a66", edgecolor=SURFACE, linewidth=2)
    for bb, v, lo in zip(b, vals, (False, False, True)):
        ax.annotate(f"{'≥ ' if lo else ''}{v:.1f}", xy=(bb.get_x() + bb.get_width() / 2, v),
                    xytext=(0, 4), textcoords="offset points", ha="center",
                    fontsize=13, fontweight="bold", color=INK)
    ax2 = ax.secondary_yaxis("right", functions=(lambda x: x / KT, lambda x: x * KT))
    ax2.set_ylabel("in units of $k_BT$ at 303 K"); ax2.tick_params(colors=INK2, labelsize=10)
    ax.set_xticks(range(3)); ax.set_xticklabels(names, fontsize=9.5)
    ax.set_xlabel("measurement")
    ax.set_ylabel("Martini 2.1-E minus Martini 3  (kJ/mol)")
    ax.set_ylim(0, 20)
    finish(fig, ax, "S-1_free_energy_summary",
           "The same difference, measured three independent ways",
           "Sources: Tasks A, C2 and B. The detachment value is taken at the matched separation "
           "r = 2.77 nm; the coexistence value is a conservative lower bound.",
           "Three measurements sharing no machinery agree in sign and magnitude")

    # Cooperativity
    fig, ax = new_fig(7.2, 5.0)
    x = np.arange(2); w = 0.34
    dim = [a["w_min_depth_kT"], a3["w_min_depth_kT"]]
    agg = [-zc["m21E_r"]["w_jac"][i] / KT, -zc["m3_r"]["w_jac"][j] / KT]
    for i2, (v, lab, hatch) in enumerate(((dim, "one partner (dimer)", None),
                                          (agg, "an 80-molecule aggregate", "///"))):
        b = ax.bar(x + (i2 - 0.5) * w, v, w * 0.9, color=[M21E, M3], edgecolor=SURFACE,
                   linewidth=2, hatch=hatch, label=lab)
        for bb, vv in zip(b, v):
            ax.annotate(f"{vv:.2f}", xy=(bb.get_x() + bb.get_width() / 2, vv), xytext=(0, 3),
                        textcoords="offset points", ha="center", fontsize=10, color=INK2)
    ax.set_xticks(x); ax.set_xticklabels([NAME["m21E"], NAME["m3"]])
    ax.set_xlabel("force field")
    ax.set_ylabel("binding free energy  ($k_BT$ at 303 K)")
    ax.set_ylim(0, 9.6)
    ax.legend(frameon=False, fontsize=10, labelcolor=INK2, loc="upper right",
              title="one FF molecule binding to…", title_fontsize=9.5)
    finish(fig, ax, "S-2_cooperativity",
           "Binding to one partner versus binding to an aggregate",
           "Sources: Task A (dimer) and Task C2 (detachment, at r = 2.77 nm). Colour is the force "
           "field; hatching is what the molecule binds to.",
           "Martini 2.1 aggregates strongly despite a weak dimer — the effect is cooperative")




# ----------------------------------------------------------------------------
# A-4, A-5 -- COM-coordinate degeneracy, and the atomistic references
# ----------------------------------------------------------------------------
def dimer_reference_figures():
    """Two figures added after a PhD colleague supplied an independent atomistic
    FF dimer PMF (CHARMM36/CGenFF, OpenMM, MBAR) and the COM-degeneracy
    diagnostic they used alongside it."""
    D = HERE / "03_dimer_free_energy"

    # ---- A-4: is the centre-of-mass distance a faithful coordinate? ----
    fig, ax = new_fig(7.8, 5.2)
    for ff in ("m21E", "m3"):
        b = json.loads((D / f"degeneracy_{ff}.json").read_text())["bins"]
        x = np.array([r["com_mid_nm"] for r in b])
        m = np.array([r["min_dist_mean_nm"] for r in b])
        lo = np.array([r["min_dist_p5_nm"] for r in b])
        hi = np.array([r["min_dist_p95_nm"] for r in b])
        ls = "-" if ff == "m21E" else "--"
        ax.plot(x, m, color=COL[ff], ls=ls, lw=2.2, label=f"{NAME[ff]}, mean")
        ax.fill_between(x, lo, hi, color=COL[ff], alpha=0.18, lw=0,
                        label=f"{NAME[ff]}, 5–95 % range")
    ax.axvspan(0.30, 0.90, color=INK2, alpha=0.07, lw=0)
    ax.annotate("bound region\n(the well lives here)", xy=(0.60, 1.30), ha="center",
                fontsize=9, color=INK2)
    ax.set_xlim(0.35, 1.65); ax.set_ylim(0.2, 1.5)
    ax.set_xlabel("FF–FF geometric-centre distance  (nm)")
    ax.set_ylabel("minimum intermolecular bead–bead distance  (nm)")
    ax.legend(frameon=False, fontsize=8.8, labelcolor=INK2, loc="upper left",
              bbox_to_anchor=(0.30, 1.0))
    finish(fig, ax, "A-4_com_coordinate_degeneracy",
           "Is the centre-of-mass distance a faithful reaction coordinate?",
           "Source: all 39 umbrella windows per force field, first 20 ns of each discarded, "
           "10 179 frames per force field. Diagnostic taken from the atomistic reference "
           "calculation.",
           "Faithful where the well is; degenerate only once dissociated, where the PMF is flat")

    # ---- A-5: the same quantity, four independent calculations ----
    a = json.loads((D / "pmf_results" / "pmf_m21E.json").read_text())
    ac = json.loads((D / "pmf_results" / "pmf_m21C.json").read_text())
    a3 = json.loads((D / "pmf_results" / "pmf_m3.json").read_text())
    rows = [
        ("Martini 3\n(this work)",              a3["w_min_depth_kJ_per_mol"], a3["w_min_err_kJ_per_mol"], a3["w_min_r_nm"], COL["m3"]),
        ("Atomistic CHARMM36\n(colleague)\nread off a figure",
         3.4,  2.0,  0.75,  "#6b6a66"),
        ("Martini 2.1-C\n(this work)",           ac["w_min_depth_kJ_per_mol"], ac["w_min_err_kJ_per_mol"], ac["w_min_r_nm"], COL["m21C"]),
        ("Martini 2.1-E\n(this work)",           a["w_min_depth_kJ_per_mol"],  a["w_min_err_kJ_per_mol"],  a["w_min_r_nm"],  COL["m21E"]),
        # The paper never prints a kJ/mol number -- it works entirely in kcal/mol.
        # 7.0(+-0.5) kcal/mol is what it states; 29.3 +- 2.1 is that value converted
        # at 4.184, by me. The label says so, so the plot cannot be misread as a quote.
        ("Atomistic ff14ipq\n(Anderson 2018)\nconverted from\n7.0 ± 0.5 kcal/mol",
         29.3,  2.1,  0.625, "#6b6a66"),
    ]
    fig, ax = new_fig(8.2, 5.0)
    y = np.arange(len(rows))
    for i, (lab, v, e, r, c) in enumerate(rows):
        ax.errorbar(v, i, xerr=e, fmt="o", ms=11, color=c, capsize=5, lw=2,
                    mec=SURFACE, mew=2)
        ax.annotate(f"{v:.1f} ± {e:.1f} kJ/mol   at {r:.2f} nm",
                    xy=(v, i), xytext=(0, 13), textcoords="offset points",
                    ha="center", fontsize=9.2, color=INK)
    ax.set_yticks(y); ax.set_yticklabels([r[0] for r in rows], fontsize=8.6)
    ax.set_xlabel("dimer well depth of $w(r)$  (kJ/mol)")
    ax.set_xlim(-2, 34); ax.set_ylim(-0.6, len(rows) - 0.25)
    for k in (1, 2, 3):
        ax.axvline(k * KT, color=INK2, lw=0.8, ls=":")
        ax.annotate(f"{k} $k_BT$", xy=(k * KT, -0.5), fontsize=8.4, color=INK2,
                    ha="center", va="bottom")
    finish(fig, ax, "A-5_dimer_reference_comparison",
           "FF dimer binding free energy: five independent calculations",
           "Grey = atomistic references, not measured here. The CHARMM36 value is read off a "
           "figure supplied by a colleague (OpenMM, MBAR, k = 1000 kJ/mol/nm², 20 ns per window); "
           "the ff14ipq value is quoted from the literature. All four are the Jacobian-corrected "
           "w(r) referenced to a dissociated plateau.",
           "The two atomistic calculations disagree by 8.6-fold — that is how hard this number is to pin down")


# ----------------------------------------------------------------------------
# R-1 .. R-5 -- the atomistic protocol replicated in CG for all three force fields
# ----------------------------------------------------------------------------
KT300 = 0.008314462618 * 300.0


def replication_figures():
    """The colleague's atomistic protocol, repeated verbatim in coarse grain.

    Same box (4.89 nm relaxed), same temperature (300 K), same umbrella force
    constant (1000 kJ/mol/nm²), same window grid (0.50–1.50 nm at 0.05 nm), same
    2 ns equilibration + 20 ns production per window, same MBAR estimator with
    decorrelation, same +2kT ln r Jacobian term, same dissociated-plateau
    reference. Only the resolution differs, which is the point of the exercise.
    """
    D = HERE / "06_atomistic_replication" / "mbar_results"
    if not (D / "mbar_m21E.json").exists():
        print("  (replication results not present, skipping)")
        return
    ffs = ("m21E", "m21C", "m3")
    S = {ff: json.loads((D / f"mbar_{ff}.json").read_text()) for ff in ffs}
    Z = {ff: np.load(D / f"mbar_{ff}.npz") for ff in ffs}

    # ---- R-1: the replicated PMF, all three force fields ----
    fig, ax = new_fig(7.8, 5.2)
    for ff in ffs:
        z = Z[ff]
        # Only the range actually tiled by window centres is reported. Beyond
        # the outermost centre a single window's tail carries the estimate, and
        # those bins swing by several kJ/mol with no sampling behind them.
        # Only the range the window centres actually tile. The restraint targets
        # now run 0.30-1.50 nm, but the steep repulsive wall pushes every short
        # window ~0.05 nm outward, so nothing below ~0.35 nm is really sampled.
        ok = z["ok"].astype(bool) & (z["r"] >= 0.35) & (z["r"] <= 1.52)
        r, w, e = z["r"][ok], z["w"][ok], z["err"][ok]
        ax.plot(r, w, color=COL[ff], lw=2.2, label=NAME[ff])
        ax.fill_between(r, w - e, w + e, color=COL[ff], alpha=0.20, lw=0)
    ax.axhline(0, color=INK2, lw=0.9, ls=":")
    ax.set_xlabel("FF–FF mass-weighted centroid distance  (nm)")
    ax.set_ylabel("interaction PMF  $w(r)$  (kJ/mol)")
    ax.legend(frameon=False, fontsize=9.5, labelcolor=INK2)
    finish(fig, ax, "R-1_replicated_dimer_pmf",
           "FF dimer PMF under the atomistic protocol, replicated in coarse grain",
           "Source: 25 umbrella windows per force field, 0.30–1.50 nm at 0.05 nm, "
           "k = 1000 kJ mol⁻¹ nm⁻², 2 ns equilibration discarded + 20 ns production each; "
           "MBAR after decorrelation; w(r) = G(r) + 2kT ln r referenced to 1.25–1.50 nm. "
           "Shaded band = bootstrap standard deviation over 40 replicates. Plotted only over "
           "the range spanned by the window centres.",
           "Every protocol choice copied from the reference calculation; only the resolution differs")

    # ---- R-2: well depth, the single number the protocol exists to produce ----
    fig, ax = new_fig(7.8, 4.8)
    rows = [(NAME[ff], S[ff]["w_min_depth_kJ_per_mol"], S[ff]["w_min_err_kJ_per_mol"],
             S[ff]["w_min_r_nm"], COL[ff]) for ff in ffs]
    y = np.arange(len(rows))
    for i, (lab, v, e, r, c) in enumerate(rows):
        ax.errorbar(v, i, xerr=e, fmt="o", ms=11, color=c, capsize=5, lw=2,
                    mec=SURFACE, mew=2)
        ax.annotate(f"{v:.2f} ± {e:.2f} kJ/mol   at {r:.3f} nm",
                    xy=(v, i), xytext=(0, 13), textcoords="offset points",
                    ha="center", fontsize=9.2, color=INK)
    floor = max(S[ff]["selection_floor_kJ_per_mol"] for ff in ffs)
    ax.axvspan(-1.0, floor, color=INK2, alpha=0.09, lw=0)
    ax.annotate("below this, the minimum is\nindistinguishable from noise",
                xy=(floor * 0.5, len(rows) - 0.55), ha="center", fontsize=8.8, color=INK2)
    ax.set_yticks(y); ax.set_yticklabels([r[0] for r in rows], fontsize=10)
    ax.set_xlabel("dimer well depth of $w(r)$  (kJ/mol)")
    lim = max(r[1] + r[2] for r in rows) * 1.35 + 1.0
    ax.set_xlim(-1.0, lim); ax.set_ylim(-0.6, len(rows) - 0.25)
    for k in (1, 2):
        if k * KT300 < lim:
            ax.axvline(k * KT300, color=INK2, lw=0.8, ls=":")
            ax.annotate(f"{k} $k_BT$", xy=(k * KT300, -0.5), fontsize=8.4,
                        color=INK2, ha="center", va="bottom")
    finish(fig, ax, "R-2_replicated_well_depth",
           "Dimer well depth under the replicated protocol",
           "Source: minimum of w(r) from R-1; error = standard deviation over 40 bootstrap "
           "replicates of the whole estimator, plateau referencing included. The shaded floor is "
           "max(2σ, 3× the roughness of w(r) in the flat reference window, k_BT): taking the "
           "minimum over 60 bins of a flat profile always returns a negative number, so a depth "
           "below the floor is not a well. k_BT = 2.49 kJ/mol at 300 K.",
           "The one number the reference protocol exists to produce, for each force field in turn")

    # ---- R-3: window overlap, the validity condition of the whole calculation ----
    for ff in ffs:
        z = Z[ff]
        fig, ax = new_fig(7.8, 4.6)
        x = z["x_all"]; centres = z["centres"]; N_k = z["N_k"]
        start = 0
        for j, c in enumerate(centres):
            s = x[start:start + int(N_k[j])]; start += int(N_k[j])
            ax.hist(s, bins=40, histtype="step", lw=1.4, color=COL[ff], alpha=0.75)
        ax.set_xlabel("FF–FF mass-weighted centroid distance  (nm)")
        ax.set_ylabel("independent samples per bin  (count)")
        finish(fig, ax, f"R-3_{ff}_window_overlap",
               f"Umbrella window overlap — {NAME[ff]}",
               f"Source: {S[ff]['n_windows']} windows, {S[ff]['n_independent_samples']} "
               f"decorrelated samples in total (mean statistical inefficiency "
               f"g = {S[ff]['mean_statistical_inefficiency']:.1f}). One outline per window.",
               "Adjacent histograms must overlap or MBAR cannot connect the windows")

    # ---- R-4: mass-weighted vs geometric centre, the one coordinate difference ----
    dg = {}
    for ff in ffs:
        p = D / f"degeneracy_{ff}.json"
        if p.exists():
            dg[ff] = json.loads(p.read_text())
    if dg:
        # Mean closest approach: how far apart the two molecules actually are.
        fig, ax = new_fig(7.8, 5.0)
        for ff in ffs:
            if ff not in dg:
                continue
            b = dg[ff]["bins"]
            ax.plot([r["com_mid_nm"] for r in b], [r["min_dist_mean_nm"] for r in b],
                    color=COL[ff], lw=2.2, label=NAME[ff])
        ax.set_xlabel("FF–FF mass-weighted centroid distance  (nm)")
        ax.set_ylabel("mean minimum intermolecular bead–bead distance  (nm)")
        ax.legend(frameon=False, fontsize=9.5, labelcolor=INK2, loc="upper left")
        finish(fig, ax, "R-4_replicated_contact_distance",
               "Closest approach of the two molecules along the biased coordinate",
               "Source: all 21 windows per force field, first 2 ns of each discarded, 861 frames "
               "per force field. The reference calculation used the minimum HEAVY-ATOM distance; "
               "a Martini bead is ≈0.47 nm across, so the CG counterpart sits on a different "
               "scale and only the shape of the curve is comparable.",
               "In the bound region Martini 3's beads sit closer yet bind less — packing is not the problem")

        # The degeneracy itself: how much freedom is left at fixed coordinate.
        fig, ax = new_fig(7.8, 5.0)
        for ff in ffs:
            if ff not in dg:
                continue
            b = dg[ff]["bins"]
            ax.plot([r["com_mid_nm"] for r in b],
                    [(r["min_dist_p95_nm"] - r["min_dist_p5_nm"]) * 1000 for r in b],
                    color=COL[ff], lw=2.2, label=NAME[ff])
        ax.axvspan(0.45, 0.90, color=INK2, alpha=0.07, lw=0)
        ax.annotate("bound region", xy=(0.675, 0.03), xycoords=("data", "axes fraction"),
                    ha="center", fontsize=9, color=INK2)
        ax.set_xlabel("FF–FF mass-weighted centroid distance  (nm)")
        ax.set_ylabel("5–95 % spread of the minimum bead–bead distance  (pm)")
        ax.legend(frameon=False, fontsize=9.5, labelcolor=INK2, loc="upper left")
        finish(fig, ax, "R-4b_replicated_com_degeneracy",
               "Is the centroid distance a faithful coordinate under the replicated protocol?",
               "Source: same frames as R-4. A small spread means one centroid distance implies "
               "one geometry, so the 1D PMF is meaningful; a large spread means the coordinate "
               "averages over distinct binding geometries. Same diagnostic as the reference "
               "calculation, applied to the coordinate the umbrella actually biased.",
               "Faithful for Martini 2.1 where its well is; four times looser for Martini 3, which has no well to hold a geometry")

        fig, ax = new_fig(7.6, 4.6)
        labs, vals, errs, cols = [], [], [], []
        for ff in ffs:
            if ff not in dg:
                continue
            o = dg[ff]["mass_vs_geometric_centre_offset_nm"]
            labs.append(NAME[ff]); vals.append(o["mean"] * 1000)
            errs.append(o["sd"] * 1000); cols.append(COL[ff])
        ax.bar(labs, vals, yerr=errs, color=cols, width=0.55, capsize=6,
               error_kw={"ecolor": INK2, "lw": 1.4})
        ax.axhline(0, color=INK2, lw=0.9)
        ax.set_ylabel("mass-weighted minus geometric centre distance  (pm)")
        finish(fig, ax, "R-5_centroid_definition_offset",
               "How much does the centroid definition actually move the coordinate?",
               "Source: every production frame of every window. The reference biased a "
               "mass-weighted centroid (OpenMM CustomCentroidBondForce); the earlier in-house "
               "Task-A calculation biased a geometric centre. Error bar = standard deviation "
               "over frames.",
               "Measured rather than assumed, because the two calculations are compared later")


# ----------------------------------------------------------------------------
# AL-1, AL-2 -- routes to an assembly free energy that need no Rg/SASA bias
# ----------------------------------------------------------------------------
def alternatives_figures():
    """Two ways to get at assembly thermodynamics without biasing Rg or SASA,
    which GROMACS cannot do without PLUMED."""
    D = HERE / "08_assembly_alternatives"
    if not (D / "b22.json").exists():
        print("  (alternatives not computed, skipping)")
        return
    ffs = ("m21E", "m21C", "m3")

    # ---- AL-1: the osmotic second virial coefficient ----
    b = json.loads((D / "b22.json").read_text())["force_fields"]
    fig, ax = new_fig(7.6, 5.0)
    x = np.arange(len(ffs))
    v = [b[f]["B22_nm3"] for f in ffs]
    e = [b[f]["B22_err_nm3"] for f in ffs]
    ax.bar(x, v, 0.55, yerr=e, color=[COL[f] for f in ffs], capsize=6,
           error_kw={"ecolor": INK2, "lw": 1.4}, edgecolor=SURFACE, linewidth=2)
    ax.axhline(0, color=INK, lw=1.2)
    lo = min(v) - max(e) - 3.0
    ax.set_ylim(lo, 3.6)
    for i, (vv, ee) in enumerate(zip(v, e)):
        off = -20 if vv < 0 else 12
        ax.annotate(f"{vv:+.2f}", xy=(i, vv - ee if vv < 0 else vv + ee),
                    xytext=(0, off), textcoords="offset points",
                    ha="center", fontsize=11, fontweight="bold", color=INK)
    ax.annotate("↓ net attraction", xy=(0.985, 0.10), xycoords="axes fraction",
                ha="right", fontsize=9.5, color=INK2)
    ax.annotate("↑ net repulsion", xy=(0.985, 0.94), xycoords="axes fraction",
                ha="right", fontsize=9.5, color=INK2)
    ax.set_xticks(x); ax.set_xticklabels([NAME[f] for f in ffs])
    ax.set_ylabel("osmotic second virial coefficient  $B_{22}$  (nm³)")
    ax.set_xlabel("force field")
    finish(fig, ax, "AL-1_second_virial_coefficient",
           "Net pair interaction as a single thermodynamic number",
           "Source: B₂₂ = −2π ∫ [exp(−w(r)/k_BT) − 1] r² dr, integrated over the replicated dimer "
           "PMFs of Section R (0.48–1.52 nm; below that the pair is treated as a hard core). "
           "Error from resampling w(r) inside its bootstrap band, 200 replicates.",
           "The sign alone separates the force fields: Martini 3's FF pair is net REPULSIVE")

    # ---- AL-2: standard-state dimerisation free energy, unbiased route ----
    o = json.loads((D / "oligomer_free_energy.json").read_text())
    fig, ax = new_fig(7.8, 5.0)
    for ff in ("m21E", "m3"):
        pts = [(v["box_nm3"], v["dG0_dimerisation_kJ_per_mol"], k)
               for k, v in o.items() if k.startswith(ff + "_")
               and v["dG0_dimerisation_kJ_per_mol"] is not None]
        if not pts:
            continue
        n = [int(k.split("_N")[1]) for _, _, k in pts]
        g = [gg for _, gg, _ in pts]
        order = np.argsort(n)
        ax.plot(np.array(n)[order], np.array(g)[order], "o-", color=COL[ff], lw=2.0,
                ms=9, mec=SURFACE, mew=1.8, label=NAME[ff])
    ax.set_xlabel("number of FF molecules in the 14 nm box  (dimensionless)")
    ax.set_ylabel("standard-state dimerisation free energy  $\\Delta G^\\circ$  (kJ/mol)")
    ax.legend(frameon=False, fontsize=9.5, labelcolor=INK2)
    finish(fig, ax, "AL-2_unbiased_dimerisation_free_energy",
           "Dimerisation free energy measured without any bias at all",
           "Source: cluster-size histograms of the unbiased concentration-scan trajectories, last "
           "100 ns, 0.60 nm contact cutoff. ΔG° = −k_BT ln(K c°) for 2 M ⇌ D at c° = 1 mol/L, "
           "which removes the ideal translational entropy and makes the three boxes comparable.",
           "A concentration-independent answer is the sign the estimator is working — Martini 3 gives one, Martini 2.1 does not")



def _plumed_pmf_figures(D):
    """Free energy along the biased assembly coordinate, and the overlap
    diagnostic that forced mean-force integration instead of MBAR."""
    for tag, label, cvlab, ftitle in (
            ("coordination", "m21E_coordination",
             "intermolecular coordination number",
             "Assembly free energy along the coordination number"),
            ("solvation", "m21E_solvation",
             "peptide-water contacts  (SASA analogue)",
             "Free energy cost of re-solvating the aggregate")):
        f = D / "results" / f"pmf_{tag}_m21E.json"
        if not f.exists():
            continue
        d = json.loads(f.read_text())
        x = np.array(d["cv"]); F = np.array(d["F_kJ_per_mol"]); e = np.array(d["F_err_kJ_per_mol"])

        fig, ax = new_fig(7.8, 5.2)
        ax.plot(x, F, color=COL["m21E"], lw=2.4, marker="o", ms=6, mec=SURFACE, mew=1.5)
        ax.fill_between(x, F - e, F + e, color=COL["m21E"], alpha=0.20, lw=0)
        ax.set_xlabel(f"{cvlab}  (dimensionless)")
        ax.set_ylabel("free energy of the 120-molecule system  (kJ/mol)")
        ax.annotate(f"ΔF = {d['total_dF_kJ_per_mol']:.0f} ± {d['total_dF_err_kJ_per_mol']:.0f} kJ/mol\n"
                    f"{d['total_dF_kJ_per_mol']/120:.2f} kJ/mol per molecule",
                    xy=(0.97, 0.93), xycoords="axes fraction", ha="right", va="top",
                    fontsize=11, color=INK)
        finish(fig, ax, f"PL-2_{tag}_assembly_free_energy", ftitle)

        # window-overlap diagnostic
        w = d["windows"]
        fig, ax = new_fig(7.8, 5.0)
        tgt = np.array([r["target"] for r in w]); sd = np.array([r["sd_cv"] for r in w])
        ax.errorbar(tgt, [r["mean_cv"] for r in w], yerr=sd, fmt="o", ms=7,
                    color=COL["m21E"], capsize=5, lw=1.8, mec=SURFACE, mew=1.4,
                    label="window mean ± 1 s.d.")
        ax.plot(tgt, tgt, color=INK2, lw=1.1, ls=":", label="restraint target")
        sp = d["window_spacing"]
        ax.annotate(f"window s.d. {np.median(sd):.0f}   vs   spacing {sp:.0f}\n"
                    "no overlap → mean-force integration, not MBAR",
                    xy=(0.03, 0.93), xycoords="axes fraction", va="top",
                    fontsize=10.5, color=INK)
        ax.set_xlabel(f"restraint target, {cvlab}")
        ax.set_ylabel(f"sampled {cvlab}")
        ax.legend(frameon=False, fontsize=9.5, labelcolor=INK2, loc="lower right")
        finish(fig, ax, f"PL-3_{tag}_window_overlap",
               f"Windows do not overlap — {cvlab.split('  ')[0]}")


def plumed_figures():
    """The PLUMED work: why Rg failed, and the assembly free energy that replaced it."""
    D = HERE / "09_rg_umbrella_plumed"
    _plumed_pmf_figures(D)
    if not (D / "rg_pbc_finding.json").exists():
        print("  (Rg finding not present, skipping)"); return
    d = json.loads((D / "rg_pbc_finding.json").read_text())
    rows = d["systems"]
    labs = [f"{NAME[r['ff']].replace('Martini ','M')}\n{r['start']}" for r in rows]
    vals = [r["rg_nm"] for r in rows]
    cols = [COL[r["ff"]] for r in rows]
    hatch = ["" if r["start"] == "seeded" else "//" for r in rows]

    fig, ax = new_fig(8.4, 5.2)
    bars = ax.bar(range(len(rows)), vals, 0.62, color=cols,
                  edgecolor=SURFACE, linewidth=2)
    for b, h in zip(bars, hatch):
        b.set_hatch(h)
    for i, v in enumerate(vals):
        ax.annotate(f"{v:.2f}", xy=(i, v), xytext=(0, 6), textcoords="offset points",
                    ha="center", fontsize=11, fontweight="bold", color=INK)
    ax.axhline(d["box_nm"], color=INK, lw=1.6, ls="--")
    ax.annotate(f"box edge, {d['box_nm']:.1f} nm", xy=(0.99, d["box_nm"]),
                xycoords=("axes fraction", "data"), xytext=(0, 5),
                textcoords="offset points", ha="right", fontsize=10, color=INK)
    ax.axhline(d["half_box_nm"], color=INK2, lw=1.3, ls=":")
    ax.annotate(f"half box, {d['half_box_nm']:.2f} nm", xy=(0.99, d["half_box_nm"]),
                xycoords=("axes fraction", "data"), xytext=(0, 5),
                textcoords="offset points", ha="right", fontsize=10, color=INK2)
    ax.set_xticks(range(len(rows))); ax.set_xticklabels(labs, fontsize=10)
    ax.set_ylabel("radius of gyration of all 120 peptides  (nm)")
    ax.set_ylim(0, 38)
    ax.annotate("hatched = dispersed start,  solid = seeded start",
                xy=(0.02, 0.95), xycoords="axes fraction", fontsize=9.5, color=INK2)
    finish(fig, ax, "PL-1_rg_is_ill_defined",
           "Radius of gyration")


if __name__ == "__main__":
    print("P1 (sampling objection):"); sampling_figures()
    print("T0:"); t0_figures()
    print("D:"); d_figures()
    print("A:")
    pmf_figures("03_dimer_free_energy", ["m21E", "m21C", "m3"], "A",
                "FF–FF geometric-centre distance  (nm)",
                ("FF dimerization free energy",
                 "Martini 3's dimer is unbound; Martini 2.1's well is a modest 3.1 kT",
                 "FF dimerization, free energy along the scalar coordinate",
                 "G(r) contains the −2kT ln r volume term, so its minimum is not physical"),
                "Source: 39 umbrella windows per force field (three force fields), 150 ns each, "
                "20 ns discarded; gmx wham with 200-sample Bayesian bootstrap.", xlim=(0.25, 2.45))
    print("B:"); b_figures()
    print("B per force field:"); b_per_ff_figures()
    print("C1:"); c1_figure()
    print("C2:")
    pmf_figures("05_assembly_free_energy", ["m21E_r", "m3_r"], "C2",
                "monomer-to-aggregate geometric-centre distance  (nm)",
                ("Free energy of pulling one FF off an 80-molecule aggregate",
                 "Backbone-restrained aggregate, so this is binding to a fixed architecture",
                 "Monomer detachment, free energy along the scalar coordinate",
                 "G(r) contains the −2kT ln r volume term, so its minimum is not physical"),
                "Source: 24 umbrella windows per force field, 50 ns each, 10 ns discarded; "
                "identical carved aggregate in both; backbone restrained at 1000 kJ mol⁻¹ nm⁻².",
                xlim=(2.45, 5.25))
    print("Dimer references:"); dimer_reference_figures()
    print("Replication of the atomistic protocol:"); replication_figures()
    print("Matched + summary:"); matched_and_summary()
    print("Assembly alternatives:"); alternatives_figures()
    print("PLUMED / Rg:"); plumed_figures()
    print("\nFigures written into each task's own figures/ folder.")
