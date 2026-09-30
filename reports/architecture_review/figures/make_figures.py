#!/usr/bin/env python3
"""Figures for reports/architecture_review/. All data measured during the review from
frames already on disk; nothing new was simulated."""
import json, csv, re, sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SP = Path(__file__).resolve().parent / "data"
OUT = Path("/ds/students/go34rit_ege_baris_acar/Thesis/jax-martini/reports/architecture_review/figures")
OUT.mkdir(parents=True, exist_ok=True)
FOUT = Path("/ds/students/go34rit_ege_baris_acar/Thesis/jax-martini/FF_self_assembly_PMF/output")

plt.rcParams.update({
    "font.size": 9, "axes.titlesize": 9.5, "axes.labelsize": 9,
    "legend.fontsize": 8, "xtick.labelsize": 8, "ytick.labelsize": 8,
    "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 200,
    "savefig.bbox": "tight", "axes.grid": True, "grid.alpha": 0.25, "grid.linewidth": 0.5,
})
C = {"pep": "#1B3A5C", "bb": "#C1443C", "sc": "#E08A1E", "wat": "#2A7FA8"}

R = json.load(open(SP / "batch_radial.json"))

# ---------------------------------------------------------------- Figure 1
LAB = [("run5_martini21E",                "REFERENCE\nMartini 2.1-E"),
       ("run2_SC4SC4-Q4",                 "bead swap\nSC4/SC4-Q4"),
       ("run4_SC4SC5-Q4",                 "bead swap\nSC4/SC5-Q4"),
       ("run3_SC3SC3-Q3",                 "bead swap\nSC3/SC3-Q3"),
       ("dimer_80mer-4p-200iter-adagrad", "trained, 4 parameters\nAdagrad"),
       ("dimer_80mer-8p-50iter-adagrad",  "trained, 8 parameters\nAdagrad, BB-BB frozen"),
       ("dimer_80mer-9p-50iter-adagrad",  "trained, 9 parameters\nAdagrad"),
       ("dimer_80mer-9p-50iter-sgd",      "trained, 9 parameters\ngradient descent")]
fig, axes = plt.subplots(2, 8, figsize=(17.0, 4.8), sharex=True, sharey="row",
                         gridspec_kw={"height_ratios": [1, 1], "hspace": 0.16, "wspace": 0.10})
for j, (key, title) in enumerate(LAB):
    d = R[key]; r = np.array(d["profile_r"])
    ax = axes[0, j]
    pk = max(d["profile_pep"])
    ax.plot(r, np.array(d["profile_pep"])/pk, color=C["pep"], lw=1.7, label="all peptide beads")
    ax.plot(r, np.array(d["profile_bb"])/pk, color=C["bb"], lw=1.2, label="backbone")
    ax.plot(r, np.array(d["profile_sc23"])/pk, color=C["sc"], lw=1.2, label="outer ring")
    ax.set_xlim(0, 42); ax.set_ylim(0, 1.12)
    ax.set_title(title.replace("\\_", "_"), fontsize=8.0)
    if j == 0:
        ax.set_ylabel("peptide density\n(relative to its own peak)")
        ax.legend(frameon=False, loc="upper left", handlelength=1.1, fontsize=6.8)
    ax2 = axes[1, j]
    ax2.plot(r, d["profile_wat"], color=C["wat"], lw=1.6)
    ax2.axhline(1.0, color="0.45", lw=0.8, ls=":")
    if j == 7: ax2.text(41, 1.05, "bulk", fontsize=7, color="0.35", ha="right")
    ax2.set_xlim(0, 42); ax2.set_ylim(0, 1.45)
    if j == 0:
        ax2.set_ylabel("water density\n(fraction of bulk)")
    ax2.text(0.05, 0.93, f"{d['water_core']:.2f}$\\times$bulk",
             transform=ax2.transAxes, ha="left", va="top", fontsize=7.4,
             color=("#2A9D5C" if d["water_core"] > 0.6 else "#C1443C"))
fig.supxlabel("distance from the aggregate axis, $r$ (Å)", fontsize=9, y=0.02)
fig.savefig(OUT / "radial_architecture.png"); plt.close(fig)
print("wrote radial_architecture.png")

# ---------------------------------------------------------------- Figure 2
F = FOUT / "all_simulations_figures/contact_share_vs_reference_percent.csv"
cs = {r["row"]: r for r in csv.DictReader(open(F))}
alias = {"stock Martini 3 (SC4/TC5-Q5)": "run1_stock_SC4TC5-Q5", "Martini 2.1-E  (REFERENCE)": "run5_martini21E",
         "bead swap SC4/SC4-Q4": "run2_SC4SC4-Q4", "bead swap SC3/SC3-Q3": "run3_SC3SC3-Q3",
         "bead swap SC4/SC5-Q4": "run4_SC4SC5-Q4", "Martini 2.1-C": "run6_martini21C"}
pts = []
for label, rec in cs.items():
    k = alias.get(label, label)
    if k in R and R[k]["n_cluster"] >= 3000:
        pts.append((float(rec["BB_BB"]), R[k]["water_core"], label, R[k]["rank"], k))
fig, ax = plt.subplots(figsize=(6.4, 4.0))
ax.axvspan(6.98, 7.30, color="#2A9D5C", alpha=0.12, lw=0)
ax.text(7.14, 1.30, "band spanned by five force fields\nthat build the right architecture",
        fontsize=7.2, ha="center", color="#1d6b40")
ax.axvline(9.0, color="0.5", ls="--", lw=0.9)
ax.text(9.20, 0.90, "no system above 9 %\nretains any core water", fontsize=7.4, color="0.3")
for bb, w, label, rank, k in pts:
    ref = k.startswith("run")
    m = "s" if ref else ("^" if rank > 0 else "o")
    col = "#1B6CA8" if ref else ("#9a9a9a" if rank > 0 else "#C1443C")
    ax.scatter(bb, w, marker=m, s=46, color=col, zorder=3,
               edgecolor="white", linewidth=0.6)
# The prospective point: dimer_80mer-10p-50iter-adagrad finished its held-out test on
# 27 Aug, AFTER the 9 % claim was written. Measured here, not carried in either source file.
ax.scatter(9.1223, 0.000, marker="*", s=230, color="#2A9D5C", zorder=5,
           edgecolor="white", linewidth=0.9)
ax.annotate("measured AFTER the claim:\n10-parameter set, 9.12 %, zero core water",
            (9.1223, 0.0), textcoords="offset points", xytext=(16, 56), fontsize=7.2,
            color="#1d6b40", ha="left",
            arrowprops=dict(arrowstyle="-", color="#2A9D5C", lw=0.7,
                            shrinkA=0, shrinkB=6))
for bb, w, label, rank, k in pts:
    if k in ("dimer_80mer-4p-200iter-adagrad", "run5_martini21E", "dimer_80mer-9p-50iter-sgd",
             "run2_SC4SC4-Q4"):
        short = {"dimer_80mer-4p-200iter-adagrad": "4-parameter set",
                 "run5_martini21E": "Martini 2.1-E",
                 "dimer_80mer-9p-50iter-sgd": "9-parameter, gradient descent",
                 "run2_SC4SC4-Q4": "SC4/SC4-Q4 bead swap",
                 "dimer_80mer-9p-50iter-adagrad": "9-parameter, Adagrad"}[k]
        off = {"dimer_80mer-4p-200iter-adagrad": (-8, 0), "run5_martini21E": (10, -3),
               "dimer_80mer-9p-50iter-sgd": (-6, 92), "run2_SC4SC4-Q4": (11, 6)}[k]
        ha = "right" if off[0] < 0 else "left"
        # leader line for the two labels that must sit well away from their marker
        arrow = (dict(arrowstyle="-", color="0.55", lw=0.7, shrinkA=0, shrinkB=5)
                 if k == "dimer_80mer-9p-50iter-sgd" else None)
        ax.annotate(short, (bb, w), textcoords="offset points", xytext=off,
                    fontsize=7.2, color="0.2", ha=ha, arrowprops=arrow)
ax.set_xlabel("backbone-to-backbone share of intermolecular peptide contacts (%)")
ax.set_ylabel("water in the aggregate core\n(fraction of bulk density)")
ax.set_ylim(-0.10, 1.44); ax.set_xlim(5.0, 14.4)
from matplotlib.lines import Line2D
ax.legend(handles=[Line2D([], [], marker="s", ls="", color="#1B6CA8", label="reference force fields"),
                   Line2D([], [], marker="o", ls="", color="#C1443C", label="trained sets"),
                   Line2D([], [], marker="^", ls="", color="#9a9a9a", label="trained, spans the box"),
                   Line2D([], [], marker="*", ls="", color="#2A9D5C", ms=11,
                          label="prospective test")],
          frameon=False, loc="upper right")
fig.savefig(OUT / "contact_share_vs_hydration.png"); plt.close(fig)
print("wrote contact_share_vs_hydration.png")

# ---------------------------------------------------------------- Figure 3
series = {}
for lbl, f in (("dimer_80mer-4p-200iter-adagrad", "phase8b_pbc_stride40.json"),
               ("run5_martini21E", "run5_pbc_stride40.json"),
               ("dimer_80mer-8p-50iter-adagrad", "dimer_80mer-8p_pbc_stride40.json"),
               ("dimer_80mer-9p-50iter-sgd", "phase24_pbc_stride40.json"),
               ("dimer_80mer-9p-50iter-adagrad", "phase13f_pbc_stride40.json")):
    d = json.load(open(SP / f))
    series[lbl] = (np.array([x["time_ps"] / 1000 for x in d["frames"]]),
                   np.array([x["pbc"]["asphericity"] for x in d["frames"]]),
                   np.array([x["uncorrected"]["asphericity"] for x in d["frames"]]))
fig, axes = plt.subplots(1, 2, figsize=(10.4, 3.5), sharey=True)
names = {"dimer_80mer-4p-200iter-adagrad": ("four-parameter trained set", "#2A9D5C"),
         "dimer_80mer-8p-50iter-adagrad": ("eight-parameter, BB-BB frozen", "#7B5AA6"),
         "run5_martini21E": ("Martini 2.1-E reference", "#1B6CA8"),
         "dimer_80mer-9p-50iter-sgd": ("nine-parameter, gradient descent", "#C1443C"),
         "dimer_80mer-9p-50iter-adagrad": ("nine-parameter, Adagrad", "#E08A1E")}
for ax, idx, ttl in ((axes[0], 2, "as the descriptor suite computes it"),
                     (axes[1], 1, "with periodic images handled")):
    for k, (t, p, u) in series.items():
        lab, col = names[k]
        ax.plot(t, (u if idx == 2 else p), color=col, lw=1.4, label=lab)
    ax.axhline(0.5, color="0.45", ls="--", lw=0.9)
    ax.set_title(ttl); ax.set_xlabel("time (ns)"); ax.set_xlim(0, 1250)
axes[0].set_ylabel("aggregate asphericity")
axes[1].text(430, 0.545, "tube criterion, $>0.5$", fontsize=7.3, color="0.35")
axes[1].legend(frameon=False, loc="lower right", ncol=1, fontsize=7.6)
fig.savefig(OUT / "asphericity_timeseries.png"); plt.close(fig)
print("wrote asphericity_timeseries.png")

# ---------------------------------------------------------------- Figure 4
GROUPS = ["S_ring_S_ring","S_ring_T_ring","T_ring_T_ring","S_ring_backbone","T_ring_backbone",
          "S_ring_water","T_ring_water","backbone_backbone","backbone_water"]
LAM = {"S_ring_S_ring":.2/3,"S_ring_T_ring":.2/3,"T_ring_T_ring":.2/3,"S_ring_backbone":.01,
       "T_ring_backbone":.01,"S_ring_water":.25,"T_ring_water":.25,"backbone_backbone":.20,"backbone_water":.50}
PUB = {"S_ring_S_ring":1.0,"S_ring_T_ring":1.2304,"T_ring_T_ring":1.5563,"S_ring_backbone":1.2759,
       "T_ring_backbone":1.8257,"S_ring_water":1.0,"T_ring_water":1.3235,
       "backbone_backbone":0.9225,"backbone_water":0.9401}
def arrays(p):
    t = Path(p).read_text()
    return [np.array([float(v) for v in re.split(r"[,\s]+", b.strip()) if v])
            for b in re.findall(r"Array\(\[(.*?)\], dtype", t, flags=re.S)]
run = FOUT / "dimer_80mer/carved_droplet/dimer_80mer-9p-50iter-sgd/log"
grads = arrays(run/"grads.txt"); pars = arrays(run/"iter_params.txt")
loss = [float(x) for x in (run/"loss.txt").read_text().split()]
n = min(len(grads), len(pars), len(loss))
share = []
for j, g in enumerate(GROUPS):
    gr = np.mean([abs(grads[i][j]) for i in range(n)])
    dr = np.mean([abs(LAM[g]*pars[i][j]/loss[i]) for i in range(n)])
    share.append(100*dr/gr)
pen = np.array([LAM[g]*pars[-1][j]**2 for j, g in enumerate(GROUPS)]); pen = 100*pen/pen.sum()
fig, axes = plt.subplots(1, 2, figsize=(10.4, 3.4))
y = np.arange(len(GROUPS))[::-1]
lbl = [g.replace("_"," ").replace("S ring","inner ring").replace("T ring","outer ring") for g in GROUPS]
lbl = [l.replace("inner ring inner ring","inner ring / inner ring").replace("inner ring outer ring","inner ring / outer ring")
        .replace("outer ring outer ring","outer ring / outer ring").replace("inner ring backbone","inner ring / backbone")
        .replace("outer ring backbone","outer ring / backbone").replace("inner ring water","inner ring / water")
        .replace("outer ring water","outer ring / water").replace("backbone backbone","backbone / backbone")
        .replace("backbone water","backbone / water") for l in lbl]
axes[0].barh(y, share, color="#1B6CA8", height=0.62)
axes[0].set_yticks(y); axes[0].set_yticklabels(lbl)
axes[0].set_xlabel("drift term's share of that group's mean gradient (%)")
axes[0].set_title("What the prior contributes to the step", fontsize=9)
axes[1].barh(y, pen, color="#C1443C", height=0.62)
rlab = ["holds at 1.000" if abs(PUB[g]-1.0) < 1e-9 else f"moves $\\times${PUB[g]:.2f}" for g in GROUPS]
for i in range(len(GROUPS)):
    axes[1].text(pen[i] + 1.2, y[i], rlab[i], va="center", fontsize=7.2, color="0.25")
axes[1].set_yticks(y); axes[1].set_yticklabels([])
axes[1].set_xlabel("share of the final drift penalty (%)")
axes[1].set_title("Where the prior spends that penalty, and what the\npublished tube-forming sets do with each group", fontsize=9)
axes[1].set_xlim(0, 62)
fig.savefig(OUT / "drift_term.png"); plt.close(fig)
print("wrote drift_term.png")
print("figures in", OUT)

# ---------------------------------------------------------------- Figure 5
AX = json.load(open(SP / "axial_layering.json"))
order = [("phase24 (the imaged run)", "Trained Martini 3, nine parameters\n(the run in the image)"),
         ("Martini 2.1-E reference", "Martini 2.1-E reference"),
         ("phase8b (hollow, 4 parameters)", "Trained Martini 3, four parameters\n(the hollow one)")]
fig, axes = plt.subplots(1, 3, figsize=(11.4, 3.1), sharey=True)
for ax, (key, title) in zip(axes, order):
    d = AX[key]; z = np.array(d["z"])
    ax.plot(z, d["sc"], color=C["sc"], lw=1.4, label="outer ring (SC2, SC3)")
    ax.plot(z, d["bb"], color=C["bb"], lw=1.4, label="backbone (BB)")
    ax.fill_between(z, 0, d["sc"], color=C["sc"], alpha=0.18, lw=0)
    ax.fill_between(z, 0, d["bb"], color=C["bb"], alpha=0.18, lw=0)
    ax.set_title(title, fontsize=8.6)
    ax.set_xlabel("position along the long axis, $z$ (Å)")
    ax.set_xlim(z.min(), z.max())
    ax.text(0.03, 0.95, f"repeat {d['repeat']:.0f} Å\ncontrast {d['contrast']:.2f}\n"
                        f"corr(BB, ring) {d['seg']:+.2f}",
            transform=ax.transAxes, va="top", fontsize=7.4, color="0.25")
axes[0].set_ylabel("beads per 1 Å slab")
axes[0].legend(frameon=False, loc="upper right", fontsize=7.6)
fig.savefig(OUT / "axial_layering.png"); plt.close(fig)
print("wrote axial_layering.png")
