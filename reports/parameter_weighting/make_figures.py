#!/usr/bin/env python3
"""Figures for reports/parameter_weighting.pdf.

Provenance of every array below:

  * gradient magnitudes and realised steps
        FF_self_assembly_PMF/checks/check_update_rule_weighting.py
        (reads each run's own log/grads.txt and log/group_scales.txt)
  * sensitivity matrices, singular values, correlations
        FF_self_assembly_PMF/checks/check_two_profile_identifiability.py
        (phase13f's own iteration-0 reference bank, stock Martini 3)
  * the pinned-group profile and the two example force fields
        FF_self_assembly_PMF/checks/check_group_profile.py
  * the SC3/TC3-Q3 multipliers
        martini_v3.0.0.itp, [ nonbond_params ], target entries divided by stock

Run from anywhere; figures land next to this file.
"""
import json
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "figures")
os.makedirs(OUT, exist_ok=True)

DATA = os.path.join(HERE, "data.json")

GRAD, STEP, TGT, WARN, GREY = "#1B6CA8", "#C1443C", "#2A9D5C", "#E08A1E", "#666666"
plt.rcParams.update({"font.size": 9, "axes.grid": True, "grid.alpha": 0.25,
                     "axes.spines.top": False, "axes.spines.right": False})

with open(DATA) as handle:
    D = json.load(handle)

ORDER = D["order"]
PRETTY = {
    "S_ring_S_ring": "ring S ↔ ring S",
    "S_ring_T_ring": "ring S ↔ ring T",
    "T_ring_T_ring": "ring T ↔ ring T",
    "S_ring_backbone": "ring S ↔ backbone",
    "T_ring_backbone": "ring T ↔ backbone",
    "S_ring_water": "ring S ↔ water",
    "T_ring_water": "ring T ↔ water",
    "backbone_backbone": "backbone ↔ backbone",
    "backbone_water": "backbone ↔ water",
    "water_water": "water ↔ water",
}
labels = [PRETTY[g] for g in ORDER]

# ------------------------------------------------------------------ Figure 1
# What the loss asks for, and what the optimizer delivers, group by group.
run = D["runs"]["phase13f-dimer_80mer-split_5to9p-50iter"]
grad = np.array([run["mean_abs_gradient"][g] for g in ORDER])
step = np.array([run["mean_abs_step"][g] for g in ORDER])
lr = run["learning_rate"]

fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.9))
x = np.arange(len(ORDER))

ax = axes[0]
ax.bar(x, grad, color=GRAD, width=0.62)
ax.set_yscale("log")
ax.set_xticks(x)
ax.set_xticklabels(labels, rotation=38, ha="right", fontsize=7.6)
ax.set_ylabel("mean |∂L/∂ log ε multiplier|\n(dimensionless, over 50 iterations)")
ax.set_title("how sensitive the loss is to each group", fontsize=9.6)
ax.text(0.03, 0.93, f"largest ÷ smallest = {grad.max()/grad.min():.2f}×",
        transform=ax.transAxes, fontsize=8.4, color=GRAD, va="top")

ax = axes[1]
ax.bar(x, step, color=STEP, width=0.62)
ax.axhline(lr, color=GREY, ls="--", lw=1.1)
ax.text(-0.45, lr * 0.965, f"the learning rate, {lr}", fontsize=7.4, color=GREY,
        va="top", ha="left")
ax.set_ylim(0, lr * 1.28)
ax.set_xticks(x)
ax.set_xticklabels(labels, rotation=38, ha="right", fontsize=7.6)
ax.set_ylabel("mean |step in log ε multiplier|\nper iteration")
ax.set_title("how far each group actually moved", fontsize=9.6)
ax.text(0.03, 0.98, f"largest ÷ smallest = {step.max()/step.min():.2f}×",
        transform=ax.transAxes, fontsize=8.4, color=STEP, va="top")
fig.suptitle("Run phase13f (nine grouped Lennard-Jones ε multipliers, dimer and 80-mer "
             "free-energy curves, 50 Adagrad iterations)", fontsize=9.2, y=1.005)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig1_gradient_vs_step.png"), dpi=200, bbox_inches="tight")
plt.close(fig)

# ------------------------------------------------------------------ Figure 2
# Why: Adagrad's first step saturates at the learning rate.
g_axis = np.logspace(-2, 1.4, 400)
a0 = 0.1
frac = g_axis / np.sqrt(a0 + g_axis ** 2)
first = np.array([abs(v) for v in run["first_gradient"]])
first_frac = first / np.sqrt(a0 + first ** 2)
order_by_g = np.argsort(first)

fig, ax = plt.subplots(figsize=(7.6, 4.0))
ax.semilogx(g_axis, frac, color=GRAD, lw=2.0)
ax.axhline(1.0, color=GREY, ls="--", lw=1.0)
ax.text(0.0115, 1.015, "the learning-rate ceiling", fontsize=7.6, color=GREY, va="bottom")
ax.axvline(np.sqrt(a0), color=WARN, ls=":", lw=1.4)
ax.text(np.sqrt(a0) * 1.15, 0.10, "√0.1 = 0.316,\noptax's initial accumulator",
        fontsize=7.4, color=WARN)
ax.plot(first, first_frac, "o", ms=7.5, color=STEP, zorder=5,
        label="the nine gradients on iteration 0 of run phase13f")
lo, hi = order_by_g[0], order_by_g[-1]
ax.annotate(f"{labels[lo]}\n|gradient| {first[lo]:.2f}, step {100*first_frac[lo]:.0f} % of the ceiling",
            xy=(first[lo], first_frac[lo]), xytext=(0.022, 0.66), fontsize=7.4, color=STEP,
            arrowprops=dict(arrowstyle="->", color=STEP, lw=1.0))
ax.annotate(f"{labels[hi]}\n|gradient| {first[hi]:.2f}, step {100*first_frac[hi]:.0f} % of the ceiling",
            xy=(first[hi], first_frac[hi]), xytext=(3.6, 0.62), fontsize=7.4, color=STEP,
            arrowprops=dict(arrowstyle="->", color=STEP, lw=1.0))
n_saturated = int((first_frac > 0.9).sum())
ax.text(0.0115, 0.90, f"{first[hi]/first[lo]:.0f}× apart in gradient,\n"
        f"{first_frac.max()/first_frac.min():.1f}× apart in the step they take.\n"
        f"{n_saturated} of 9 are already within 10 % of the ceiling.",
        fontsize=8.0, color="#222222", va="top")
ax.set_xlabel("gradient magnitude |∂L/∂ log ε multiplier|")
ax.set_ylabel("step taken, as a fraction\nof the learning rate")
ax.set_ylim(0, 1.13)
ax.set_xlim(0.010, 25)
ax.set_title("Adagrad divides the gradient by its own accumulated magnitude,\n"
             "so past about 1 only the sign survives", fontsize=9.4)
ax.legend(loc="lower right", fontsize=7.8)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig2_adagrad_saturation.png"), dpi=200)
plt.close(fig)

# ------------------------------------------------------------------ Figure 3
# What every published tube-forming set asks of the nine trained groups, beside
# what the optimizer returned.
TUBE_SETS = ["SC4/SC4-Q4", "SC3/SC3-Q3", "SC4/SC5-Q4", "SC3/TC3-Q3"]
SET_COLOUR = {"SC4/SC4-Q4": "#1B6CA8", "SC3/SC3-Q3": "#2A9D5C",
              "SC4/SC5-Q4": "#7B52AB", "SC3/TC3-Q3": "#E08A1E"}
SET_TUBE_FRACTION = {"SC4/SC4-Q4": "0.58", "SC3/SC3-Q3": "0.54",
                     "SC4/SC5-Q4": "0.42", "SC3/TC3-Q3": "not quoted"}
allsets = D["all_sets"]
delivered = np.array([run["final_multiplier"][g] for g in ORDER])

fig, ax = plt.subplots(figsize=(11.2, 5.0))
n_series = len(TUBE_SETS) + 1
w = 0.80 / n_series
for k, name in enumerate(TUBE_SETS):
    vals = np.array([allsets[name]["groups"][g]["mult"] for g in ORDER])
    sigma_ok = max(abs(allsets[name]["groups"][g]["sigma_ratio"] - 1) for g in ORDER) < 0.05
    ax.bar(x + (k - n_series / 2 + 0.5) * w, vals, width=w, color=SET_COLOUR[name],
           label=f"{name}  (tube fraction {SET_TUBE_FRACTION[name]})"
                 + ("" if sigma_ok else "  \u2014 needs a bead-size change"),
           hatch="" if sigma_ok else "///", edgecolor="white", linewidth=0.4)
ax.bar(x + (n_series - 1 - n_series / 2 + 0.5) * w, delivered, width=w, color="#C1443C",
       label="phase13f, what the optimizer returned")
ax.axhline(1.0, color=GREY, ls="--", lw=1.2)
ax.text(len(ORDER) - 0.35, 1.012, "stock Martini 3", fontsize=7.4, color=GREY,
        va="bottom", ha="right")
for j, g in enumerate(ORDER):
    if all(abs(allsets[n]["groups"][g]["mult"] - 1.0) < 1e-12 for n in TUBE_SETS):
        ax.axvspan(j - 0.45, j + 0.45, color="#2A9D5C", alpha=0.10, lw=0, zorder=0)
ax.set_xticks(x)
ax.set_xticklabels(labels, rotation=38, ha="right", fontsize=7.8)
ax.set_ylabel("\u03b5 multiplier (\u00d7 stock Martini 3)")
ax.set_ylim(0.7, 2.12)
ax.legend(fontsize=7.6, loc="upper center", bbox_to_anchor=(0.5, -0.30), ncol=3,
          frameon=False, columnspacing=1.6)
ax.set_title("Every published tube-forming Martini 3 set holds the two shaded groups at exactly "
             "1.000.\nThe optimizer moves all nine by 11 to 19 %.", fontsize=9.6)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig3_required_vs_delivered.png"), dpi=200,
            bbox_inches="tight")
plt.close(fig)

# ------------------------------------------------------------------ Figure 4
# How many independent directions each observable can see.
fig, axes = plt.subplots(1, 2, figsize=(10.0, 3.9),
                         gridspec_kw={"width_ratios": [1.05, 1.5]})
ax = axes[0]
styles = [("dimer curve alone", D["singular"]["dimer"], GRAD, "-o"),
          ("80-mer detachment curve alone", D["singular"]["mer80"], TGT, "-s"),
          ("both curves together", D["singular"]["both"], STEP, "-^")]
for label, values, colour, marker in styles:
    ax.semilogy(np.arange(1, len(values) + 1), values, marker, color=colour, ms=4.5,
                lw=1.6, label=label)
ax.axhline(1.0, color=GREY, ls="--", lw=1.2)
ax.text(1.0, 1.12, "1 kJ/mol tolerance", fontsize=7.2, color=GREY, ha="left", va="bottom")
ax.set_xlabel("direction in the nine-parameter space, best-seen first")
ax.set_ylabel("how strongly that direction shows up\nin the curve (kJ/mol per unit log ε)")
ax.set_xticks(np.arange(1, 10))
ax.legend(fontsize=7.6, loc="upper right")
ax.set_title("Singular values of the sensitivity matrix", fontsize=9.4)

ax = axes[1]
names = ["dimer\nalone", "80-mer\nalone", "both\ntogether"]
mins = [D["corr"]["dimer"][0], D["corr"]["mer80"][0], D["corr"]["both"][0]]
meds = [D["corr"]["dimer"][1], D["corr"]["mer80"][1], D["corr"]["both"][1]]
maxs = [D["corr"]["dimer"][2], D["corr"]["mer80"][2], D["corr"]["both"][2]]
xx = np.arange(3)
ax.bar(xx, meds, width=0.5, color=[GRAD, TGT, STEP])
ax.errorbar(xx, meds, yerr=[np.array(meds) - np.array(mins), np.array(maxs) - np.array(meds)],
            fmt="none", ecolor="#333333", capsize=5, lw=1.2)
for j in range(3):
    ax.text(xx[j], maxs[j] + 0.035,
            f"{D['n_resolved'][['dimer','mer80','both'][j]]} of 9 directions\nabove tolerance",
            ha="center", fontsize=7.4)
ax.set_xticks(xx)
ax.set_xticklabels(names, fontsize=8.4)
ax.set_ylabel("|correlation| between the nine groups'\nsensitivity profiles (bar = median, "
              "whiskers = range)")
ax.set_ylim(0, 1.30)
ax.axhline(1.0, color=GREY, ls=":", lw=1.0)
ax.text(2.45, 1.005, "identical profiles:\nno information at all", fontsize=7.0, color=GREY,
        ha="right", va="bottom")
ax.set_title("How parallel the nine sensitivity profiles are", fontsize=9.4)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig4_identifiability.png"), dpi=200)
plt.close(fig)

# ------------------------------------------------------------------ Figure 5
# Pin one group anywhere in the search box; the other eight still fit.
prof = D["profile"]
fig, ax = plt.subplots(figsize=(7.8, 4.6))
mult = np.array(prof[ORDER[0]]["mult"])
cmap = plt.get_cmap("viridis")
for j, g in enumerate(ORDER):
    ax.plot(mult, prof[g]["rms"], "-o", ms=3.2, lw=1.4, color=cmap(j / (len(ORDER) - 1)),
            label=PRETTY[g])
ax.axhline(1.0, color=STEP, ls="--", lw=1.4)
ax.text(0.675, 1.02, "fit tolerance, 1.0 kJ/mol per bin", fontsize=7.6, color=STEP, va="bottom")
ax.axhline(D["landing_rms"], color=GREY, ls=":", lw=1.2)
ax.text(1.63, D["landing_rms"] + 0.03,
        f"where the optimizer landed, {D['landing_rms']:.3f} kJ/mol", fontsize=7.2,
        color=GREY, va="bottom", ha="right")
ax.set_xlabel("value the one pinned group's ε multiplier is held at")
ax.set_ylabel("best dimer-curve residual the other eight\ncan still reach (kJ/mol, root mean square)")
ax.axvspan(1.35, 1.65, color=WARN, alpha=0.12, lw=0)
ax.annotate("the one departure: backbone ↔ water above 1.3.\nIts smallest effective sample size there is\n"
            "0.13 to 0.005 of the stored frames, so the\nre-weighting no longer holds in this strip",
            xy=(1.44, 1.66), xytext=(0.85, 1.72), fontsize=7.2, color=WARN,
            arrowprops=dict(arrowstyle="->", color=WARN, lw=1.0))
ax.set_xlim(0.66, 1.65)
ax.set_ylim(0, 2.1)
ax.legend(fontsize=7.4, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.16),
          framealpha=0.0, handlelength=1.6, columnspacing=1.4)
ax.set_title("Pin one group anywhere in the [0.70, 1.60] search box: for eight of the nine,\n"
             "the other eight still fit the curve to a fifth of the tolerance", fontsize=9.3)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig5_profile.png"), dpi=200, bbox_inches="tight")
plt.close(fig)

# ------------------------------------------------------------------ Figure 6
# Two force fields, one curve.
grid = np.array(D["curves"]["grid"])
fitr = np.array(D["curves"]["fit"])
sel = np.array(D["curves"]["sel"])
fig, axes = plt.subplots(1, 2, figsize=(10.0, 3.9),
                         gridspec_kw={"width_ratios": [1.25, 1.0]})
ax = axes[0]
ax.plot(fitr, D["curves"]["w_target"], "k--", lw=2.0, label="target: Martini 2.1-E")
ax.plot(grid, D["curves"]["w_stock"], color=GREY, lw=1.4, label="stock Martini 3")
ax.plot(grid, D["curves"]["w_A"], color=GRAD, lw=1.9, label="force field A")
ax.plot(grid, D["curves"]["w_B"], color=STEP, lw=1.9, ls=(0, (4, 2)), label="force field B")
ax.set_xlim(0.4, 1.6)
ax.set_ylim(-9.0, 4.0)
ax.set_xlabel("separation r between the two molecules (nm)")
ax.set_ylabel("free energy w(r) (kJ/mol)")
ax.legend(fontsize=7.8, loc="lower right")
ax.text(0.42, -8.6, "A: residual 0.209 kJ/mol, well depth 6.987 kJ/mol\n"
        "B: residual 0.220 kJ/mol, well depth 7.009 kJ/mol\n"
        "target well depth 7.242 kJ/mol; tolerance 1.0 kJ/mol per bin",
        fontsize=7.2, color="#222222", va="bottom")
ax.set_title("Two force fields, one curve", fontsize=9.4)

ax = axes[1]
ratio = np.array(D["curves"]["mult_B"]) / np.array(D["curves"]["mult_A"])
colours = [STEP if abs(np.log(r)) > np.log(1.3) else GRAD for r in ratio]
ax.barh(x, ratio, color=colours, height=0.62)
ax.axvline(1.0, color=GREY, ls="--", lw=1.1)
ax.set_yticks(x)
ax.set_yticklabels(labels, fontsize=7.6)
ax.invert_yaxis()
ax.set_xlabel("force field B's ε multiplier ÷ force field A's")
ax.set_title("How different the two force fields are", fontsize=9.4)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig6_two_force_fields.png"), dpi=200)
plt.close(fig)

# ------------------------------------------------------------------ Figure 7
# Can the fit leave a group at exactly its stock value as a natural outcome?
sp = D["sparse"]
fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.2),
                         gridspec_kw={"width_ratios": [1.0, 1.35]})

ax = axes[0]
for label, colour, marker in [("dimer curve alone", GRAD, "-o"),
                              ("dimer + 80-mer", TGT, "-s")]:
    lam = np.array(sp[label]["lambdas"])
    ax.semilogx(lam, sp[label]["l1_nonzero"], marker, color=colour, ms=3.6, lw=1.6,
                label=f"L1 penalty, {label}")
    ax.semilogx(lam, sp[label]["l2_nonzero"], marker, color=colour, ms=3.6, lw=1.6,
                ls=":", alpha=0.75, label=f"L2 penalty, {label}")
ax.set_ylim(-0.4, 9.6)
ax.set_yticks(range(0, 10))
ax.set_xlabel("penalty strength \u03bb")
ax.set_ylabel("groups that moved off their stock value")
ax.set_title("(a) L2 can never leave a group untouched;\nL1 can", fontsize=10)
ax.legend(fontsize=6.8, loc="lower left", frameon=False)

ax = axes[1]
st = D["sparse2"]["stability"]
held_dimer = np.array(st["dimer curve alone"]["held_fraction"])
held_both = np.array(st["dimer + 80-mer"]["held_fraction"])
unanimous = set(D["sparse2"]["unanimous"])
movers = set(D["weighted_l1"]["movers"])
y = np.arange(len(ORDER))
ax.barh(y - 0.19, 100 * held_dimer, height=0.36, color=GRAD, label="L1 on the dimer curve alone")
ax.barh(y + 0.19, 100 * held_both, height=0.36, color=TGT, label="L1 on dimer + 80-mer")
for j, g in enumerate(ORDER):
    if g in unanimous:
        ax.axhspan(j - 0.45, j + 0.45, color="#2A9D5C", alpha=0.12, lw=0, zorder=0)
    elif g in movers:
        ax.axhspan(j - 0.45, j + 0.45, color=STEP, alpha=0.07, lw=0, zorder=0)
ax.axvline(50, color=GREY, ls="--", lw=1.0)
ax.text(51, -0.75, "half the bootstraps", fontsize=7.0, color=GREY, va="bottom")
ax.set_yticks(y)
ax.set_yticklabels(labels, fontsize=8)
ax.invert_yaxis()
ax.set_xlim(0, 104)
ax.set_xlabel("how often L1 leaves this group at exactly 1.000 (% of 300 bootstraps)")
ax.set_title("(b) and it picks the wrong ones. Green = the published sets hold it;\n"
             "red = they move it. L1 freezes both ring\u2194backbone groups.", fontsize=10)
ax.legend(fontsize=7.2, loc="lower right", frameon=False)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig7_sparsity.png"), dpi=200)
plt.close(fig)

# ------------------------------------------------------------------ Figure 8
# What the 1.0 kJ/mol fit tolerance controls.
fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.0))
tol_dirs = D["tolerance_directions"]
tols = sorted(float(t) for t in tol_dirs)
ax = axes[0]
for key, label, colour, marker in [("dimer", "dimer curve alone", GRAD, "-o"),
                                   ("mer80", "80-mer curve alone", TGT, "-s"),
                                   ("both", "both together", STEP, "-^")]:
    ax.semilogx(tols, [tol_dirs[str(t)][key] for t in tols], marker, color=colour,
                ms=5, lw=1.7, label=label)
ax.axvline(1.0, color=GREY, ls="--", lw=1.2)
ax.text(1.04, 1.6, "the value in use", fontsize=7.4, color=GREY)
ax.set_xticks(tols)
ax.set_xticklabels([f"{t:g}" for t in tols])
ax.set_yticks(range(0, 10))
ax.set_ylim(0, 9.6)
ax.set_xlabel("fit tolerance (kJ/mol per bin)")
ax.set_ylabel("directions counted as resolvable, of 9")
ax.set_title("(a) the dimer's answer moves with the tolerance;\nthe 80-mer's does not", fontsize=10)
ax.legend(fontsize=7.4, frameon=False, loc="lower left")

ax = axes[1]
fits = D["tolerance"]["fits"]
share = [100 * fits[f"{t}"]["pmf"] / (fits[f"{t}"]["pmf"] + fits[f"{t}"]["drift"]) for t in tols]
rms = [fits[f"{t}"]["rms"] for t in tols]
ax.semilogx(tols, share, "-o", color=GRAD, ms=5, lw=1.8)
ax.set_xticks(tols)
ax.set_xticklabels([f"{t:g}" for t in tols])
ax.set_xlabel("fit tolerance (kJ/mol per bin)")
ax.set_ylabel("share of the loss carried by the curve (%)", color=GRAD)
ax.tick_params(axis="y", labelcolor=GRAD)
ax.set_ylim(35, 105)
ax.axvline(1.0, color=GREY, ls="--", lw=1.2)
twin = ax.twinx()
twin.semilogx(tols, rms, "-s", color=STEP, ms=5, lw=1.8)
twin.set_ylabel("residual the fit reaches (kJ/mol)", color=STEP)
twin.tick_params(axis="y", labelcolor=STEP)
twin.grid(False)
# the twin axis re-enables the log minor ticks, which then overprint the five
# tolerance values this panel is actually sampled at
for axis in (ax, twin):
    axis.set_xscale("log")
    axis.set_xticks(tols)
    axis.set_xticklabels([f"{t:g}" for t in tols])
    axis.xaxis.set_minor_formatter(plt.NullFormatter())
    axis.xaxis.set_minor_locator(plt.NullLocator())
ax.set_title("(b) it is also the curve-versus-prior balance knob\n"
             "(50 Adagrad steps, same frozen bank)", fontsize=10)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig8_tolerance.png"), dpi=200)
plt.close(fig)

# ------------------------------------------------------------------ Figure 9
# The per-run identifiability profile, for the two runs that differ only in
# whether the 80-mer curve was also in the loss.
import glob
PERRUN = [("phase13e-dimer-split_5to9p-50iter", "dimer curve only"),
          ("phase13f-dimer_80mer-split_5to9p-50iter", "dimer + 80-mer")]
ROOT = os.path.join(HERE, "..", "..", "FF_self_assembly_PMF", "output")
panels = []
for run_name, subtitle in PERRUN:
    path = os.path.join(ROOT, run_name, "analysis", "overview", "identifiability.json")
    if os.path.exists(path):
        with open(path) as handle:
            panels.append((run_name, subtitle, json.load(handle)))
if len(panels) == 2:
    fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.4), sharey=True)
    cmap = plt.get_cmap("viridis")
    for ax, (run_name, subtitle, rep) in zip(axes, panels):
        groups = rep["groups"]
        prof = rep["profile"]
        for j, g in enumerate(groups):
            ax.plot(prof[g]["multiplier"], prof[g]["rms"], "-o", ms=3, lw=1.3,
                    color=cmap(j / max(len(groups) - 1, 1)), label=PRETTY.get(g, g))
        ax.axhline(1.0, color=STEP, ls="--", lw=1.3)
        n_free = sum(1 for g in groups if prof[g]["whole_box"])
        ax.set_xlabel("value the one pinned group is held at")
        ax.set_title(f"{subtitle}\n{n_free} of {len(groups)} groups can sit anywhere in the box; "
                     f"{rep['combined']['n_above_tolerance']} of {len(groups)} directions measured",
                     fontsize=9.4)
        ax.set_ylim(0, 3.0)
        ax.grid(alpha=0.25)
    axes[0].set_ylabel("best residual the other eight can still reach\n(kJ/mol, root mean square)")
    axes[0].text(0.72, 1.06, "fit tolerance", fontsize=7.4, color=STEP)
    axes[1].legend(fontsize=6.6, ncol=2, frameon=False, loc="upper center")
    fig.suptitle("The same nine groups, the same dimer target, measured at each run's own landing "
                 "point", fontsize=10.4)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(os.path.join(OUT, "fig9_perrun.png"), dpi=200)
    plt.close(fig)
else:
    print("fig9 skipped: run identifiability_report.py on both runs first")

# ------------------------------------------------------------------ Figure 10
# What every update rule the CLI accepts does to the loss's own per-group
# weighting, and what it costs in sampling validity.
alt = D["alternatives9"]
FAMILY = {
    "sgd, lr 0.02": "plain", "sgd, lr 0.005": "plain",
    "adagrad, lr 0.02 (the default)": "per-coordinate", "adam, lr 0.02": "per-coordinate",
    "rmsprop, lr 0.02": "per-coordinate", "yogi, lr 0.02": "per-coordinate",
    "lamb, lr 0.02": "layer-wise", "lars, lr 0.02": "layer-wise",
    "fromage, lr 0.02": "layer-wise",
    "Levenberg-Marquardt (not on the CLI)": "curvature",
}
FAMILY_COLOUR = {"plain": GRAD, "per-coordinate": STEP, "layer-wise": WARN, "curvature": TGT}
SHORT = {"sgd, lr 0.02": "sgd, lr 0.02", "sgd, lr 0.005": "sgd, lr 0.005",
         "adagrad, lr 0.02 (the default)": "adagrad (default)", "adam, lr 0.02": "adam",
         "rmsprop, lr 0.02": "rmsprop", "yogi, lr 0.02": "yogi", "lamb, lr 0.02": "lamb",
         "lars, lr 0.02": "lars", "fromage, lr 0.02": "fromage",
         "Levenberg-Marquardt (not on the CLI)": "Lev.-Marquardt"}
# Two rules produce a high correlation for reasons that make them unusable here,
# so the bar must not be read as a recommendation.
VOID = {"fromage, lr 0.02": "never moved: it scales by the parameter vector's length,\nwhich is zero at the start every run here uses",
        "lars, lr 0.02": "left the region where re-weighting is valid\n(smallest effective sample size 0.035)"}
rows = sorted(alt, key=lambda k: -alt[k]["corr_with_sensitivity"])

fig, axes = plt.subplots(1, 2, figsize=(14.0, 5.0),
                         gridspec_kw={"width_ratios": [1.12, 1.0]})
ax = axes[0]
y = np.arange(len(rows))
for i, k in enumerate(rows):
    v = alt[k]["corr_with_sensitivity"]
    ax.barh(i, v, color=FAMILY_COLOUR[FAMILY[k]], height=0.66,
            hatch="////" if k in VOID else None,
            edgecolor="white" if k in VOID else "none", linewidth=0.0)
    if k in VOID:
        ax.text(v + 0.03, i, VOID[k], fontsize=6.4, va="center", color="#444444")
ax.axvline(0.0, color="#333333", lw=1.0)
ax.axvline(1.0, color=GREY, ls="--", lw=1.1)
ax.set_yticks(y)
ax.set_yticklabels([SHORT[k] for k in rows], fontsize=8.4)
ax.invert_yaxis()
ax.set_xlim(-0.55, 2.35)
ax.set_xticks([-0.5, -0.25, 0.0, 0.25, 0.5, 0.75, 1.0])
ax.set_xlabel("correlation between how sensitive the loss is to a group\nand how far that group moved")
ax.set_title("(a) does the rule keep the loss's own weighting?\nhatched bars are artefacts, not recommendations",
             fontsize=10)
handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in FAMILY_COLOUR.values()]
ax.legend(handles, FAMILY_COLOUR.keys(), fontsize=7.0, loc="lower right", frameon=False,
          title="rule family", title_fontsize=7.2, bbox_to_anchor=(1.0, 0.02))
ax.grid(alpha=0.25, axis="x")

ax = axes[1]
# Hand-placed label offsets: adam and yogi land on top of each other otherwise.
OFF = {"adam, lr 0.02": (7, 7), "yogi, lr 0.02": (7, -12),
       "rmsprop, lr 0.02": (7, -12), "adagrad, lr 0.02 (the default)": (7, 6),
       "sgd, lr 0.005": (-8, -14), "sgd, lr 0.02": (8, -12),
       "Levenberg-Marquardt (not on the CLI)": (6, 10),
       "lamb, lr 0.02": (8, 4), "fromage, lr 0.02": (-10, -14), "lars, lr 0.02": (-12, 8)}
for k in rows:
    r = alt[k]
    ax.scatter(r["loss"], r["min_n_eff"], s=64, color=FAMILY_COLOUR[FAMILY[k]], zorder=3,
               edgecolor="white", linewidth=0.8)
    dx, dy = OFF[k]
    ax.annotate(SHORT[k], (r["loss"], r["min_n_eff"]), fontsize=7.4,
                xytext=(dx, dy), textcoords="offset points",
                ha="right" if dx < 0 else "left")
ax.axhline(0.30, color=STEP, ls="--", lw=1.1)
ax.text(7.6, 0.315, "below this line the re-weighting is not trustworthy",
        fontsize=7.0, color=STEP, ha="right", va="bottom")
ax.set_xscale("log")
ax.set_xlim(0.28, 8.0)
ax.set_xlabel("loss reached after 50 steps (lower is a better fit)")
ax.set_ylabel("smallest per-window effective sample size\n(higher is a more trustworthy estimate)")
ax.set_ylim(-0.06, 1.14)
ax.set_title("(b) fit quality against sampling validity\nthe useful corner is upper left", fontsize=10)
ax.grid(alpha=0.25)
fig.suptitle("Every update rule --optimizer-type accepts, on the same loss, the same frozen bank, "
             "the same 50 steps and the same bounds", fontsize=10.4)
fig.tight_layout(rect=(0, 0, 1, 0.93))
fig.savefig(os.path.join(OUT, "fig10_optimizer_families.png"), dpi=200)
plt.close(fig)

# ------------------------------------------------------------------ Figure 11
# The held-out 800-molecule tests: what the two trusted metrics say, and the
# mechanism that puts phase23 at the extreme of one of them.
H = D["heldout"]
runs, refs = H["runs"], H["refs"]
M21 = [v["BB_BB"] for k, v in refs.items() if k.startswith("ff21")]
M3R = [v["BB_BB"] for k, v in refs.items() if k.startswith("ff3") or "default" in k]
SGD = "phase23-dimer-split_5to9p-50iter-sgd"
TWIN = "phase13e-dimer-split_5to9p-50iter"

def short(r):
    return r.split("-")[0]

fig, axes = plt.subplots(1, 2, figsize=(13.6, 5.0))

ax = axes[0]
ax.axhspan(min(M21), max(M21), color=TGT, alpha=0.16, zorder=0)
ax.text(4.98, (min(M21) + max(M21)) / 2, " Martini 2.1 reference band\n (6 simulations)",
        fontsize=7.4, color=TGT, va="center", ha="right")
ax.axhspan(min(M3R), max(M3R), color=GREY, alpha=0.14, zorder=0)
ax.text(4.98, (min(M3R) + max(M3R)) / 2, " stock Martini 3 (4 simulations)",
        fontsize=7.4, color=GREY, va="center", ha="right")
for r, v in runs.items():
    if v["ap_tail"] is None:
        continue
    is_sgd, is_twin = r == SGD, r == TWIN
    c = GRAD if is_sgd else (STEP if is_twin else "#9aa4ae")
    ax.scatter(v["ap_tail"], v["contact"]["BB_BB"], s=110 if (is_sgd or is_twin) else 46,
               color=c, zorder=4 if (is_sgd or is_twin) else 3,
               edgecolor="white", linewidth=1.0, marker="D" if is_sgd else "o")
    if is_sgd or is_twin:
        ax.annotate(short(r) + ("  (plain gradient descent)" if is_sgd else "  (Adagrad twin)"),
                    (v["ap_tail"], v["contact"]["BB_BB"]), fontsize=8.0, fontweight="bold", color=c,
                    xytext=(-10, 10 if is_sgd else -16), textcoords="offset points", ha="left")
ax.annotate("", xy=(runs[SGD]["ap_tail"], runs[SGD]["contact"]["BB_BB"]),
            xytext=(runs[TWIN]["ap_tail"], runs[TWIN]["contact"]["BB_BB"]),
            arrowprops=dict(arrowstyle="->", color="#666666", lw=1.3, ls="--"))
ax.axvspan(3.3, 3.8, color=WARN, alpha=0.13, zorder=0)
ax.set_xlim(3.24, 5.06)
ax.text(3.55, 12.95, "where the source paper's\ntubes clustered", fontsize=7.0, color=WARN, ha="center", va="top")
ax.set_xlabel("aggregation propensity, last five frames\n(no run reaches the source paper's tube band)")
ax.set_ylabel("backbone $\\leftrightarrow$ backbone contact share (%)")
ax.set_title("(a) the two trusted held-out metrics disagree\nabout the same pair of runs", fontsize=10)
ax.grid(alpha=0.25)

ax = axes[1]
xs = [v["scales"]["backbone_water"] for v in runs.values() if "backbone_water" in v["scales"]]
ys = [v["contact"]["BB_BB"] for v in runs.values() if "backbone_water" in v["scales"]]
ax.axhspan(min(M21), max(M21), color=TGT, alpha=0.16, zorder=0)
for r, v in runs.items():
    if "backbone_water" not in v["scales"]:
        continue
    is_sgd, is_twin = r == SGD, r == TWIN
    c = GRAD if is_sgd else (STEP if is_twin else "#9aa4ae")
    ax.scatter(v["scales"]["backbone_water"], v["contact"]["BB_BB"],
               s=110 if (is_sgd or is_twin) else 46, color=c, zorder=4 if (is_sgd or is_twin) else 3,
               edgecolor="white", linewidth=1.0, marker="D" if is_sgd else "o")
    if is_sgd or is_twin:
        ax.annotate(short(r), (v["scales"]["backbone_water"], v["contact"]["BB_BB"]),
                    fontsize=8.0, fontweight="bold", color=c,
                    xytext=(8, -3), textcoords="offset points")
z = np.polyfit(xs, ys, 1)
xg = np.linspace(min(xs) - 0.01, max(xs) + 0.01, 50)
ax.plot(xg, np.polyval(z, xg), color="#666666", lw=1.2, ls="--", zorder=2)
rr = np.corrcoef(xs, ys)[0, 1]
ax.text(0.04, 0.05, f"Pearson $r$ = {rr:+.3f}   (n = {len(xs)})", transform=ax.transAxes,
        fontsize=8.4, bbox=dict(fc="white", ec="#cccccc", alpha=0.9, boxstyle="round,pad=0.4"))
ax.set_xlabel("trained backbone $\\leftrightarrow$ water multiplier at the landing point\n"
              "(lower means backbone solvation was weakened)")
ax.set_ylabel("backbone $\\leftrightarrow$ backbone contact share (%)")
ax.set_title("(b) the mechanism: weakening backbone solvation\ndrives backbones onto each other",
             fontsize=10)
ax.grid(alpha=0.25)

fig.suptitle("Fourteen held-out 800-molecule tests, each at its own run's landing point. "
             "None produced a tube.", fontsize=10.4)
fig.tight_layout(rect=(0, 0, 1, 0.93))
fig.savefig(os.path.join(OUT, "fig11_heldout_tests.png"), dpi=200)
plt.close(fig)

print("wrote", len(os.listdir(OUT)), "figures to", OUT)

# ============================================================ figure 12
# The three published bead-swap sets on the dimer curve the optimizer is aimed
# at, against stock Martini 3, the Martini 2.1-E target and every finished
# run's landing point.
#
# ⚑ EVERY NUMBER HERE WAS RE-DERIVED ON 24 AUGUST 2026. The nine pstar-* runs
# were biased along a coordinate that is not the geometric centre, because
# opt_wet_m3.py's pull weights are 1/m for the STOCK bead masses and a bead
# swap changes two of them. The values below come from MBAR on the geometric
# centre, recovered from those same trajectories; the earlier, wrong reading
# had all three swaps at 0.06-0.51 kJ/mol.
#
# STILL-TRAINING RUNS ARE EXCLUDED BY A RULE, NOT BY NAME: a run enters the
# strip only if it logged at least 40 of its 50 iterations. phase4's two-step
# smoke test and any run caught mid-flight are out; nothing has to be listed.
FINISHED_MIN_ITERS = 40
PSTAR_ORDER = ["stock Martini 3", "SC4/SC4-Q4", "SC3/SC3-Q3", "SC4/SC5-Q4"]
TARGET_DEPTH, TARGET_B22 = 7.2418, -17.0546
BAND_LO, BAND_HI = 5.50, 7.24

P = D["pstar"]
finished = {k: v for k, v in D["trained"].items()
            if v["iterations"] >= FINISHED_MIN_ITERS}

fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.5))
for ax, key, label, target, band in (
        (axes[0], "depth", "dimer well depth (kJ/mol)", TARGET_DEPTH, (BAND_LO, BAND_HI)),
        (axes[1], "b22", "second virial coefficient $B_{22}$ (nm$^3$)", TARGET_B22, None)):
    xs = np.arange(len(PSTAR_ORDER))
    means = [P[name][key]["mean"] for name in PSTAR_ORDER]
    sds = [P[name][key]["sd"] for name in PSTAR_ORDER]
    ns = [P[name][key]["n"] for name in PSTAR_ORDER]

    if band is not None:
        ax.axhspan(band[0], band[1], color=TGT, alpha=0.10, zorder=0)
    ax.axhline(target, color=TGT, lw=1.6, ls="--", zorder=2)
    ax.axhline(0.0, color=GREY, lw=0.8, zorder=1)

    ax.bar(xs, means, yerr=sds, capsize=4, width=0.58, zorder=3,
           color=["#9aa4ae"] + [WARN] * 3, edgecolor="white", linewidth=1.0,
           error_kw=dict(ecolor="#333333", lw=1.1))
    # The replica count sits just outside each bar's error bar, on whichever
    # side the bar points, so it never lands on a tick label or inside a bar.
    for x, m, sd, n in zip(xs, means, sds, ns):
        tip = m + sd if m >= 0 else m - sd
        ax.annotate(f"n = {n}", (x, tip), fontsize=7.6, color="#333333", ha="center",
                    va="bottom" if m >= 0 else "top",
                    xytext=(0, 5 if m >= 0 else -5), textcoords="offset points")

    strip_x = len(PSTAR_ORDER) + 0.30
    vals = [v[key] for v in finished.values() if v[key] is not None]
    rng = np.random.default_rng(0)
    ax.scatter(strip_x + rng.uniform(-0.20, 0.20, len(vals)), vals, s=34,
               color=GRAD, alpha=0.85, edgecolor="white", linewidth=0.7, zorder=4)

    # The independent phase0_preflight campaign, which used the correct weights
    # from the start. Only SC4/SC4-Q4 overlaps this panel's sets.
    if key == "depth":
        ref = D["pstar"]["_phase0"]
        for name, xi in (("sc4sc4q4", 1), ("stock", 0)):
            ax.errorbar(xi + 0.30, ref[name]["depth"], yerr=ref[name]["depth_err"],
                        fmt="D", ms=5.5, color="#7c3aed", capsize=3, zorder=6,
                        markeredgecolor="white", markeredgewidth=0.8,
                        label="independent 2026-08 campaign" if xi == 1 else None)
        ax.legend(loc="upper left", fontsize=7.6, frameon=True, framealpha=0.9)

    ax.set_xticks(list(xs) + [strip_x])
    ax.set_xticklabels(PSTAR_ORDER + [f"trained sets\n({len(vals)} runs)"], fontsize=8.2)
    ax.set_ylabel(label)
    ax.set_xlim(-0.7, strip_x + 0.7)

axes[0].annotate("Martini 2.1-E target 7.24", (0.30, TARGET_DEPTH), fontsize=7.8,
                 color=TGT, va="bottom", xytext=(2, 3), textcoords="offset points")
axes[0].annotate("success band", (len(PSTAR_ORDER) - 0.45, BAND_LO), fontsize=7.6,
                 color=TGT, va="bottom")
axes[1].annotate("Martini 2.1-E target $-17.05$", (0.02, TARGET_B22), fontsize=7.8,
                 color=TGT, va="bottom", xytext=(2, 3), textcoords="offset points")
axes[1].annotate("repulsive above this line", (1.0, 0.0), fontsize=7.6, color=GREY,
                 va="top", ha="right", xycoords=("axes fraction", "data"),
                 xytext=(-4, -4), textcoords="offset points")

fig.suptitle("Changing bead sizes crosses most of the dimer free-energy gap that stock Martini 3 "
             "leaves open.", fontsize=10.4)
fig.tight_layout(rect=(0, 0, 1, 0.93))
fig.savefig(os.path.join(OUT, "fig12_pstar_beadswaps.png"), dpi=200)
plt.close(fig)

# ============================================================ figure 13
# Can each rule on --optimizer-type learn HOW FAR each group should move?
# Every rule is handed the SAME fixed gradient for 50 steps from log s = 0,
# so the spread of the distances travelled is a property of the rule alone.
# The gradient's own components span 8.12x: a rule that passes the loss's
# weighting through spans 8.12, one that erases it spans 1.00.
CAP = D["capacity"]
GRAD_SPREAD = CAP["gradient_spread"]
FAMILY_COLOUR = {"plain": GRAD, "per-coordinate": STEP,
                 "layer-wise": WARN, "curvature": TGT}
NOTE = {
    "lars lr 0.02": "keeps it only because its trust ratio\ncollapses to a plain step at $\\log s = 0$;\n"
                    "smallest effective sample size 0.035",
    "fromage lr 0.02": "never moves: its step at $\\log s = 0$\nis $1.6\\times10^{-8}$, because it scales\n"
                       "by the parameter vector's length",
    "lbfgs lr 0.02": "raises a TypeError on its first step;\nnever been callable in this fork",
}
ARTEFACT = {"lars lr 0.02", "fromage lr 0.02"}

rows = []
for key, v in CAP["rules"].items():
    if not v.get("runnable"):
        rows.append((key, v["family"], None))
        continue
    rows.append((key, v["family"], v["start_0"]["spread"]))
rows.sort(key=lambda r: (-1 if r[2] is None else r[2]))

fig, ax = plt.subplots(figsize=(9.6, 4.6))
ys = np.arange(len(rows))
for y, (key, fam, spread) in zip(ys, rows):
    label = key.replace(" lr ", ", lr ")
    if spread is None:
        ax.barh(y, GRAD_SPREAD, color="#dddddd", edgecolor="#999999", height=0.62,
                hatch="//", zorder=3)
    else:
        # An artefact bar is drawn pale and hatched: its number is real but it
        # is not the rule working, so it must not read as an endorsement.
        ax.barh(y, spread, color=FAMILY_COLOUR[fam], height=0.62, zorder=3,
                alpha=0.30 if key in ARTEFACT else 1.0,
                hatch="//" if key in ARTEFACT else None,
                edgecolor="white" if key not in ARTEFACT else "#8a5a10", linewidth=1.0)
    if key in NOTE:
        ax.annotate(NOTE[key], (min(spread or GRAD_SPREAD, GRAD_SPREAD) + 0.15, y),
                    fontsize=7.0, va="center", ha="left", color="#444444")

ax.axvline(GRAD_SPREAD, color=GREY, lw=1.4, ls="--", zorder=4)
ax.axvline(1.0, color=GREY, lw=1.0, ls=":", zorder=4)
ax.annotate(f"the loss asked for {GRAD_SPREAD:.2f}", (GRAD_SPREAD, len(rows) - 0.35),
            fontsize=8.0, color="#333333", ha="right", va="bottom",
            xytext=(-4, 0), textcoords="offset points")
ax.annotate("1.00 = every group moved the same distance", (1.0, -1.35), fontsize=8.0,
            color="#333333", ha="left", va="center", xytext=(5, 0),
            textcoords="offset points")

ax.set_yticks(ys)
ax.set_yticklabels([r[0].replace(" lr ", ", lr ")
                    + ("  (artefact)" if r[0] in ARTEFACT else "")
                    for r in rows], fontsize=8.6)
ax.set_xlabel("spread of the distance travelled across the nine groups\n"
              "(largest divided by smallest, one fixed gradient, 50 steps)")
ax.set_xlim(0, GRAD_SPREAD + 5.6)
ax.set_ylim(-1.8, len(rows) - 0.2)
handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in FAMILY_COLOUR.values()]
ax.legend(handles, FAMILY_COLOUR.keys(), title="rule family", fontsize=8.0,
          title_fontsize=8.2, loc="lower right", frameon=True)
ax.set_title("Of the nine rules on the flag, only one passes the loss's per-group "
             "weighting into the step.", fontsize=10.4)
ax.grid(axis="y", alpha=0)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig13_optimizer_capacity.png"), dpi=200)
plt.close(fig)
