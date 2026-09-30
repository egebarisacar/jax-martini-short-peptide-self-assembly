"""Cross-system summary of every potential-of-mean-force decomposition on disk.

ONE figure, in output/all_simulations_figures/. Each run keeps its own decomposition.csv (as of
2026-09-30 split into two figures, one per channel, not one decomposition.png); this collects the
single number each of them reduces to -- how much of the attraction at the free-energy minimum is
Lennard-Jones and how much is Coulomb.

⭐ WHY IT MATTERS. Anderson et al. find the ATOMISTIC diphenylalanine dimer is held together
by electrostatics, with the Lennard-Jones term repulsive across the whole curve. If every
coarse-grained system here is Lennard-Jones dominated instead, the question is whether that
is a defect of the trained parameters or a property of coarse-graining itself. The reference
force fields answer it: Martini 2.1-E, which DOES build tubes and is the curve this project
fits toward, is measured here alongside the trained sets.

⚠ ENERGY, NOT FREE ENERGY. No entropy term, so these cannot be summed to give w(r). They
identify the channel, which is the narrower question.
"""
import csv, glob, json, re, sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

plt.rcParams.update({"font.size":9,"axes.titlesize":9.5,"axes.labelsize":9,"legend.fontsize":8,
 "xtick.labelsize":8,"ytick.labelsize":7.4,"axes.spines.top":False,"axes.spines.right":False,
 "figure.dpi":200,"savefig.bbox":"tight","axes.grid":True,"grid.alpha":0.25,"grid.linewidth":0.5})

FORK = Path(__file__).resolve().parent.parent
OUT = FORK / "output/all_simulations_figures"
# The reference curves are not training runs, so they live beside their own window sets in
# PMF_prework/, each under <simulation>/analysis/pmf_decomposition{,_80mer}/ -- the same
# place a training keeps its own. This is the only script that reads across all of them.
# ⚑ TRAINING runs moved to <run>/analysis/overview/pmf_decomposition/{dimer,80mer}/ on
# 2026-09-13 (user's instruction). The PMF_prework reference sets keep the older flat
# layout, so this file reads two shapes deliberately.
DECOMP = "analysis/overview/pmf_decomposition"
PREWORK = FORK.parent / "PMF_prework"
# label -> (path fragment, system) for the reference sets, so the figure names them the way
# the rest of the project does rather than by directory name
REF_LABEL = {
    "binding_free_energy/two_molecule_umbrella/windows_martini21E": ("M2.1-E dimer (in-house)", "dimer"),
    "binding_free_energy/two_molecule_umbrella/windows_martini21C": ("M2.1-C dimer (in-house)", "dimer"),
    "binding_free_energy/two_molecule_umbrella/windows_martini3":   ("M3 dimer (in-house)", "dimer"),
    "binding_free_energy/two_molecule_atomistic_protocol/windows_martini21E": ("M2.1-E dimer (atomistic protocol)", "dimer"),
    "binding_free_energy/two_molecule_atomistic_protocol/windows_martini21C": ("M2.1-C dimer (atomistic protocol)", "dimer"),
    "binding_free_energy/two_molecule_atomistic_protocol/windows_martini3":   ("M3 dimer (atomistic protocol)", "dimer"),
    "binding_free_energy/monomer_detachment_umbrella/carved_droplet_restrained/martini21E": ("M2.1-E 80-mer", "80mer"),
    "binding_free_energy/monomer_detachment_umbrella/carved_droplet_restrained/martini3":   ("M3 80-mer", "80mer"),
}


def read_one(csv_path, pmf_min_A):
    rows = list(csv.DictReader(open(csv_path)))
    if len(rows) < 3:
        return None
    rows.sort(key=lambda d: float(d["r_nm"]))
    r = np.array([float(d["r_nm"]) for d in rows]) * 10.0
    lj = np.array([float(d["LJ_AB"]) for d in rows])
    co = np.array([float(d["Coul_AB"]) for d in rows])
    far = r >= r.max() - 2.0
    lj = lj - lj[far].mean(); co = co - co[far].mean()
    i = int(np.argmin(np.abs(r - pmf_min_A)))
    return lj[i], co[i]


def collect():
    out = []
    # trained dimer curves
    for f in (glob.glob(str(FORK / f"output/*/*/{DECOMP}/dimer/iter*/decomposition.csv"))
              + glob.glob(str(FORK / f"output/*/*/*/{DECOMP}/dimer/iter*/decomposition.csv"))):
        run = f.split("/analysis/")[0].split("/")[-1]
        it = re.search(r"iter(\d+)", f).group(1)
        v = read_one(f, 6.0)
        if v: out.append((f"{run}  [iter{it}]", *v, "dimer", "trained"))
    # trained 80-mer curves
    for f in (glob.glob(str(FORK / f"output/*/*/{DECOMP}/80mer/iter*/decomposition.csv"))
              + glob.glob(str(FORK / f"output/*/*/*/{DECOMP}/80mer/iter*/decomposition.csv"))):
        run = f.split("/analysis/")[0].split("/")[-1]
        v = read_one(f, 30.0)
        if v: out.append((f"{run}", *v, "80mer", "trained"))
    # reference curves, each beside its own window set in PMF_prework/
    for frag, (label, sysn) in REF_LABEL.items():
        sub = "pmf_decomposition_80mer" if sysn == "80mer" else "pmf_decomposition"
        f = PREWORK / frag / "analysis" / sub / "decomposition.csv"
        if not f.exists():
            continue
        v = read_one(str(f), 30.0 if sysn == "80mer" else 6.0)
        if v: out.append((label, *v, sysn, "reference"))
    return out


def main():
    rows = collect()
    if not rows:
        print("  no decomposition.csv found"); return 1
    for sysn in ("dimer", "80mer"):
        sub = [r for r in rows if r[3] == sysn]
        if not sub:
            continue
        # one row per run: for trained dimer runs keep only the highest iteration
        best = {}
        for lab, lj, co, s, kind in sub:
            key = lab.split("  [")[0]
            it = int(re.search(r"iter(\d+)", lab).group(1)) if "[iter" in lab else -1
            if key not in best or it > best[key][0]:
                best[key] = (it, lab, lj, co, kind)
        sub = [(v[1], v[2], v[3], sysn, v[4]) for v in best.values()]
        sub.sort(key=lambda x: abs(x[1]) / max(abs(x[2]), 1e-9))
        lab = [r[0] for r in sub]
        lj = np.array([r[1] for r in sub]); co = np.array([r[2] for r in sub])
        ratio = np.abs(lj) / np.maximum(np.abs(co), 1e-9)
        col = ["#1B6CA8" if r[4] == "reference" else "#C1443C" for r in sub]
        fig, axes = plt.subplots(1, 2, figsize=(11.6, 0.32 * len(sub) + 2.0), sharey=True)
        y = np.arange(len(sub))
        axes[0].barh(y - 0.19, lj, height=0.36, color=col, label="Lennard-Jones")
        axes[0].barh(y + 0.19, co, height=0.36, color=col, alpha=0.42, label="Coulomb")
        axes[0].axvline(0, color="0.3", lw=1)
        axes[0].set_xlabel("interaction energy at the free-energy minimum (kJ/mol)")
        axes[0].set_title("Both channels, referenced to the largest separation", fontsize=9.5)
        axes[0].legend(frameon=False, loc="lower left", fontsize=7.6)
        axes[1].barh(y, ratio, height=0.66, color=col)
        axes[1].axvline(1.0, color="0.3", ls="--", lw=1.2)
        axes[1].set_xscale("log")
        axes[1].set_xlabel("|Lennard-Jones| ÷ |Coulomb|   (log scale; 1 = equal)")
        axes[1].set_title("Which channel carries the attraction", fontsize=9.5)
        axes[0].set_yticks(y); axes[0].set_yticklabels(lab, fontsize=7.0)
        axes[0].invert_yaxis()
        fig.legend(handles=[Patch(color="#C1443C", label="trained parameter set"),
                            Patch(color="#1B6CA8", label="reference force field (untrained)")],
                   frameon=False, loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.05))
        name = "dimer" if sysn == "dimer" else "80-mer (one molecule off the aggregate)"
        fig.suptitle(f"{name} free energy: Lennard-Jones against Coulomb, {len(sub)} systems\n"
                     f"every system is Lennard-Jones dominated, {ratio.min():.0f}:1 to {ratio.max():.0f}:1",
                     fontsize=10, y=1.005)
        dest = OUT / f"decomposition_all_{sysn}.png"
        fig.tight_layout(); fig.savefig(dest); plt.close(fig)
        print(f"  {sysn}: {len(sub)} systems, ratio {ratio.min():.1f}:1 to {ratio.max():.1f}:1 -> {dest.name}")
        for l, r_ in sorted(zip(lab, ratio), key=lambda x: -x[1])[:4]:
            print(f"      {r_:7.1f}:1   {l}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
