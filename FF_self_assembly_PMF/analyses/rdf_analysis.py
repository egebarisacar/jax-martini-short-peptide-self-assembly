#!/usr/bin/env python3
"""rdf_analysis.py -- per-bead-pair radial distribution functions for one
simulation, written to <analysis_dir>/rdf/.

WHY THIS EXISTS. The only radial distribution function any simulation carried was
descriptor_results/adi_results/rdf_plot_*.png: a single unlabelled curve with no
statement of which beads it describes, so it could not be read (user, 2026-08-23).

THE NINE PAIRS ARE THE OPTIMIZER'S OWN NINE TRAINED GROUPS
(opt_wet_m3.GROUP_ORDER_SPLIT), so an RDF panel lines up column for column with the
contact-share tables and the nonbonded parameter table. One definition of the bead
classification across every figure in the fork:

    inner ring  SC1          outer ring  SC2 + SC3          backbone  BB
    water       W / SW / TW  (only W is ever instantiated; see the census, Q59.1)

EVERY PLOT CARRIES TWO CURVES (user 1.4): the simulation itself as a solid blue
line, and Martini 2.1-E as a green dashed line on the same axes, so a shape can be
compared against the reference without opening a second figure. The reference is
sixff_panel_800mol/run5_martini21E, computed once and cached to
output/rdf_reference_martini21E.npz; every later run reads the cache.

NORMALISED TO 0-1 (user 1.3), each curve by its own maximum. That is what makes the
two curves comparable at all: an unnormalised g(r) depends on the bead count and the
box, which differ between force fields. It also means these plots carry SHAPE and
PEAK POSITION, never absolute coordination -- read the contact-count tables for
that.

INTERMOLECULAR ONLY for the peptide-peptide pairs: MDAnalysis's exclusion_block
removes the 8 beads of a molecule from their own histogram, so an intramolecular
ring-backbone pair cannot masquerade as a contact. Peptide-water pairs need no
exclusion.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as onp

HERE = Path(__file__).resolve().parent
FORK = HERE.parent

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import MDAnalysis as mda
from MDAnalysis.analysis.rdf import InterRDF

REFERENCE_DIR = FORK / "output" / "sixff_panel_800mol" / "run5_martini21E"
REFERENCE_CACHE = FORK / "output" / "rdf_reference_martini21E.npz"

SEL = {
    "SC1": "name SC1",
    "SC23": "name SC2 or name SC3",
    "BB": "name BB",
    "W": "name W or name SW or name TW",
}

# Beads per MOLECULE in each selection. MDAnalysis's exclusion_block is (n_a, n_b)
# where each group is n_molecules x n_beads, and BOTH groups must resolve to the
# same n_molecules. FF is BB SC1 SC2 SC3 BB SC1 SC2 SC3, so SC1 and BB contribute 2
# beads each and SC2+SC3 contribute 4.
# ⚑ Getting this wrong is not a rounding error, it is a wrong figure: the first
# attempt passed (8, 8) for every pair and the SC1_SC23 curve came back with a
# spike at 2.6 A, which is the intramolecular SC1-SC2 BOND, not a contact.
BEADS_PER_MOLECULE = {"SC1": 2, "SC23": 4, "BB": 2}
WORDS = {"SC1": "inner ring", "SC23": "outer ring", "BB": "backbone", "W": "water"}

# (token, left, right) -- the nine trained groups, in GROUP_ORDER_SPLIT order.
PAIRS = [
    ("SC1_SC1", "SC1", "SC1"),
    ("SC1_SC23", "SC1", "SC23"),
    ("SC23_SC23", "SC23", "SC23"),
    ("SC1_BB", "SC1", "BB"),
    ("SC23_BB", "SC23", "BB"),
    ("BB_BB", "BB", "BB"),
    ("SC1_W", "SC1", "W"),
    ("SC23_W", "SC23", "W"),
    ("BB_W", "BB", "W"),
]

R_RANGE = (2.0, 20.0)     # Angstrom
N_BINS = 180
DEFAULT_STRIDE = 10


def pair_words(token):
    _t, a, b = next(p for p in PAIRS if p[0] == token)
    return f"{WORDS[a]} / {WORDS[b]}"


def compute_rdfs(gro, xtc, stride=DEFAULT_STRIDE):
    """{token: (bins, normalised g)} for the nine pairs of one simulation."""
    u = mda.Universe(str(gro), str(xtc))
    groups = {k: u.select_atoms(v) for k, v in SEL.items()}
    for k, g in groups.items():
        if g.n_atoms == 0:
            raise ValueError(f"{gro}: selection for {k} matched no atoms")
    out = {}
    for token, a, b in PAIRS:
        peptide_pair = "W" not in (a, b)
        block = (BEADS_PER_MOLECULE[a], BEADS_PER_MOLECULE[b]) if peptide_pair else None
        rdf = InterRDF(groups[a], groups[b], nbins=N_BINS, range=R_RANGE,
                       exclusion_block=block)
        rdf.run(step=stride, verbose=False)
        g = onp.asarray(rdf.results.rdf, dtype=onp.float64)
        peak = g.max()
        out[token] = (onp.asarray(rdf.results.bins, dtype=onp.float64),
                      g / peak if peak > 0 else g)
    return out


def reference_rdfs(stride=DEFAULT_STRIDE, rebuild=False):
    if REFERENCE_CACHE.exists() and not rebuild:
        d = onp.load(REFERENCE_CACHE)
        return {t: (d[f"{t}_r"], d[f"{t}_g"]) for t, _a, _b in PAIRS}
    print(f"  building the Martini 2.1-E reference from {REFERENCE_DIR.name} ...", flush=True)
    ref = compute_rdfs(REFERENCE_DIR / "md.gro", REFERENCE_DIR / "md.xtc", stride)
    onp.savez(REFERENCE_CACHE,
              **{f"{t}_r": ref[t][0] for t, _a, _b in PAIRS},
              **{f"{t}_g": ref[t][1] for t, _a, _b in PAIRS})
    print(f"  cached to {REFERENCE_CACHE}", flush=True)
    return ref


def write_csv(rdfs, path):
    tokens = [t for t, _a, _b in PAIRS]
    bins = rdfs[tokens[0]][0]
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["r_angstrom"] + [f"g_{t}_normalised" for t in tokens])
        for i, r in enumerate(bins):
            w.writerow([f"{r:.4f}"] + [f"{rdfs[t][1][i]:.6f}" for t in tokens])
    return path


def plot_one(token, rdfs, ref, out_dir, label):
    r, g = rdfs[token]
    fig, ax = plt.subplots(figsize=(7.4, 4.6))
    if ref is not None and token in ref:
        rr, rg = ref[token]
        ax.plot(rr, rg, color="tab:green", linestyle="--", linewidth=1.5,
                label="Martini 2.1-E reference")
    ax.plot(r, g, color="tab:blue", linewidth=1.6, label=label)
    ax.set_xlabel("distance $r$ (Å)")
    ax.set_ylabel(f"normalised $g(r)$ — {token}\n({pair_words(token)})")
    ax.set_xlim(R_RANGE)
    ax.set_ylim(0.0, 1.05)
    ax.grid(alpha=0.25)
    ax.legend(frameon=False, fontsize=8.5)
    fig.tight_layout()
    fig.savefig(out_dir / f"rdf_{token}.png", dpi=180)
    plt.close(fig)


def plot_panel(rdfs, ref, out_dir, label):
    fig, axes = plt.subplots(3, 3, figsize=(14.0, 10.0), sharex=True)
    for ax, (token, _a, _b) in zip(axes.flat, PAIRS):
        if ref is not None and token in ref:
            rr, rg = ref[token]
            ax.plot(rr, rg, color="tab:green", linestyle="--", linewidth=1.4)
        r, g = rdfs[token]
        ax.plot(r, g, color="tab:blue", linewidth=1.5)
        ax.set_title(f"{token} ({pair_words(token)})", fontsize=9.5)
        ax.set_xlim(R_RANGE)
        ax.set_ylim(0.0, 1.05)
        ax.grid(alpha=0.25)
    for ax in axes[-1]:
        ax.set_xlabel("distance $r$ (Å)")
    for ax in axes[:, 0]:
        ax.set_ylabel("normalised $g(r)$")
    handles = [plt.Line2D([], [], color="tab:blue", lw=1.6),
               plt.Line2D([], [], color="tab:green", lw=1.4, ls="--")]
    fig.legend(handles, [label, "Martini 2.1-E reference"], frameon=False,
               fontsize=10, loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.005))
    fig.tight_layout(rect=(0, 0.035, 1, 1))
    fig.savefig(out_dir / "rdf_all_pairs.png", dpi=180)
    plt.close(fig)


# (4) What the blue curve is called in the legend. A run directory name says which
# optimizer produced the parameters, which is not what the reader of an RDF needs:
# every optimizer run is the same bead set with retrained epsilons, so the honest
# legend entry is what the force field IS. Reference force fields keep their own
# names, because those name genuinely different bead sets.
TRAINED_LABEL = "Trained Martini 3"


def legend_label(label):
    """A run label like `dimer-9p-50iter-sgd` (post-2026-08-26 naming) or the older
    `phase23-dimer-split_5to9p-50iter-sgd` becomes `Trained Martini 3`; anything that
    is not an optimizer run (sixff_panel_800mol's `run<N>_...`, prework_and_smoke_test's
    still-`phase`-prefixed diagnostics) keeps its own name."""
    return TRAINED_LABEL if label.startswith(("dimer-", "dimer_80mer-", "phase")) else label


def read_csv(path):
    """The inverse of write_csv: {token: (bins, normalised g)}."""
    rows = list(csv.DictReader(open(path)))
    r = onp.array([float(x["r_angstrom"]) for x in rows])
    return {t: (r, onp.array([float(x[f"g_{t}_normalised"]) for x in rows]))
            for t, _a, _b in PAIRS}


def run(sim_dir, analysis_dir, label, stride=DEFAULT_STRIDE, rebuild_reference=False,
        replot_only=False):
    sim_dir, analysis_dir = Path(sim_dir), Path(analysis_dir)
    gro, xtc = sim_dir / "md.gro", sim_dir / "md.xtc"
    if not gro.exists() or not xtc.exists():
        raise FileNotFoundError(f"{sim_dir}: md.gro and md.xtc are both required")
    out_dir = analysis_dir / "rdf"
    out_dir.mkdir(parents=True, exist_ok=True)

    is_reference = sim_dir.resolve() == REFERENCE_DIR.resolve()
    csv_path = out_dir / "rdf_by_pair.csv"
    if replot_only:
        # Redraw from this run's OWN stored curves. Used when only the legend or the
        # styling changed: recomputing nine radial distribution functions to alter a
        # label would cost four minutes per simulation and could not change a number.
        if not csv_path.exists():
            raise FileNotFoundError(f"--replot-only needs {csv_path}, which does not exist")
        ref = reference_rdfs(stride, rebuild=False)
        rdfs = read_csv(csv_path)
    else:
        ref = reference_rdfs(stride, rebuild=rebuild_reference or is_reference)
        rdfs = ref if is_reference else compute_rdfs(gro, xtc, stride)

    if not replot_only:
        write_csv(rdfs, csv_path)
    curve_label = legend_label(label)
    for token, _a, _b in PAIRS:
        plot_one(token, rdfs, ref, out_dir, curve_label)
    plot_panel(rdfs, ref, out_dir, curve_label)
    with open(out_dir / "rdf_provenance.json", "w") as fh:
        json.dump({"script_version": "2026-08-23", "label": label,
                   "topology": str(gro), "trajectory": str(xtc),
                   "stride": stride, "n_bins": N_BINS,
                   "range_angstrom": list(R_RANGE),
                   "pairs": [t for t, _a, _b in PAIRS],
                   "legend_label": legend_label(label),
                   "normalisation": "each curve divided by its own maximum",
                   "exclusion_block": {t: (list(BEADS_PER_MOLECULE[a]) if False else
                                        [BEADS_PER_MOLECULE[a], BEADS_PER_MOLECULE[b]])
                                       if "W" not in (a, b) else None
                                       for t, a, b in PAIRS},
                   "reference": str(REFERENCE_DIR),
                   "is_reference_itself": is_reference,
                   "replot_only": replot_only}, fh, indent=1)
    print(f"Wrote {len(PAIRS) + 1} figures + 1 CSV to {out_dir}")
    return out_dir


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("sim_dir", help="directory holding md.gro and md.xtc")
    ap.add_argument("--analysis-dir", default=None,
                    help="defaults to <sim_dir>/analysis")
    ap.add_argument("--label", default=None)
    ap.add_argument("--stride", type=int, default=DEFAULT_STRIDE)
    ap.add_argument("--rebuild-reference", action="store_true")
    ap.add_argument("--replot-only", action="store_true",
                    help="redraw from the stored rdf_by_pair.csv, recompute nothing")
    a = ap.parse_args()
    sim = Path(a.sim_dir)
    analysis = Path(a.analysis_dir) if a.analysis_dir else sim / "analysis"
    label = a.label or sim.parent.name if sim.name == "test" else (a.label or sim.name)
    run(sim, analysis, label, a.stride, a.rebuild_reference, a.replot_only)


if __name__ == "__main__":
    main()
