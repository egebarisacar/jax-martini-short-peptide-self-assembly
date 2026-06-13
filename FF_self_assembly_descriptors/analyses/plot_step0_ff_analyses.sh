#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ANALYSIS_RESULTS_DIR="${1:-$SCRIPT_DIR/../analysis_results/step0}"
export ANALYSIS_RESULTS_DIR

python3 <<'PY'
import os
from pathlib import Path

import matplotlib.pyplot as plt

ROOT = Path(os.environ["ANALYSIS_RESULTS_DIR"])
PAPER_AP = 1.0
PAPER_AP_THRESHOLD = 2.0
PAPER_PHE_PEAK_LOW = 0.50
PAPER_PHE_PEAK_HIGH = 0.55
PAPER_TUBE_PEAK = 0.60


def load_xvg(path: Path):
    xs = []
    ys = []
    with path.open() as handle:
        for line in handle:
            line = line.strip()
            if not line or line[0] in '#@':
                continue
            parts = [float(item) for item in line.split()]
            xs.append(parts[0])
            if not ys:
                ys = [[] for _ in parts[1:]]
            for idx, value in enumerate(parts[1:]):
                ys[idx].append(value)
    return xs, ys


def plot_series(path: Path, png: Path, title: str, xlabel: str, ylabel: str, xscale: float = 1.0):
    xs, ysets = load_xvg(path)
    scaled_x = [x * xscale for x in xs]

    plt.figure(figsize=(7.4, 4.4))
    for idx, yvals in enumerate(ysets, start=1):
        label = ylabel if len(ysets) == 1 else f"{ylabel} {idx}"
        plt.plot(scaled_x, yvals, linewidth=1.6, label=label)
    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    if len(ysets) > 1:
        plt.legend(frameon=False)
    plt.tight_layout()
    plt.savefig(png, dpi=220)
    plt.close()


def peak_within(path: Path, upper_nm: float):
    xs, ysets = load_xvg(path)
    values = ysets[0]
    candidates = [(value, radius) for radius, value in zip(xs, values) if radius <= upper_nm]
    return max(candidates, key=lambda item: item[0])


def plot_gradient_bundle(run: str):
    gdir = ROOT / run / "gradients"
    plt.figure(figsize=(8.8, 5.0))

    xs, solvent = load_xvg(gdir / f"temp_solvent_{run}.xvg")
    plt.plot([x / 1000.0 for x in xs], solvent[0], linewidth=2.4, color="black", label="solvent")

    chunk_files = sorted(gdir.glob(f"temp_slt-??_{run}.xvg"))
    colors = ["tab:blue", "tab:orange", "tab:green", "tab:red", "tab:purple", "tab:brown", "tab:pink", "tab:gray"]
    for idx, chunk_path in enumerate(chunk_files, start=1):
        xs, chunk = load_xvg(chunk_path)
        plt.plot([x / 1000.0 for x in xs], chunk[0], linewidth=1.1, color=colors[(idx - 1) % len(colors)], alpha=0.9, label=f"chunk {idx:02d}")

    plt.title(f"Temperature profiles - {run}")
    plt.xlabel("Time (ns)")
    plt.ylabel("Temperature")
    plt.legend(frameon=False, ncol=3, fontsize=8)
    plt.tight_layout()
    plt.savefig(gdir / f"temp_profiles_{run}.png", dpi=220)
    plt.close()


def plot_ap_summary(run: str):
    sasa_dir = ROOT / run / "sasa"
    summary_dir = ROOT / run / "summary"
    _, ysets = load_xvg(sasa_dir / f"sasa_{run}.xvg")
    values = ysets[0]
    sasa0 = values[0]
    sasaf = values[-1]
    ap = sasa0 / sasaf

    plt.figure(figsize=(6.4, 4.4))
    plt.bar(["SASA0", "SASAf"], [sasa0, sasaf], color=["#3b82f6", "#14b8a6"])
    plt.title(f"AP summary - {run}")
    plt.ylabel("SASA")
    plt.text(0.5, max(sasa0, sasaf) * 0.97, f"AP = {ap:.4f}\nRounded = {round(ap, 1):.1f}", ha="center", va="top", fontsize=10)
    plt.tight_layout()
    plt.savefig(summary_dir / f"ap_summary_{run}.png", dpi=220)
    plt.close()


def plot_paper_comparison(run: str):
    sasa_dir = ROOT / run / "sasa"
    rdf_dir = ROOT / run / "rdf"
    summary_dir = ROOT / run / "summary"

    _, ysets = load_xvg(sasa_dir / f"sasa_{run}.xvg")
    observed_ap = ysets[0][0] / ysets[0][-1]
    _, phe_peak_r = peak_within(rdf_dir / f"rdf_PHE_{run}.xvg", 3.0)

    fig, axes = plt.subplots(1, 2, figsize=(9.2, 4.4))
    axes[0].bar(["Observed", "Paper M3"], [observed_ap, PAPER_AP], color=["#2563eb", "#94a3b8"])
    axes[0].axhline(PAPER_AP_THRESHOLD, color="#dc2626", linestyle="--", linewidth=1.2, label="AP = 2 threshold")
    axes[0].set_title(f"AP comparison - {run}")
    axes[0].set_ylabel("AP")
    axes[0].legend(frameon=False)

    axes[1].bar(["Observed peak"], [phe_peak_r], color="#7c3aed")
    axes[1].axhspan(PAPER_PHE_PEAK_LOW, PAPER_PHE_PEAK_HIGH, color="#fde68a", alpha=0.7, label="Paper T-containing range")
    axes[1].axhline(PAPER_TUBE_PEAK, color="#059669", linestyle="--", linewidth=1.2, label="Tube-forming reference")
    axes[1].set_title(f"PHE RDF peak position - {run}")
    axes[1].set_ylabel("r (nm)")
    axes[1].legend(frameon=False)

    verdict = "consistent" if abs(observed_ap - PAPER_AP) <= 0.15 and PAPER_PHE_PEAK_LOW <= phe_peak_r <= PAPER_PHE_PEAK_HIGH else "not consistent"
    fig.suptitle(f"Paper comparison - {run} ({verdict})", fontsize=12)
    fig.tight_layout()
    fig.savefig(summary_dir / f"paper_comparison_{run}.png", dpi=220)
    plt.close(fig)


for run_dir in sorted(path for path in ROOT.iterdir() if path.is_dir() and path.name.isdigit()):
    run = run_dir.name
    sasa_dir = ROOT / run / "sasa"
    rdf_dir = ROOT / run / "rdf"
    grad_dir = ROOT / run / "gradients"
    summary_dir = ROOT / run / "summary"

    required = [
        sasa_dir / f"sasa_{run}.xvg",
        sasa_dir / f"dG_{run}.xvg",
        sasa_dir / f"V-d_{run}.xvg",
        rdf_dir / f"rdf_BB_{run}.xvg",
        rdf_dir / f"rdf_PHE_{run}.xvg",
        rdf_dir / f"cn-rdf_BB_{run}.xvg",
        rdf_dir / f"cn-rdf_PHE_{run}.xvg",
        grad_dir / f"temp_solvent_{run}.xvg",
        summary_dir / f"ap_summary_{run}.txt",
        summary_dir / f"paper_comparison_{run}.txt",
    ]
    for path in required:
        if not path.is_file():
            raise SystemExit(f"Missing required analysis file: {path}")

    plot_series(sasa_dir / f"sasa_{run}.xvg", sasa_dir / f"sasa_{run}.png", f"Whole-peptide SASA - {run}", "Time (ns)", "SASA", xscale=1 / 1000.0)
    plot_series(sasa_dir / f"dG_{run}.xvg", sasa_dir / f"dG_{run}.png", f"SASA-derived dG - {run}", "Time (ns)", "dG", xscale=1 / 1000.0)
    plot_series(sasa_dir / f"V-d_{run}.xvg", sasa_dir / f"V-d_{run}.png", f"SASA auxiliary output - {run}", "Time (ns)", "Value", xscale=1 / 1000.0)
    plot_series(rdf_dir / f"rdf_BB_{run}.xvg", rdf_dir / f"rdf_BB_{run}.png", f"Backbone RDF - {run}", "r (nm)", "g(r)")
    plot_series(rdf_dir / f"rdf_PHE_{run}.xvg", rdf_dir / f"rdf_PHE_{run}.png", f"Side-chain RDF - {run}", "r (nm)", "g(r)")
    plot_series(rdf_dir / f"cn-rdf_BB_{run}.xvg", rdf_dir / f"cn-rdf_BB_{run}.png", f"Backbone coordination number - {run}", "r (nm)", "Coordination number")
    plot_series(rdf_dir / f"cn-rdf_PHE_{run}.xvg", rdf_dir / f"cn-rdf_PHE_{run}.png", f"Side-chain coordination number - {run}", "r (nm)", "Coordination number")
    plot_series(grad_dir / f"temp_solvent_{run}.xvg", grad_dir / f"temp_solvent_{run}.png", f"Solvent temperature - {run}", "Time (ns)", "Temperature", xscale=1 / 1000.0)
    plot_gradient_bundle(run)
    plot_ap_summary(run)
    plot_paper_comparison(run)

print("[OK] Plotting complete")
PY