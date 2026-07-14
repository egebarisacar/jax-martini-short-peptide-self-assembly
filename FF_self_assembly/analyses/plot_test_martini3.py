#!/usr/bin/env python3
"""
Plot analysis results for a flat test_sim_martini3 analysis directory.

Usage:
    python plot_test_martini3.py <work_dir> [label]

<work_dir>  path to test_sim_martini3 (must contain analysis/{sasa,rdf,gradients}/)
[label]     title suffix for all plots (default: basename of work_dir)
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def load_xvg(path: Path):
    xs, ys = [], []
    if not path.is_file():
        return xs, ys
    with path.open() as f:
        for line in f:
            line = line.strip()
            if not line or line[0] in "#@":
                continue
            parts = [float(v) for v in line.split()]
            xs.append(parts[0])
            if not ys:
                ys = [[] for _ in parts[1:]]
            for i, v in enumerate(parts[1:]):
                ys[i].append(v)
    return xs, ys


def has_data(path: Path):
    xs, ys = load_xvg(path)
    return bool(xs) and bool(ys)


def plot_series(path: Path, png: Path, title: str, xlabel: str, ylabel: str,
                xscale: float = 1.0, series_labels=None, caption: str = None):
    xs, ysets = load_xvg(path)
    if not xs:
        return
    fig = plt.figure(figsize=(7.4, 4.9 if caption else 4.4))
    scaled_x = [x * xscale for x in xs]
    for i, yvals in enumerate(ysets, start=1):
        label = (series_labels[i - 1] if series_labels and i - 1 < len(series_labels)
                 else (ylabel if len(ysets) == 1 else f"{ylabel} {i}"))
        if len(scaled_x) == 1:
            plt.plot(scaled_x, yvals, marker="o", linestyle="None", markersize=5, label=label)
        else:
            plt.plot(scaled_x, yvals, linewidth=1.6, label=label)
    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    if len(ysets) > 1 or series_labels:
        plt.legend(frameon=False)
    if caption:
        fig.text(0.5, 0.01, caption, ha="center", va="bottom", fontsize=8, color="#475569", wrap=True)
        fig.tight_layout(rect=(0, 0.08, 1, 1))
    else:
        fig.tight_layout()
    fig.savefig(png, dpi=220)
    plt.close(fig)
    print(f"  [plot] {png.name}")


def plot_gradient_bundle(grad_dir: Path, label: str):
    solvent_path = grad_dir / "temp_solvent.xvg"
    if not has_data(solvent_path):
        return
    plt.figure(figsize=(8.8, 5.0))
    xs, solvent = load_xvg(solvent_path)
    solvent_x = [x / 1000.0 for x in xs]
    plt.plot(solvent_x, solvent[0], linewidth=2.4, color="black", label="solvent")

    colors = ["tab:blue", "tab:orange", "tab:green", "tab:red",
              "tab:purple", "tab:brown", "tab:pink", "tab:gray"]
    for i, chunk_path in enumerate(sorted(grad_dir.glob("temp_slt-??.xvg")), start=1):
        if not has_data(chunk_path):
            continue
        xs_c, chunk = load_xvg(chunk_path)
        xs_c = [x / 1000.0 for x in xs_c]
        plt.plot(xs_c, chunk[0], linewidth=1.1, color=colors[(i - 1) % len(colors)],
                 alpha=0.9, label=f"chunk {i:02d}")
    plt.title(f"Temperature profiles — {label}")
    plt.xlabel("Time (ns)")
    plt.ylabel("Temperature (K)")
    plt.legend(frameon=False, ncol=3, fontsize=8)
    plt.tight_layout()
    out = grad_dir / "temp_profiles.png"
    plt.savefig(out, dpi=220)
    plt.close()
    print(f"  [plot] {out.name}")


def plot_ap_summary(sasa_dir: Path, out_dir: Path, label: str):
    xs, ysets = load_xvg(sasa_dir / "sasa.xvg")
    if not xs or not ysets:
        return
    ys = ysets[0]
    sasa0 = ys[0]
    sasa_last = ys[-1]
    n_tail = max(1, len(ys) // 10)
    sasa_tail_mean = sum(ys[-n_tail:]) / n_tail
    ap_last = sasa0 / sasa_last if sasa_last else float("nan")
    ap_tail = sasa0 / sasa_tail_mean if sasa_tail_mean else float("nan")

    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(10.2, 4.8))

    bars = ax0.bar(
        ["Frame 0\n(dispersed)", "Tail mean\n(last 10%)", "Last frame"],
        [sasa0, sasa_tail_mean, sasa_last],
        color=["#0f766e", "#14b8a6", "#7c3aed"],
    )
    for rect, val in zip(bars, [sasa0, sasa_tail_mean, sasa_last]):
        ax0.text(rect.get_x() + rect.get_width() / 2.0, val, f"{val:.0f}",
                 ha="center", va="bottom", fontsize=9)
    ax0.set_title(f"SASA summary — {label}")
    ax0.set_ylabel("SASA (nm²)")
    ax0.set_ylim(0, max(sasa0, sasa_tail_mean, sasa_last) * 1.15)

    ax1.axhline(1.0, color="#94a3b8", linestyle=":", linewidth=1.1,
                label="AP = 1 (dispersed, stock M3 expected)")
    ax1.scatter([0, 1], [ap_last, ap_tail], color=["#1d4ed8", "#b91c1c"], s=90, zorder=3)
    ax1.plot([0, 1], [ap_last, ap_tail], color="#64748b", linewidth=1.2)
    for x_pos, val in zip([0, 1], [ap_last, ap_tail]):
        ax1.annotate(f"{val:.3f}", (x_pos, val), textcoords="offset points",
                     xytext=(0, 10), ha="center", fontsize=12, fontweight="bold")
    ax1.set_xticks([0, 1], ["AP last", "AP tail\n(last 10%)"])
    ax1.set_xlim(-0.5, 1.5)
    max_ap = max(ap_last, ap_tail, 1.1) if not (ap_last != ap_last) else 1.5
    ax1.set_ylim(0.8, max_ap * 1.15)
    ax1.set_title(f"Aggregation propensity — {label}")
    ax1.set_ylabel("AP = SASA(t=0) / SASA")
    ax1.legend(frameon=False, fontsize=8)

    fig.text(
        0.5, 0.01,
        f"Stock (unmodified) Martini 3 — expected AP ~ 1.0 (no aggregation). "
        f"Tail mean uses last {n_tail} frames out of {len(ys)} total. "
        f"AP(last) = {ap_last:.3f},  AP(tail) = {ap_tail:.3f}.",
        ha="center", va="bottom", fontsize=8, color="#475569", wrap=True,
    )
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    out = out_dir / "ap_summary.png"
    fig.savefig(out, dpi=220)
    plt.close(fig)
    print(f"  [plot] {out.name}")


def main():
    if len(sys.argv) < 2:
        print(f"Usage: {sys.argv[0]} <work_dir> [label]", file=sys.stderr)
        sys.exit(1)

    work = Path(sys.argv[1]).resolve()
    label = sys.argv[2] if len(sys.argv) > 2 else work.name
    analysis = work / "analysis"

    sasa_dir = analysis / "sasa"
    rdf_dir = analysis / "rdf"
    grad_dir = analysis / "gradients"
    summary_dir = analysis / "summary"
    summary_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n[plots] {label}")

    # SASA plots
    plot_series(
        sasa_dir / "sasa.xvg", sasa_dir / "sasa.png",
        f"SASA over time — {label}", "Time (ns)", "SASA (nm²)", xscale=1e-3,
        caption="Total solvent-exposed area of the 50 peptides. Stock Martini 3 is expected to stay flat (~1.0 AP).",
    )
    plot_series(
        sasa_dir / "dG.xvg", sasa_dir / "dG.png",
        f"Solvation free energy (SASA-derived) — {label}", "Time (ns)", "dG_solv (kJ/mol)", xscale=1e-3,
    )
    plot_series(
        sasa_dir / "V-d.xvg", sasa_dir / "V-d.png",
        f"SASA volume/density (diagnostic) — {label}", "Time (ns)", "value", xscale=1e-3,
        series_labels=["Volume (nm³)", "Density (g/L)"],
        caption="Not a reliable physical observable for dispersed multi-peptide systems — diagnostic only.",
    )

    # RDF plots
    plot_series(
        rdf_dir / "rdf_BB.xvg", rdf_dir / "rdf_BB.png",
        f"Backbone RDF — {label}", "r (nm)", "g(r)",
    )
    plot_series(
        rdf_dir / "rdf_PHE.xvg", rdf_dir / "rdf_PHE.png",
        f"Side-chain (Phe) RDF — {label}", "r (nm)", "g(r)",
    )
    plot_series(
        rdf_dir / "cn-rdf_BB.xvg", rdf_dir / "cn-rdf_BB.png",
        f"Backbone coordination number — {label}", "r (nm)", "Coordination number",
    )
    plot_series(
        rdf_dir / "cn-rdf_PHE.xvg", rdf_dir / "cn-rdf_PHE.png",
        f"Side-chain coordination number — {label}", "r (nm)", "Coordination number",
    )

    # Temperature profiles
    if has_data(grad_dir / "temp_solvent.xvg"):
        plot_series(
            grad_dir / "temp_solvent.xvg", grad_dir / "temp_solvent.png",
            f"Solvent temperature — {label}", "Time (ns)", "Temperature (K)", xscale=1e-3,
        )
        plot_gradient_bundle(grad_dir, label)

    # AP summary
    plot_ap_summary(sasa_dir, summary_dir, label)

    print(f"[done] Plots written to {analysis}/")


if __name__ == "__main__":
    main()
