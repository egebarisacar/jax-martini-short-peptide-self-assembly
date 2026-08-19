#!/usr/bin/env python
"""plot_sasa_ap.py

Plot the raw `gmx sasa` time series produced by run_sasa_ap.sh -- one figure
per quantity (never combined), matching this fork's plot_descriptor_subparams.py
convention.

Reads, from --sasa-ap-dir:
    sasa.xvg   (Time (ps), Total SASA (nm^2))
    dG.xvg     (Time (ps), Free energy of solvation)
    V-d.xvg    (Time (ps), Volume (nm^3), Density (g/l))

Writes, into --sasa-ap-dir/plots/:
    sasa_vs_time.png
    dG_vs_time.png
    volume_vs_time.png
    density_vs_time.png
    ap_running_vs_time.png   (running AP = SASA(t=0) / SASA(t), the same
                               ratio ap_summary.txt reports for the
                               first/last-frame endpoints, shown across the
                               whole trajectory)

Usage:
    plot_sasa_ap.py --sasa-ap-dir OUTDIR [--sim-label STR]
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def load_xvg(path, n_cols):
    xs = []
    ys = [[] for _ in range(n_cols)]
    with path.open() as handle:
        for line in handle:
            line = line.strip()
            if not line or line[0] in "#@":
                continue
            values = [float(v) for v in line.split()]
            xs.append(values[0])
            for i in range(n_cols):
                ys[i].append(values[1 + i])
    return xs, ys


def ps_to_ns(xs):
    return [x / 1000.0 for x in xs]


def save_line_plot(xs_ns, ys, ylabel, title, out_path, color="tab:blue", annotate_endpoints=False):
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(xs_ns, ys, marker="o", markersize=3, linewidth=1.2, color=color)
    if annotate_endpoints:
        ax.annotate(f"{ys[0]:.1f}", (xs_ns[0], ys[0]), textcoords="offset points",
                     xytext=(5, 8), fontsize=8, color="tab:red")
        ax.annotate(f"{ys[-1]:.1f}", (xs_ns[-1], ys[-1]), textcoords="offset points",
                     xytext=(5, 8), fontsize=8, color="tab:red")
        ax.scatter([xs_ns[0], xs_ns[-1]], [ys[0], ys[-1]], color="tab:red", zorder=5, s=25)
    ax.set_xlabel("Time (ns)")
    ax.set_ylabel(ylabel)
    ax.set_title(title, fontsize=11)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sasa-ap-dir", required=True, type=Path)
    parser.add_argument("--sim-label", default="")
    args = parser.parse_args()

    outdir = args.sasa_ap_dir
    sasa_path = outdir / "sasa.xvg"
    dg_path = outdir / "dG.xvg"
    vd_path = outdir / "V-d.xvg"
    for p in (sasa_path, dg_path, vd_path):
        if not p.is_file():
            raise SystemExit(f"Required input not found: {p}")

    label = f" -- {args.sim_label}" if args.sim_label else ""
    plots_dir = outdir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)

    # --- SASA vs time ---
    t_ps, (sasa,) = load_xvg(sasa_path, 1)
    t_ns = ps_to_ns(t_ps)
    save_line_plot(t_ns, sasa, "SASA (nm$^2$)", f"Solvent-accessible surface area{label}",
                    plots_dir / "sasa_vs_time.png", color="tab:blue", annotate_endpoints=True)

    # --- Free energy of solvation vs time ---
    t_ps_dg, (dg,) = load_xvg(dg_path, 1)
    t_ns_dg = ps_to_ns(t_ps_dg)
    save_line_plot(t_ns_dg, dg, r"$\Delta G_{solv}$", f"Free energy of solvation{label}",
                    plots_dir / "dG_vs_time.png", color="tab:green")

    # --- Volume and density vs time (separate figures) ---
    t_ps_vd, (volume, density) = load_xvg(vd_path, 2)
    t_ns_vd = ps_to_ns(t_ps_vd)
    save_line_plot(t_ns_vd, volume, "Volume (nm$^3$)", f"gmx sasa probe volume{label}",
                    plots_dir / "volume_vs_time.png", color="tab:purple")
    save_line_plot(t_ns_vd, density, "Density (g/l)", f"gmx sasa probe density{label}",
                    plots_dir / "density_vs_time.png", color="tab:orange")

    # --- Running AP = SASA(t=0) / SASA(t) ---
    sasa0 = sasa[0]
    ap_running = [sasa0 / s if s != 0 else float("nan") for s in sasa]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(t_ns, ap_running, marker="o", markersize=3, linewidth=1.2, color="tab:red")
    ax.axhline(1.0, color="gray", linestyle="--", linewidth=1, label="AP = 1.0 (no aggregation)")
    ax.axhspan(3.3, 3.8, color="tab:green", alpha=0.12, label="Sasselli & Coluzza tube band [3.3, 3.8]")
    ax.annotate(f"{ap_running[-1]:.3f}", (t_ns[-1], ap_running[-1]), textcoords="offset points",
                xytext=(5, 8), fontsize=8, color="tab:red")
    ax.set_xlabel("Time (ns)")
    ax.set_ylabel("Running AP = SASA(t=0) / SASA(t)")
    ax.set_title(f"Aggregation propensity evolution{label}", fontsize=11)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, loc="best")
    fig.tight_layout()
    fig.savefig(plots_dir / "ap_running_vs_time.png", dpi=150)
    plt.close(fig)

    print(f"Wrote 5 figures to {plots_dir}")


if __name__ == "__main__":
    main()
