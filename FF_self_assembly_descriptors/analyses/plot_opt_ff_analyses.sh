#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"

# Interpreter used for the matplotlib plotting block. The optimizer passes its
# own conda-env python (which has matplotlib) via FF_PLOT_PYTHON; bare python3
# is only a fallback for manual command-line use.
PLOT_PYTHON="${FF_PLOT_PYTHON:-python3}"
# Optional comma-separated iteration filter (e.g. "iter5"). When set, only the
# per-iteration figures for those iterations are drawn and the cross-iteration
# overview is skipped. When empty, every iteration is plotted and the overview
# is produced (end-of-run behavior).
FF_ANALYSIS_ITER_FILTER="${FF_ANALYSIS_ITER_FILTER:-}"

resolve_run_dir() {
  local input_path="$1"

  if [[ -d "$input_path" ]]; then
    (cd "$input_path" && pwd -P)
    return
  fi

  if [[ -d "$REPO_ROOT/output/$input_path" ]]; then
    (cd "$REPO_ROOT/output/$input_path" && pwd -P)
    return
  fi

  printf 'Could not resolve optimization run directory from: %s\n' "$input_path" >&2
  exit 1
}

[[ $# -ge 1 ]] || { printf 'Usage: %s <run-dir-or-run-name> [analysis-dir]\n' "$(basename "$0")" >&2; exit 1; }

RUN_DIR="$(resolve_run_dir "$1")"
ANALYSIS_DIR="${2:-$RUN_DIR/analysis}"
export ANALYSIS_DIR
export RUN_DIR
export FF_ANALYSIS_ITER_FILTER

"$PLOT_PYTHON" <<'PY'
import ast
import csv
import os
import re
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

analysis_dir = Path(os.environ["ANALYSIS_DIR"])
run_dir = Path(os.environ.get("RUN_DIR", str(analysis_dir.parent)))
log_dir = run_dir / "log"
overview_dir = analysis_dir / "overview"
overview_dir.mkdir(parents=True, exist_ok=True)
summary_csv = overview_dir / "iteration_summary.csv"
if not summary_csv.is_file():
    raise SystemExit(f"Missing iteration summary file: {summary_csv}")

# When an iteration filter is set, restrict per-iteration plotting to those
# iterations and skip the cross-iteration overview (drawn only at end of run).
_iter_filter_raw = os.environ.get("FF_ANALYSIS_ITER_FILTER", "").strip()
iter_filter = (
    {item.strip() for item in _iter_filter_raw.split(",") if item.strip()}
    if _iter_filter_raw
    else None
)


def load_xvg(path: Path):
    xs = []
    ys = []
    if not path.is_file():
        return xs, ys
    with path.open() as handle:
        for line in handle:
            line = line.strip()
            if not line or line[0] in "#@":
                continue
            values = [float(item) for item in line.split()]
            xs.append(values[0])
            if not ys:
                ys = [[] for _ in values[1:]]
            for idx, value in enumerate(values[1:]):
                ys[idx].append(value)
    return xs, ys


def float_or_zero(raw_value):
    if raw_value in {None, ""}:
        return 0.0
    return float(raw_value)


def has_xy_data(path: Path):
    xs, ysets = load_xvg(path)
    return bool(xs) and bool(ysets) and all(len(series) == len(xs) for series in ysets)


def write_placeholder_plot(path: Path, title: str, message: str):
    plt.figure(figsize=(7.4, 4.4))
    plt.axis("off")
    plt.title(title)
    plt.text(0.5, 0.5, message, ha="center", va="center", wrap=True)
    plt.tight_layout()
    plt.savefig(path, dpi=220)
    plt.close()


def plot_series(path: Path, png: Path, title: str, xlabel: str, ylabel: str, xscale: float = 1.0,
                series_labels=None, caption: str = None):
    xs, ysets = load_xvg(path)
    if not xs or not ysets:
        if png.exists():
            png.unlink()
        return
    fig = plt.figure(figsize=(7.4, 4.9 if caption else 4.4))
    scaled_x = [x * xscale for x in xs]
    for idx, yvals in enumerate(ysets, start=1):
        if series_labels is not None and idx - 1 < len(series_labels):
            label = series_labels[idx - 1]
        else:
            label = ylabel if len(ysets) == 1 else f"{ylabel} {idx}"
        if len(scaled_x) == 1:
            plt.plot(scaled_x, yvals, marker="o", linestyle="None", markersize=5, label=label)
        else:
            plt.plot(scaled_x, yvals, linewidth=1.6, label=label)
    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    if len(ysets) > 1 or series_labels is not None:
        plt.legend(frameon=False)
    if caption:
        fig.text(0.5, 0.01, caption, ha="center", va="bottom", fontsize=8, color="#475569", wrap=True)
        fig.tight_layout(rect=(0, 0.08, 1, 1))
    else:
        fig.tight_layout()
    fig.savefig(png, dpi=220)
    plt.close(fig)


def plot_gradient_bundle(grad_dir: Path, label: str):
    solvent_path = grad_dir / "temp_solvent.xvg"
    if not solvent_path.is_file() or not has_xy_data(solvent_path):
        write_placeholder_plot(
            grad_dir / "temp_profiles.png",
            f"Temperature profiles - {label}",
            "No usable temperature time series was found for this iteration. For current short FF smoke runs this usually means the production trajectory was written without velocities, so chunk temperature profiles cannot be reconstructed after the fact.",
        )
        return

    plt.figure(figsize=(8.8, 5.0))
    xs, solvent = load_xvg(solvent_path)
    solvent_x = [x / 1000.0 for x in xs]
    if len(solvent_x) == 1:
        plt.plot(solvent_x, solvent[0], marker="o", linestyle="None", markersize=5, color="black", label="solvent")
    else:
        plt.plot(solvent_x, solvent[0], linewidth=2.4, color="black", label="solvent")

    chunk_files = sorted(grad_dir.glob("temp_slt-??.xvg"))
    colors = ["tab:blue", "tab:orange", "tab:green", "tab:red", "tab:purple", "tab:brown", "tab:pink", "tab:gray"]
    for idx, chunk_path in enumerate(chunk_files, start=1):
        if not has_xy_data(chunk_path):
            continue
        xs, chunk = load_xvg(chunk_path)
        chunk_x = [x / 1000.0 for x in xs]
        if len(chunk_x) == 1:
            plt.plot(
                chunk_x,
                chunk[0],
                marker="o",
                linestyle="None",
                markersize=4,
                color=colors[(idx - 1) % len(colors)],
                alpha=0.9,
                label=f"chunk {idx:02d}",
            )
        else:
            plt.plot(
                chunk_x,
                chunk[0],
                linewidth=1.1,
                color=colors[(idx - 1) % len(colors)],
                alpha=0.9,
                label=f"chunk {idx:02d}",
            )

    plt.title(f"Temperature profiles - {label}")
    plt.xlabel("Time (ns)")
    plt.ylabel("Temperature")
    plt.legend(frameon=False, ncol=3, fontsize=8)
    plt.tight_layout()
    plt.savefig(grad_dir / "temp_profiles.png", dpi=220)
    plt.close()


def plot_ap_summary(summary_dir: Path, label: str, row):
    sasa_initial = float(row["sasa_initial"])
    sasa_reference_initial = float(row.get("sasa_reference_initial") or sasa_initial)
    sasa_last = float(row["sasa_last"])
    sasa_tail_mean = float(row["sasa_tail_mean"])
    ap_last = float(row["ap_last_frame"])
    ap_tail = float(row["ap_tail_mean"])
    target = float(row["target_ap"])
    lower = float(row["target_ap_lower"])
    upper = float(row["target_ap_upper"])

    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.8))

    # --- left: SASA bars. The AP numerator is the FIXED dispersed-start SASA;
    #     this iteration's own first frame is shown greyed out and is NOT used. ---
    bar_values = [sasa_reference_initial, sasa_initial, sasa_tail_mean, sasa_last]
    bars = axes[0].bar(
        ["Dispersed start\n(AP numerator,\nFIXED)", "This iter's\n1st frame\n(NOT used)", "Tail mean", "Last"],
        bar_values,
        color=["#0f766e", "#cbd5e1", "#14b8a6", "#7c3aed"],
    )
    for rect, value in zip(bars, bar_values):
        axes[0].text(rect.get_x() + rect.get_width() / 2.0, value, f"{value:.0f}",
                     ha="center", va="bottom", fontsize=8)
    axes[0].set_title(f"SASA summary - {label}")
    axes[0].set_ylabel("SASA (nm^2)")
    axes[0].set_ylim(0, max(bar_values) * 1.15)

    # --- right: AP = fixed dispersed SASA / current SASA (same as the overview) ---
    axes[1].axhspan(lower, upper, color="#dcfce7", alpha=0.9, label="target window")
    axes[1].axhline(target, color="#047857", linestyle="--", linewidth=1.3, label="target center")
    axes[1].axhline(1.0, color="#94a3b8", linestyle=":", linewidth=1.1, label="AP = 1 (dispersed)")
    axes[1].scatter([0, 1], [ap_last, ap_tail], color=["#1d4ed8", "#b91c1c"], s=90, zorder=3)
    axes[1].plot([0, 1], [ap_last, ap_tail], color="#64748b", linewidth=1.2)
    for x_pos, value in zip([0, 1], [ap_last, ap_tail]):
        axes[1].annotate(f"{value:.2f}", (x_pos, value), textcoords="offset points",
                         xytext=(0, 10), ha="center", fontsize=11, fontweight="bold")
    axes[1].set_xticks([0, 1], ["AP last", "AP tail"])
    axes[1].set_xlim(-0.5, 1.5)
    axes[1].set_ylim(0.8, max(upper, ap_last, ap_tail) * 1.12)
    axes[1].set_title(f"AP vs dispersed reference - {label}")
    axes[1].set_ylabel("AP = SASA_dispersed_start / SASA")
    axes[1].legend(frameon=False, fontsize=8, loc="center right")

    fig.text(
        0.5, 0.01,
        f"AP numerator is the FIXED first-iteration (dispersed) SASA = {sasa_reference_initial:.0f} nm^2, "
        f"identical for every iteration and identical to the overview plot. "
        f"AP near 1 = still dispersed; AP rises as the peptides aggregate and bury surface.",
        ha="center", va="bottom", fontsize=8, color="#475569", wrap=True,
    )
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(summary_dir / "ap_summary.png", dpi=220)
    plt.close(fig)


with summary_csv.open() as handle:
    rows = list(csv.DictReader(handle))

if not rows:
    raise SystemExit("No rows were found in iteration_summary.csv")

rows.sort(key=lambda row: (int(row["iteration_index"]), row["system"], row["temperature"]))

for row in rows:
    iter_name = row["iteration"]
    if iter_filter is not None and iter_name not in iter_filter:
        continue
    system = row["system"]
    temperature = row["temperature"]
    label = f"{iter_name} / {system} / {temperature}"
    leaf = analysis_dir / iter_name / system / temperature
    sasa_dir = leaf / "sasa"
    rdf_dir = leaf / "rdf"
    grad_dir = leaf / "gradients"
    summary_dir = leaf / "iter_overview"

    plot_series(
        sasa_dir / "sasa.xvg", sasa_dir / "sasa.png",
        f"Solvent-accessible surface area (SASA) - {label}", "Time (ns)", "SASA (nm^2)",
        xscale=1 / 1000.0,
        caption="Total solvent-exposed area of the 50 peptides. It DROPS as they aggregate and bury surface; "
                "AP = (dispersed-start SASA) / (this SASA).",
    )
    plot_series(
        sasa_dir / "dG.xvg", sasa_dir / "dG.png",
        f"Solvation free energy from SASA - {label}", "Time (ns)", "dG_solv (kJ/mol)",
        xscale=1 / 1000.0,
        caption="gmx sasa '-odg': estimated free energy of solvating the exposed surface "
                "(sum over atoms of SASA x per-atom solvation parameter). Tracks the SASA curve; "
                "it is an estimate, not a rigorously sampled free energy.",
    )
    plot_series(
        sasa_dir / "V-d.xvg", sasa_dir / "V-d.png",
        f"SASA volume/density estimate (DIAGNOSTIC ONLY) - {label}", "Time (ns)", "value",
        xscale=1 / 1000.0,
        series_labels=["Volume (nm^3)", "Density (g/L)"],
        caption="gmx sasa '-tv' fits a volume/density from the surface. For a DISPERSED multi-peptide "
                "selection this is not a closed surface, so the numbers are unreliable (can go negative) "
                "and are NOT a physical observable here - kept only as a raw diagnostic.",
    )
    plot_series(rdf_dir / "rdf_BB.xvg", rdf_dir / "rdf_BB.png", f"Backbone RDF - {label}", "r (nm)", "g(r)")
    plot_series(rdf_dir / "rdf_PHE.xvg", rdf_dir / "rdf_PHE.png", f"Side-chain RDF - {label}", "r (nm)", "g(r)")
    plot_series(rdf_dir / "cn-rdf_BB.xvg", rdf_dir / "cn-rdf_BB.png", f"Backbone coordination number - {label}", "r (nm)", "Coordination number")
    plot_series(rdf_dir / "cn-rdf_PHE.xvg", rdf_dir / "cn-rdf_PHE.png", f"Side-chain coordination number - {label}", "r (nm)", "Coordination number")
    if (grad_dir / "temp_solvent.xvg").is_file() and has_xy_data(grad_dir / "temp_solvent.xvg"):
        plot_series(grad_dir / "temp_solvent.xvg", grad_dir / "temp_solvent.png", f"Solvent temperature - {label}", "Time (ns)", "Temperature", xscale=1 / 1000.0)
        plot_gradient_bundle(grad_dir, label)
    elif (grad_dir / "temp_solvent.xvg").is_file():
        write_placeholder_plot(
            grad_dir / "temp_solvent.png",
            f"Solvent temperature - {label}",
            "No usable temperature time series was found for this iteration. For current short FF smoke runs this usually means the production trajectory was written without velocities, so solvent temperature cannot be reconstructed from the saved files.",
        )
        write_placeholder_plot(
            grad_dir / "temp_profiles.png",
            f"Temperature profiles - {label}",
            "No usable temperature time series was found for this iteration. For current short FF smoke runs this usually means the production trajectory was written without velocities, so chunk temperature profiles cannot be reconstructed after the fact.",
        )
    plot_ap_summary(summary_dir, label, row)

if iter_filter is not None:
    print(f"[OK] Per-iteration plotting complete for {sorted(iter_filter)}")
    raise SystemExit(0)

series_map = defaultdict(list)
for row in rows:
    key = (row["system"], row["temperature"])
    series_map[key].append(row)

plt.figure(figsize=(8.2, 4.8))
window_rows = {(row["target_ap_lower"], row["target_ap_upper"]) for row in rows}
if len(window_rows) == 1:
    lower, upper = next(iter(window_rows))
    plt.axhspan(float(lower), float(upper), color="#dcfce7", alpha=0.9, label="target window")
for (system, temperature), group_rows in sorted(series_map.items()):
    group_rows.sort(key=lambda row: int(row["iteration_index"]))
    xs = [int(row["iteration_index"]) for row in group_rows]
    ys = [float(row["ap_tail_mean"]) for row in group_rows]
    plt.plot(xs, ys, marker="o", linewidth=1.8, label=f"{system} {temperature}")
plt.title("AP tail mean over iterations\n(AP = fixed dispersed-start SASA / current SASA)")
plt.xlabel("Iteration")
plt.ylabel("AP = SASA_dispersed / SASA")
plt.legend(frameon=False)
plt.tight_layout()
plt.savefig(overview_dir / "ap_tail_mean.png", dpi=220)
plt.close()

plt.figure(figsize=(8.2, 4.8))
for (system, temperature), group_rows in sorted(series_map.items()):
    group_rows.sort(key=lambda row: int(row["iteration_index"]))
    xs = [int(row["iteration_index"]) for row in group_rows]
    ys = [float(row["rdf_phe_peak_radius_nm"]) for row in group_rows]
    plt.plot(xs, ys, marker="o", linewidth=1.8, label=f"{system} {temperature}")
plt.title(
    "Phe side-chain RDF: peak position over iterations\n"
    "(r of the tallest g(r) peak within 3 nm = preferred aromatic side-chain separation)"
)
plt.xlabel("Iteration")
plt.ylabel("Peak position r (nm)")
plt.legend(frameon=False)
plt.tight_layout()
plt.savefig(overview_dir / "rdf_phe_peak.png", dpi=220)
plt.close()

timing_csv = log_dir / "optimizer_iteration_timing.csv"
if not timing_csv.is_file():
    timing_csv = analysis_dir / "optimizer_iteration_timing.csv"
if timing_csv.is_file():
    with timing_csv.open() as handle:
        timing_rows = list(csv.DictReader(handle))

    if timing_rows:
        timing_rows.sort(key=lambda row: int(row["iteration_index"]))
        xs = [int(row["iteration_index"]) for row in timing_rows]
        total = [float_or_zero(row.get("iteration_total_seconds")) for row in timing_rows]
        resample = [float_or_zero(row.get("resample_wall_seconds")) for row in timing_rows]
        gradient = [
            float_or_zero(row.get("pre_gradient_seconds")) + float_or_zero(row.get("post_resample_gradient_seconds"))
            for row in timing_rows
        ]
        post_analysis = [float_or_zero(row.get("auto_iteration_analysis_seconds")) for row in timing_rows]
        update = [float_or_zero(row.get("parameter_update_and_save_seconds")) for row in timing_rows]

        # The MD resample dominates the wall clock (hundreds to thousands of
        # seconds) while the optimizer compute costs are ~1 s, so a single linear
        # axis flattens the small series onto zero. Use two stacked panels that
        # share the iteration axis but each auto-scale to their own magnitude.
        fig, (ax_top, ax_bottom) = plt.subplots(2, 1, figsize=(10.5, 7.4), sharex=True)

        # iteration_total is almost entirely resample on resampling steps, so the
        # two lines coincide there. Draw total as a thick solid line underneath and
        # resample as a thinner dashed line on top so total stays visible through
        # the gaps (and shows clearly on approximation steps where resample == 0).
        ax_top.plot(xs, total, marker="o", markersize=5, linewidth=2.8, color="tab:blue", label="iteration total", zorder=1)
        ax_top.plot(xs, resample, marker="o", markersize=3, linewidth=1.4, linestyle="--", color="tab:orange", label="resample (MD)", zorder=2)
        ax_top.set_ylabel("Time (s)")
        ax_top.set_title("Optimizer wall time over iterations - MD-dominated (total & resample)")

        ax_bottom.plot(xs, gradient, marker="o", linewidth=1.4, color="tab:green", label="gradient")
        ax_bottom.plot(xs, post_analysis, marker="o", linewidth=1.4, color="tab:red", label="analysis + plotting")
        ax_bottom.plot(xs, update, marker="o", linewidth=1.4, color="tab:purple", label="update/save")
        ax_bottom.set_xlabel("Iteration")
        ax_bottom.set_ylabel("Time (s)")
        ax_bottom.set_title("Per-iteration compute cost (gradient / analysis+plotting / update)")

        # Pin the legends to a fixed spot OUTSIDE the axes (to the right). Without
        # an explicit location matplotlib uses loc="best", which moves the legend
        # to a different corner for each run depending on where the data peaks and
        # can land it on top of the data or the title. A fixed outside placement
        # makes every run render an identical, non-overlapping layout.
        ax_top.legend(loc="center left", bbox_to_anchor=(1.01, 0.5), frameon=False, fontsize=9)
        ax_bottom.legend(loc="center left", bbox_to_anchor=(1.01, 0.5), frameon=False, fontsize=9)

        fig.subplots_adjust(left=0.08, right=0.80, top=0.93, bottom=0.08, hspace=0.28)
        fig.savefig(overview_dir / "wall_time.png", dpi=220)
        plt.close(fig)

# ── NEW PLOT: RDF BB peak radius over iterations ──────────────────────────
plt.figure(figsize=(8.2, 4.8))
for (system, temperature), group_rows in sorted(series_map.items()):
    group_rows.sort(key=lambda row: int(row["iteration_index"]))
    xs = [int(row["iteration_index"]) for row in group_rows]
    ys = [float(row["rdf_bb_peak_radius_nm"]) for row in group_rows]
    plt.plot(xs, ys, marker="o", linewidth=1.8, label=f"{system} {temperature}")
plt.title(
    "Backbone RDF: peak position over iterations\n"
    "(r of tallest g(r) peak within 3 nm = preferred backbone separation)"
)
plt.xlabel("Iteration")
plt.ylabel("Peak position r (nm)")
plt.legend(frameon=False)
plt.tight_layout()
plt.savefig(overview_dir / "rdf_bb_peak.png", dpi=220)
plt.close()

# ── NEW PLOT: Loss + N_eff combined ───────────────────────────────────────
loss_path = log_dir / "loss.txt"
neffs_path = log_dir / "n_effs.txt"
if loss_path.is_file() or neffs_path.is_file():
    loss_vals = []
    neff_vals = []
    if loss_path.is_file():
        for raw in loss_path.read_text().splitlines():
            raw = raw.strip()
            try:
                loss_vals.append(float(raw))
            except ValueError:
                pass
    if neffs_path.is_file():
        for raw in neffs_path.read_text().splitlines():
            m = re.search(r"Array\(([^,)]+)", raw)
            if m:
                try:
                    neff_vals.append(float(m.group(1)))
                except ValueError:
                    pass
    if loss_vals or neff_vals:
        fig, axes = plt.subplots(2, 1, figsize=(9.0, 6.4), sharex=True)
        if loss_vals:
            xs = list(range(len(loss_vals)))
            axes[0].plot(xs, loss_vals, linewidth=1.8, color="tab:red")
            axes[0].set_ylabel("Loss (%AP deviation)")
            axes[0].set_title("Optimization loss over iterations")
        else:
            axes[0].set_visible(False)
        if neff_vals:
            xs = list(range(len(neff_vals)))
            axes[1].plot(xs, neff_vals, linewidth=1.8, color="tab:blue")
            axes[1].set_ylabel("N_eff (effective sample size)")
            axes[1].set_xlabel("Iteration")
            axes[1].set_title("Effective sample size over iterations\n(drops → triggers GROMACS resample)")
        else:
            axes[1].set_visible(False)
        fig.tight_layout()
        fig.savefig(overview_dir / "loss_and_neff.png", dpi=220)
        plt.close(fig)

# ── NEW PLOT: LJ ε group scales over iterations ───────────────────────────
scales_path = log_dir / "group_scales.txt"
if scales_path.is_file():
    text = scales_path.read_text()
    GROUP_ORDER = ["aromatic_ff_ff", "aromatic_water", "backbone_water"]
    GROUP_COLORS = {
        "aromatic_ff_ff": "tab:orange",
        "aromatic_water": "tab:blue",
        "backbone_water": "tab:green",
    }
    GROUP_LABELS = {
        "aromatic_ff_ff": "aromatic↔aromatic (FF side-chains)",
        "aromatic_water": "aromatic↔water",
        "backbone_water": "backbone↔water",
    }
    scales_data = {g: [] for g in GROUP_ORDER}
    iter_indices = []
    for m in re.finditer(r"Iteration\s+(\d+):\s*\n(\{[^}]*\})", text):
        it = int(m.group(1))
        try:
            d = ast.literal_eval(m.group(2))
        except Exception:
            continue
        iter_indices.append(it)
        for g in GROUP_ORDER:
            scales_data[g].append(d.get(g, float("nan")))
    if iter_indices:
        fig, ax = plt.subplots(figsize=(9.0, 5.2))
        for g in GROUP_ORDER:
            ax.plot(
                iter_indices, scales_data[g],
                linewidth=1.8, color=GROUP_COLORS[g],
                label=GROUP_LABELS[g], marker="o", markersize=2.5,
            )
        ax.axhline(1.0, color="#94a3b8", linestyle=":", linewidth=1.1, label="scale = 1.0 (Martini 3 base)")
        ax.set_xlabel("Iteration")
        ax.set_ylabel("LJ ε scale factor  (relative to Martini 3 base)")
        ax.set_title(
            "Non-bonded LJ ε group scales over iterations\n"
            "(>1 = stronger interaction, <1 = weaker)"
        )
        ax.legend(frameon=False)
        fig.tight_layout()
        fig.savefig(overview_dir / "nb_params.png", dpi=220)
        plt.close(fig)

# ── NEW PLOT: Gradient magnitudes per group over iterations ───────────────
grads_path = log_dir / "grads.txt"
if grads_path.is_file():
    GROUP_ORDER_G = ["aromatic_ff_ff", "aromatic_water", "backbone_water"]
    GROUP_COLORS_G = {
        "aromatic_ff_ff": "tab:orange",
        "aromatic_water": "tab:blue",
        "backbone_water": "tab:green",
    }
    GROUP_LABELS_G = {
        "aromatic_ff_ff": "aromatic↔aromatic",
        "aromatic_water": "aromatic↔water",
        "backbone_water": "backbone↔water",
    }
    grad_data = {g: [] for g in GROUP_ORDER_G}
    found = False
    for raw in grads_path.read_text().splitlines():
        m = re.search(r"Array\(\[([^\]]+)\]", raw)
        if m:
            try:
                vals = [float(x.strip()) for x in m.group(1).split(",")]
                if len(vals) >= len(GROUP_ORDER_G):
                    for i, g in enumerate(GROUP_ORDER_G):
                        grad_data[g].append(vals[i])
                    found = True
            except ValueError:
                pass
    if found:
        xs = list(range(len(grad_data[GROUP_ORDER_G[0]])))
        fig, ax = plt.subplots(figsize=(9.0, 5.2))
        for g in GROUP_ORDER_G:
            ax.plot(
                xs, grad_data[g],
                linewidth=1.4, color=GROUP_COLORS_G[g],
                label=GROUP_LABELS_G[g], marker="o", markersize=2.5,
            )
        ax.axhline(0.0, color="#94a3b8", linestyle=":", linewidth=1.1)
        ax.set_xlabel("Iteration")
        ax.set_ylabel("Gradient  (∂loss / ∂log_scale)")
        ax.set_title(
            "Loss gradient per LJ group over iterations\n"
            "(positive → increasing scale reduces loss)"
        )
        ax.legend(frameon=False)
        fig.tight_layout()
        fig.savefig(overview_dir / "gradients_overview.png", dpi=220)
        plt.close(fig)

print("[OK] Plotting complete")
PY