#!/usr/bin/env bash
# run_sasa_ap.sh
#
# SASA + aggregation-propensity (AP) analysis for one held-out self-assembly
# test simulation. Ported 2026-08-13 from FF_self_assembly_AP_TFI's
# run_step0_ff_analyses.sh (write_summary_reports/run_sasa), generalized away
# from that script's "ff${run}_md.*" / EvalMARTINI3_ShortPeptides-specific
# naming so it works directly on this fork's own test/ run-directory layout
# (plain md.gro/md.tpr/md.xtc, R4.4) without renaming anything.
#
# AP = SASA(first frame) / SASA(last frame) -- the same ratio used
# throughout this whole project (e.g. opt_wet_m3.py's own AP computation in
# the AP-era forks, and Sasselli & Coluzza's own definition): a shrinking
# solvent-accessible surface area over the trajectory means the peptides
# progressively buried themselves against each other, i.e. self-assembled.
#
# Usage:
#   run_sasa_ap.sh -g GRO -s TPR -x XTC -o OUTDIR \
#       [--dt-ps N] [--sim-label STR] [--gmx PATH]
#
# Environment overrides:
#   GMX_BIN       gmx binary (default: gmx_mpi, this project's own convention)
#   SASA_DT_PS    sampling interval in ps for `gmx sasa` (default: 25000 = 25 ns,
#                 matching the AP_TFI fork's own default -- coarse enough that
#                 gmx sasa's own O(n_beads) cost stays cheap over a long
#                 trajectory, fine enough for a stable start/end AP ratio)

set -euo pipefail

cyan='\033[1;36m'
green='\033[1;32m'
yellow='\033[1;33m'
red='\033[1;31m'
reset='\033[0m'

log_info() { printf '%b[INFO]%b  %s\n' "$cyan" "$reset" "$1"; }
log_ok()   { printf '%b[OK]%b    %s\n' "$green" "$reset" "$1"; }
die()      { printf '%b[ERROR]%b %s\n' "$red" "$reset" "$1" >&2; exit 1; }

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

GRO="" ; TPR="" ; XTC="" ; OUTDIR="" ; SIM_LABEL=""
GMX_BIN="${GMX_BIN:-/home/go34rit/programs/gromacs-2025.3/bin/gmx_mpi}"
SASA_DT_PS="${SASA_DT_PS:-25000}"
PLOT_PYTHON="${PLOT_PYTHON:-/home/go34rit/miniconda3/envs/jax-martini-gpu/bin/python}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    -g|--gro)        GRO="$2";        shift 2 ;;
    -s|--tpr)        TPR="$2";        shift 2 ;;
    -x|--xtc)        XTC="$2";        shift 2 ;;
    -o|--output)     OUTDIR="$2";     shift 2 ;;
    --dt-ps)         SASA_DT_PS="$2"; shift 2 ;;
    --sim-label)     SIM_LABEL="$2";  shift 2 ;;
    --gmx)           GMX_BIN="$2";    shift 2 ;;
    *) die "Unknown argument: $1" ;;
  esac
done

[[ -n "$GRO"    ]] || die "Required: -g GRO"
[[ -n "$TPR"    ]] || die "Required: -s TPR"
[[ -n "$XTC"    ]] || die "Required: -x XTC"
[[ -n "$OUTDIR" ]] || die "Required: -o OUTDIR"
[[ -f "$GRO" ]] || die "GRO not found: $GRO"
[[ -f "$TPR" ]] || die "TPR not found: $TPR"
[[ -f "$XTC" ]] || die "XTC not found: $XTC"

GRO="$(cd "$(dirname "$GRO")" && pwd)/$(basename "$GRO")"
TPR="$(cd "$(dirname "$TPR")" && pwd)/$(basename "$TPR")"
XTC="$(cd "$(dirname "$XTC")" && pwd)/$(basename "$XTC")"
[[ -n "$SIM_LABEL" ]] || SIM_LABEL="$(basename "$(dirname "$OUTDIR")")"

mkdir -p "$OUTDIR"

log_info "Running SASA ($GMX_BIN sasa, dt=${SASA_DT_PS}ps) for $SIM_LABEL"
(
  cd "$OUTDIR"
  ln -sf "$GRO" simulation.gro
  ln -sf "$TPR" simulation.tpr
  ln -sf "$XTC" simulation.xtc
  GMX_BIN="$GMX_BIN" SASA_DT_PS="$SASA_DT_PS" "$SCRIPT_DIR/analysis_sasa.sh"
)
log_ok "sasa.xvg / dG.xvg / V-d.xvg / index.ndx written to $OUTDIR"

log_info "Computing AP = SASA(first)/SASA(last)"
python3 - "$OUTDIR/sasa.xvg" "$OUTDIR/ap_summary.txt" "$SIM_LABEL" "$SASA_DT_PS" <<'PY'
import sys
from pathlib import Path

sasa_path, out_path, sim_label, dt_ps = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3], sys.argv[4]


def load_xvg(path):
    xs, ys = [], []
    with path.open() as handle:
        for line in handle:
            line = line.strip()
            if not line or line[0] in "#@":
                continue
            values = [float(v) for v in line.split()]
            xs.append(values[0])
            ys.append(values[1])
    return xs, ys


times_ps, sasa_nm2 = load_xvg(sasa_path)
sasa0, sasaf = sasa_nm2[0], sasa_nm2[-1]
ap_raw = sasa0 / sasaf
n_frames = len(sasa_nm2)

# Tail-averaged AP too (last 10% of sampled frames, or last 5, whichever is
# more -- same tail_fraction/min_tail_frames convention used throughout this
# project's own in-loop AP computation): a steadier number than the single
# last frame, which can be noisy for a still-fluctuating aggregate.
n_tail = max(int(round(n_frames * 0.1)), min(5, n_frames))
tail_mean = sum(sasa_nm2[-n_tail:]) / n_tail
ap_tail = sasa0 / tail_mean

lines = [
    f"Simulation: {sim_label}",
    "SASA / aggregation-propensity (AP) summary",
    "=" * 44,
    f"gmx sasa sampling interval: {dt_ps} ps ({n_frames} frames analysed)",
    f"Trajectory span: {times_ps[0]:.1f} - {times_ps[-1]:.1f} ps",
    "",
    f"SASA(first frame)         : {sasa0:.4f} nm^2",
    f"SASA(last frame)          : {sasaf:.4f} nm^2",
    f"SASA(last {n_tail} frames, mean): {tail_mean:.4f} nm^2",
    "",
    f"AP raw  = SASA(first) / SASA(last)              = {ap_raw:.4f}",
    f"AP tail = SASA(first) / mean(SASA, last {n_tail})     = {ap_tail:.4f}",
    "",
    "Reference bands, from Sasselli & Coluzza 2024 (JCTC 20, 224-238) Screening",
    "Step 2's own phase diagram (Fig. 2/3), NOT a proven AP boundary -- their own",
    "data overlaps across these bands (solid/non-tube sets start at AP 2.5; their",
    "combined tube-compatible class, including bilayers/vesicles, reaches AP~4,",
    "and their h-bead variants reach AP~5 while still tube-compatible). 3.3-3.8 is",
    "only where the subset that specifically formed genuine tubes clustered:",
    "  AP ~ 1.0            -> no aggregation (stock Martini 3's own failure mode)",
    "  AP in [3.3, 3.8]    -> where Sasselli & Coluzza's actual tubes clustered",
    "  AP > ~4.0            -> 'often' (their word) solid/non-hollow in their screen;",
    "                          this project's own runs (n=8, all AP 4.36-5.00) have",
    "                          all been TFI-hollow failures too, but none of this",
    "                          project's own optimized parameter sets has yet landed",
    "                          below AP 4.0, so that boundary is untested here.",
]
out_path.write_text("\n".join(lines) + "\n")
print("\n".join(lines))
PY
log_ok "AP summary written to $OUTDIR/ap_summary.txt"

log_info "Plotting SASA/dG/volume/density/AP time series"
"$PLOT_PYTHON" "$SCRIPT_DIR/plot_sasa_ap.py" --sasa-ap-dir "$OUTDIR" --sim-label "$SIM_LABEL"
log_ok "Figures written to $OUTDIR/plots/"
