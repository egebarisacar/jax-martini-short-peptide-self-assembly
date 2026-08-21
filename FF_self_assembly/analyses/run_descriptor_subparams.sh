#!/usr/bin/env bash
# run_descriptor_subparams.sh
#
# Run the 5 descriptor scripts on one simulation, then generate the
# subparameter plots with plot_descriptor_subparams.py.
#
# Usage:
#   run_descriptor_subparams.sh \
#       -t TOPOLOGY  -x TRAJECTORY  -s SELECTION  -o OUTBASE \
#       [--first FIRST] [--last LAST] [--skip SKIP] \
#       [--min-subparam-size N] \
#       [--sim-label STR] \
#       [--last-frames N] \
#       [--plot-only]
#
# Environment overrides:
#   DESCRIPTOR_PYTHON   path to python (default: jax-martini-gpu env)
#   DESCRIPTORS_DIR     path to the 5 descriptor scripts.
#                       WARNING: this fork has no bundled descriptors_vendor/, so the
#                       default below is the EXTERNAL clone, which does not carry this
#                       repo's own fixes -- notably the size-axis unit labels that say
#                       whether a size is in beads or peptides (important.md Q81). This
#                       fork has never produced descriptor output. If it ever needs to,
#                       point DESCRIPTORS_DIR at ../../FF_self_assembly_PMF/descriptors_vendor
#                       or vendor a copy here first.
#   PEPTIDE_LENGTH      beads per peptide for SFI (default: 8)

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"

DESCRIPTOR_PYTHON="${DESCRIPTOR_PYTHON:-/home/go34rit/miniconda3/envs/jax-martini-gpu/bin/python}"
DESCRIPTORS_DIR="${DESCRIPTORS_DIR:-/ds/students/go34rit_ege_baris_acar/Thesis/Descriptors}"
PEPTIDE_LENGTH="${PEPTIDE_LENGTH:-8}"

cyan='\033[1;36m'
green='\033[1;32m'
yellow='\033[1;33m'
red='\033[1;31m'
reset='\033[0m'

log_info()  { printf '%b[INFO]%b  %s\n'  "$cyan"   "$reset" "$1"; }
log_ok()    { printf '%b[OK]%b    %s\n'  "$green"  "$reset" "$1"; }
log_warn()  { printf '%b[WARN]%b  %s\n'  "$yellow" "$reset" "$1" >&2; }
die()       { printf '%b[ERROR]%b %s\n'  "$red"    "$reset" "$1" >&2; exit 1; }

# ---------------------------------------------------------------------------
# Argument parsing
# ---------------------------------------------------------------------------
TOPOLOGY=""
TRAJECTORY=""
SELECTION="name BB or name SC1 or name SC2 or name SC3"
OUTBASE=""
FIRST=0
LAST=-1
SKIP=1
MIN_SUBPARAM_SIZE=""
SIM_LABEL=""
LAST_FRAMES=10
PLOT_ONLY=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    -t|--topology)          TOPOLOGY="$2";         shift 2 ;;
    -x|--trajectory)        TRAJECTORY="$2";       shift 2 ;;
    -s|--selection)         SELECTION="$2";        shift 2 ;;
    -o|--output)            OUTBASE="$2";          shift 2 ;;
    --first)                FIRST="$2";            shift 2 ;;
    --last)                 LAST="$2";             shift 2 ;;
    --skip)                 SKIP="$2";             shift 2 ;;
    --min-subparam-size)    MIN_SUBPARAM_SIZE="$2"; shift 2 ;;
    --sim-label)            SIM_LABEL="$2";        shift 2 ;;
    --last-frames)          LAST_FRAMES="$2";      shift 2 ;;
    --plot-only)            PLOT_ONLY=1;           shift ;;
    *) die "Unknown argument: $1" ;;
  esac
done

[[ -n "$OUTBASE" ]] || die "Required: -o OUTBASE"
if [[ "$PLOT_ONLY" -eq 0 ]]; then
  [[ -n "$TOPOLOGY"   ]] || die "Required: -t TOPOLOGY"
  [[ -n "$TRAJECTORY" ]] || die "Required: -x TRAJECTORY"
  [[ -f "$TOPOLOGY"   ]] || die "Topology not found: $TOPOLOGY"
  [[ -f "$TRAJECTORY" ]] || die "Trajectory not found: $TRAJECTORY"
fi

# Resolve LAST: -1 means "all frames" (pass empty string to scripts)
LAST_ARG=""
[[ "$LAST" -ge 0 ]] 2>/dev/null && LAST_ARG="$LAST"

# Build optional --min_subparam_size arg (underscore matches argparse dest)
MIN_SUBPARAM_ARGS=()
[[ -n "$MIN_SUBPARAM_SIZE" ]] && MIN_SUBPARAM_ARGS=(--min_subparam_size "$MIN_SUBPARAM_SIZE")

mkdir -p "$OUTBASE"

# ---------------------------------------------------------------------------
# Run descriptor scripts
# ---------------------------------------------------------------------------

run_descriptor() {
  local name="$1"          # e.g. adi
  local script="$2"        # e.g. adi_analysis.py
  local extra_args=("${@:3}")
  local out_dir="$OUTBASE/${name}_results"
  mkdir -p "$out_dir"

  log_info "Running ${script} → ${out_dir}"
  "$DESCRIPTOR_PYTHON" "$DESCRIPTORS_DIR/$script" \
    -t "$TOPOLOGY" -x "$TRAJECTORY" \
    --selection "$SELECTION" \
    --output "$out_dir" \
    --first "$FIRST" \
    ${LAST_ARG:+--last "$LAST_ARG"} \
    --skip "$SKIP" \
    "${extra_args[@]}"
  log_ok "${script} done"
}

if [[ "$PLOT_ONLY" -eq 0 ]]; then
  # ADI and SFI do not support --min_subparam_size; pass it only to TFI/VFI/FFI
  run_descriptor adi adi_analysis.py
  run_descriptor sfi sfi_analysis.py --peptide_length "$PEPTIDE_LENGTH"
  run_descriptor tfi tfi_analysis.py "${MIN_SUBPARAM_ARGS[@]}"
  run_descriptor vfi vfi_analysis.py "${MIN_SUBPARAM_ARGS[@]}"
  run_descriptor ffi ffi_analysis.py "${MIN_SUBPARAM_ARGS[@]}"
fi

# ---------------------------------------------------------------------------
# Plot
# ---------------------------------------------------------------------------
PLOTTER="$SCRIPT_DIR/plot_descriptor_subparams.py"
[[ -f "$PLOTTER" ]] || die "Plotter not found: $PLOTTER"

LABEL_ARGS=()
[[ -n "$SIM_LABEL" ]] && LABEL_ARGS=(--sim-label "$SIM_LABEL")

log_info "Running plotter on $OUTBASE"
"$DESCRIPTOR_PYTHON" "$PLOTTER" \
  --descriptor-root "$OUTBASE" \
  "${LABEL_ARGS[@]}"
log_ok "Subparameter plots written to ${OUTBASE}/descriptor_subparameter_analysis/"

# ---------------------------------------------------------------------------
# Last-frame value tables
# ---------------------------------------------------------------------------
TABLES="$SCRIPT_DIR/make_last_frame_tables.py"
[[ -f "$TABLES" ]] || die "Table script not found: $TABLES"

log_info "Running last-frame tables on $OUTBASE"
"$DESCRIPTOR_PYTHON" "$TABLES" \
  --descriptor-root "$OUTBASE" \
  "${LABEL_ARGS[@]}" \
  --last-frames "$LAST_FRAMES"
log_ok "Value tables written to ${OUTBASE}/descriptor_subparameter_analysis/last_frame_tables/"
