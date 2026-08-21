#!/bin/bash
# Run the full held-out-test analysis suite on a finished 800-FF test
# simulation (SASA/AP, the 5-descriptor + TFI-subparameter suite, and the
# TFI-vs-perfect-tube comparison figure) -- the exact chain phase6/6b/6c/8
# used, confirmed by file mtimes. Usage:
#
#   analyze_800ff_test.sh <run_dir> <sim_label>
#
# Requires <run_dir>/test/DONE_MARKER (i.e. run_test.sh finished).
#
# Promoted 2026-08-16 (plan_FF_PMF.md SS17.2) from an old session's /tmp
# scratchpad. Paths are derived from this script's own location, not a
# hardcoded absolute path.
set -euo pipefail

RUN_DIR="$1"
SIM_LABEL="$2"
SELF_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
FORK="$(dirname "$SELF_DIR")"
TEST_DIR="$RUN_DIR/test"

cd "$FORK"

if [ ! -f "$TEST_DIR/DONE_MARKER" ]; then
    echo "FATAL: $TEST_DIR/DONE_MARKER not present -- MD run isn't finished"
    exit 1
fi

mkdir -p "$TEST_DIR/analysis"

echo "=== 1/4: SASA / AP ==="
bash analyses/run_sasa_ap.sh -g "$TEST_DIR/md.gro" -s "$TEST_DIR/md.tpr" -x "$TEST_DIR/md.xtc" \
    -o "$TEST_DIR/analysis/sasa_ap" --sim-label "${SIM_LABEL}-800FF"

echo "=== 2/4: Descriptor suite (ADI/SFI/TFI/VFI/FFI + subparams + last-frame tables) ==="
bash analyses/run_descriptor_subparams.sh \
    -t "$TEST_DIR/md.tpr" -x "$TEST_DIR/md.xtc" \
    -s "name BB or name SC1 or name SC2 or name SC3" \
    -o "$TEST_DIR/analysis/descriptor_results" --sim-label "${SIM_LABEL}-800FF"

echo "=== 3/4: TFI-vs-perfect-tube comparison figure ==="
/home/go34rit/miniconda3/envs/jax-martini-gpu/bin/python3 analyses/make_tfi_perfect_comparison.py \
    --descriptor-root "$TEST_DIR/analysis/descriptor_results" \
    --sim-label "${SIM_LABEL}-800FF" \
    --out "$TEST_DIR/analysis/descriptor_results/tfi_perfect_comparison.png"

echo "=== 4/4: Contact share by bead-pair type (six site pairs, section 3) ==="
/home/go34rit/miniconda3/envs/jax-martini-gpu/bin/python3 analyses/contact_share_analysis.py \
    --mode trajectory \
    --topology "$TEST_DIR/md.tpr" --trajectory "$TEST_DIR/md.xtc" \
    --out-dir "$TEST_DIR/analysis/contact_share" --label "${SIM_LABEL}-800FF"

echo "=== DONE: $TEST_DIR/analysis ==="
