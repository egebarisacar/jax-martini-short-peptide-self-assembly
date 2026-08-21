#!/bin/bash
# Set up and run an 800-FF held-out test simulation for a finished dimer-PMF
# optimization run, mirroring phase8/phase6c/phase6b/phase6's own test/
# directories exactly (same inputs, same em2->eq->md chain, same analysis
# suite). Usage:
#
#   run_800ff_test.sh <run_dir> <gpu_id> <sim_label>
#
# e.g. run_800ff_test.sh \
#        output/phase8b-dimer_80mer-4p-200iter 2 phase8b
#
# <run_dir> must have a finished log/group_scales.txt (i.e. the optimizer run
# is done). This script only sets up test/ and launches run_test.sh in the
# background; it does NOT run the three post-MD analysis scripts (those need
# the trajectory to exist first) -- run analyze_800ff_test.sh afterwards.
#
# Promoted 2026-08-16 (plan_FF_PMF.md SS17.2) from an old session's /tmp
# scratchpad. Paths below are derived from this script's own location
# ($SELF_DIR/$FORK), not a hardcoded absolute path, so this survives both
# the fork rename and the loss of /tmp.
set -euo pipefail

RUN_DIR="$1"
GPU_ID="$2"
SIM_LABEL="$3"

SELF_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
FORK="$(dirname "$SELF_DIR")"
# 2026-08-19: the original template, phase8-dimer_80mer-4p-200iter-WITHDRAWN,
# was deleted (important.md Q52.8, the whole 21 GB run withdrawn) -- this
# script silently pointed at a directory that no longer existed until caught
# while setting up phase13f's test. Retargeted to phase13c's test/, a stable,
# already-verified 800-FF test directory with byte-identical inputs (see the
# comment below this template covers). The old template's embedded label
# ("phase13c" in this one, was the withdrawn run's own name before) is
# still swapped for $SIM_LABEL two blocks down.
TEMPLATE_TEST="$FORK/output/phase13c-dimer-split_4to8p-50iter/test"

cd "$FORK"
TEST_DIR="$RUN_DIR/test"

if [ ! -f "$RUN_DIR/log/group_scales.txt" ]; then
    echo "FATAL: $RUN_DIR/log/group_scales.txt not found -- optimizer run isn't finished (or never ran)"
    exit 1
fi

echo "=== Setting up $TEST_DIR ==="
mkdir -p "$TEST_DIR/inputs" "$TEST_DIR/best_param_set"

# Byte-identical across every prior 800-FF test (md5-verified 2026-08-14):
# the 800-FF box, index, peptide itp, and all three mdp files never change
# between runs -- only the optimized epsilons and the topology's system-name
# comment do.
for f in ff800_start.gro ff800.ndx FF_cg.itp em2.mdp eq.mdp md.mdp \
         martini_v3.0.0_ions_v1.itp martini_v3.0.0_solvents_v1.itp; do
    cp "$TEMPLATE_TEST/inputs/$f" "$TEST_DIR/inputs/$f"
done

echo "=== Rebuilding optimized itp from $RUN_DIR/log/group_scales.txt ==="
/home/go34rit/miniconda3/envs/jax-martini-gpu/bin/python3 "$SELF_DIR/rebuild_optimized_itp.py" \
    "$RUN_DIR" "$TEST_DIR/inputs/martini_v3.0.0_optimized.itp"
cp "$TEST_DIR/inputs/martini_v3.0.0_optimized.itp" "$TEST_DIR/best_param_set/martini_v3.0.0_optimized.itp"
if [ -f "$TEST_DIR/inputs/martini_v3.0.0_optimized_scales_summary.txt" ]; then
    cp "$TEST_DIR/inputs/martini_v3.0.0_optimized_scales_summary.txt" "$TEST_DIR/best_param_set/"
fi

echo "=== Writing topol_800.top ==="
# Fixed 2026-08-16 (plan_FF_PMF.md SS17.2, important.md Q42.8): the system
# name is on the line AFTER "[ system ]", not on a line starting "; System:"
# (no such line exists in this file) -- the old sed matched nothing and
# silently fell through to a verbatim copy, so phase9's and phase9b's
# topol_800.top both read "optimized params from phase8-...". The force
# fields themselves were never wrong (each is rebuilt from its own run's
# scales above) -- only this label was. Targets the line immediately after
# "[ system ]" by address, so it can't silently no-op again.
awk -v label="${SIM_LABEL}-800FF" '
    /^\[ system \]/ { print; getline; sub(/optimized params from [^ ]*$/, "optimized params from " label); print; next }
    { print }
' "$TEMPLATE_TEST/inputs/topol_800.top" > "$TEST_DIR/inputs/topol_800.top"

echo "=== Writing run_test.sh (GPU $GPU_ID) ==="
sed -e "s/CUDA_VISIBLE_DEVICES=[0-9]*/CUDA_VISIBLE_DEVICES=$GPU_ID/" \
    -e "s/phase13c/${SIM_LABEL}/g" \
    "$TEMPLATE_TEST/run_test.sh" > "$TEST_DIR/run_test.sh"
chmod +x "$TEST_DIR/run_test.sh"

echo "=== Launching (background, log at $TEST_DIR/run_test.log) ==="
cd "$TEST_DIR"
nohup ./run_test.sh > /dev/null 2>&1 &
echo "Launched PID $!"
echo "$!" > launch.pid
echo "Monitor with: tail -f $TEST_DIR/run_test.log"
