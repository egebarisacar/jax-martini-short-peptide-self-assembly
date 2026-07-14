#!/usr/bin/env bash
# =============================================================================
# 400FF_ap_tfi_optimization.sh
#
# Launches a 400-FF diphenylalanine self-assembly optimization using the
# FF_self_assembly_AP_TFI fork (AP guardrail + TFI/VFI morphology contrast
# loss, see FF_self_assembly_AP_TFI/README.md and plan.md Appendix A).
#
# Box/concentration derivation (do not re-derive, see plan.md / update.md
# 2026-07-14 entry for the full record):
#   The paper's Screening Step 0 (Sasselli & Coluzza, JCTC 2024, Table 1) runs
#   1200 FF and 1600 FF in the SAME 24.5 nm cubic box, which means they do NOT
#   share a concentration: 1200 FF/24.5nm^3 = 135 mM, 1600 FF/24.5nm^3 = 181 mM
#   (both confirmed against this repo's own targets/ff_step0_1600 .gro box and
#   against Table 1). This 400-FF box is sized to match the 1200-FF reference's
#   135 mM concentration (V scales linearly with N at fixed concentration):
#     V_400 = (24.5 nm)^3 * (400/1200) = 4902.0 nm^3  =>  L_400 = 16.9874 nm
#   AP target/window (3.55, [3.3, 3.8]) and the Morphology block are therefore
#   copied verbatim from targets/ff_step0_1200 (same concentration anchor).
#
# What this script does, in order:
#   1. Preflight checks (conda env, gmx, GPU).
#   2. Ensures the external Descriptors suite (github.com/Tuttlelab/Descriptors)
#      is checked out locally -- required every iteration by opt_wet_m3.py's
#      run_descriptor_suite() call, NOT optional/logging-only.
#   3. Builds the self-contained Step-0 target (FF_self_assembly_AP_TFI/
#      build_step0_target.py: insert-molecules -> solvate -> EM) if it does not
#      already exist -- targets/ is gitignored, so a fresh clone never has it.
#   4. Launches FF_self_assembly_AP_TFI/opt_wet_m3.py in the background,
#      following this repo's run-directory convention (context.md SS9):
#      output/<run-name>/{log,obj,ref_traj,analysis}/, start_command.sh copied
#      into the run dir once it exists.
#
# Tested (smoke test, 2026-07-14): 1-iteration/20000-step run on this exact
# target completed cleanly end-to-end (GPU 2, jax-martini-gpu env) after fixing
# a real bug this exposed in descriptor_metrics.py's load_descriptor_series
# (ADI omits CSV rows for frames with zero qualifying aggregates, unlike
# TFI/SFI/VFI/FFI which always write a zero row -- positional reading silently
# misaligned the series; fixed to reindex by the CSV's Frame column instead).
# See update.md 2026-07-14 for the full record.
#
# Usage:
#   bash 400FF_ap_tfi_optimization.sh
# The script asks exactly one interactive question -- "Which GPU do you want to
# use? Enter a number: " -- and uses that answer as the physical GPU index
# (sets CUDA_VISIBLE_DEVICES). Everything else below is a fixed production
# setting or an environment-variable override (export before running), no
# further prompts.
#
# Configurable (export before running, or edit the defaults below):
#   CONDA_ENV_NAME       jax-martini-gpu
#   GMX_PATH              <conda env>/bin/gmx  (override if using a separate GROMACS install)
#   DESCRIPTORS_ROOT       <repo>/../Descriptors  (auto git-cloned if missing)
#   RUN_NAME               ff400-step0-50Msteps-ap3.55-35iter-aptfi-gpu<N>
#   N_ITERS                35
#   SIM_TIME_US             1.25   (simulated time per reference resample; converted to
#                                   steps via the mdp timestep, 0.025 ps -> 50,000,000
#                                   steps -- same physical kinetics budget as the
#                                   1200/1600 production runs, does NOT scale with
#                                   peptide count. Override N_STEPS_PER_SIM directly to
#                                   bypass this conversion.)
#   SAMPLE_EVERY            50000
# =============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

# ---- GPU selection (interactive -- the only question this script asks) ----
while true; do
  read -rp "Which GPU do you want to use? Enter a number: " GPU_ID
  if [[ "$GPU_ID" =~ ^[0-9]+$ ]]; then
    break
  fi
  echo "Please enter a valid GPU number (e.g. 0, 1, 2, 3)."
done

# ---- Target system (see derivation in the header comment above) -----------
N_PEPTIDES=400
BOX_NM=16.9874
CONCENTRATION_MM=135.5
AP_TARGET=3.55
AP_LOWER=3.3
AP_UPPER=3.8
TARGET_DIR="FF_self_assembly_AP_TFI/targets/ff_step0_${N_PEPTIDES}"

# ---- Environment / compute -------------------------------------------------
CONDA_ENV_NAME="${CONDA_ENV_NAME:-jax-martini-gpu}"
CONDA_BASE="$(conda info --base 2>/dev/null || echo "$HOME/miniconda3")"
ENV_PYTHON="${ENV_PYTHON:-$CONDA_BASE/envs/$CONDA_ENV_NAME/bin/python}"
GMX_PATH="${GMX_PATH:-$CONDA_BASE/envs/$CONDA_ENV_NAME/bin/gmx}"
DESCRIPTORS_ROOT="${DESCRIPTORS_ROOT:-$SCRIPT_DIR/../Descriptors}"

# ---- Run / optimizer hyperparameters (see header) --------------------------
SEED="${SEED:-0}"
N_ITERS="${N_ITERS:-35}"
N_EQ_STEPS_PER_SIM="${N_EQ_STEPS_PER_SIM:-1}"
TIMESTEP_PS=0.025   # must match FF_self_assembly_AP_TFI/templates/ff_{eq,md}.mdp's dt
SIM_TIME_US="${SIM_TIME_US:-1.25}"
# 1 us = 1,000,000 ps -- N_STEPS_PER_SIM = (SIM_TIME_US * 1e6 ps) / TIMESTEP_PS.
# Sanity check: 1.25 * 1e6 / 0.025 = 50,000,000 steps (matches the 1200/1600 production runs).
N_STEPS_PER_SIM="${N_STEPS_PER_SIM:-$(awk -v t="$SIM_TIME_US" -v dt="$TIMESTEP_PS" 'BEGIN{printf "%.0f", (t*1000000)/dt}')}"
SAMPLE_EVERY="${SAMPLE_EVERY:-50000}"
LR="${LR:-0.01}"
RAY_NUM_CPUS="${RAY_NUM_CPUS:-16}"
STEPS_MSTEPS_LABEL="$(awk -v n="$N_STEPS_PER_SIM" 'BEGIN{printf "%g", n/1000000}')"
RUN_NAME="${RUN_NAME:-ff${N_PEPTIDES}-step0-${STEPS_MSTEPS_LABEL}Msteps-ap${AP_TARGET}-${N_ITERS}iter-aptfi-gpu${GPU_ID}}"

# =============================================================================
# 1. Preflight checks
# =============================================================================
echo "== Preflight checks =="

if [ ! -x "$ENV_PYTHON" ]; then
  echo "ERROR: conda env python not found at $ENV_PYTHON" >&2
  echo "Run jax-martini_self_assembly_environment.sh first (see that script's header" >&2
  echo "for the GROMACS caveat), or set ENV_PYTHON/CONDA_ENV_NAME explicitly." >&2
  exit 1
fi
echo "  conda env python: $ENV_PYTHON"

if [ ! -x "$GMX_PATH" ]; then
  echo "ERROR: gmx not found at $GMX_PATH" >&2
  echo "Set GMX_PATH to a working CUDA-capable GROMACS >=2024 (thread-MPI build)." >&2
  exit 1
fi
echo "  gmx: $GMX_PATH ($("$GMX_PATH" --version 2>/dev/null | grep -m1 'GROMACS version' || true))"

if command -v nvidia-smi >/dev/null 2>&1; then
  gpu_line="$(nvidia-smi --query-gpu=index,memory.used,memory.total,utilization.gpu --format=csv,noheader,nounits | awk -F, -v id="$GPU_ID" '$1+0==id')"
  if [ -n "$gpu_line" ]; then
    used_mib="$(echo "$gpu_line" | awk -F, '{print $2+0}')"
    util_pct="$(echo "$gpu_line" | awk -F, '{print $4+0}')"
    echo "  GPU $GPU_ID: ${used_mib} MiB used, ${util_pct}% util"
    if [ "$used_mib" -gt 2000 ] || [ "$util_pct" -gt 10 ]; then
      echo "  WARNING: GPU $GPU_ID looks busy (this may be someone else's job --" >&2
      echo "  check 'nvidia-smi'; Ctrl-C now and rerun to pick a different GPU if needed)." >&2
    fi
  fi
fi

# =============================================================================
# 2. External Descriptors suite (hard dependency of opt_wet_m3.py every
#    iteration, not optional -- see header comment).
# =============================================================================
echo "== Descriptors suite =="
if [ ! -f "$DESCRIPTORS_ROOT/shape_tracker.py" ]; then
  echo "  Not found at $DESCRIPTORS_ROOT -- cloning github.com/Tuttlelab/Descriptors"
  git clone https://github.com/Tuttlelab/Descriptors "$DESCRIPTORS_ROOT"
else
  echo "  Found: $DESCRIPTORS_ROOT"
fi
DESCRIPTORS_ROOT="$(cd "$DESCRIPTORS_ROOT" && pwd)"

# =============================================================================
# 3. Build the Step-0 target if it doesn't already exist (targets/ is
#    gitignored -- see .gitignore -- so a fresh clone never has it).
# =============================================================================
echo "== Step-0 target ($N_PEPTIDES FF, ${BOX_NM} nm box, ${CONCENTRATION_MM} mM) =="
if [ -f "$TARGET_DIR/ff${N_PEPTIDES}_em.gro" ] && [ -f "$TARGET_DIR/ff${N_PEPTIDES}_303K.yaml" ]; then
  echo "  Already built: $TARGET_DIR"
else
  "$ENV_PYTHON" FF_self_assembly_AP_TFI/build_step0_target.py \
    --n-peptides "$N_PEPTIDES" \
    --box-nm "$BOX_NM" \
    --concentration-mm "$CONCENTRATION_MM" \
    --out-dir "$TARGET_DIR" \
    --gmx "$GMX_PATH" \
    --ap-target "$AP_TARGET" --ap-lower "$AP_LOWER" --ap-upper "$AP_UPPER" \
    --system-name "FF${N_PEPTIDES}"
fi

# =============================================================================
# 4. Launch the optimizer (background, run-directory convention per
#    context.md SS9: start_command.sh at run root, log/run.log inside).
# =============================================================================
mkdir -p output
BOOT_LOG="output/${RUN_NAME}.boot.log"
RUN_DIR="output/${RUN_NAME}"

if [ -d "$RUN_DIR" ]; then
  echo "ERROR: $RUN_DIR already exists -- pick a different RUN_NAME or remove it first." >&2
  exit 1
fi

echo "== Launching optimizer: $RUN_NAME (GPU $GPU_ID) =="
CUDA_VISIBLE_DEVICES="$GPU_ID" XLA_PYTHON_CLIENT_PREALLOCATE=false nohup \
"$ENV_PYTHON" FF_self_assembly_AP_TFI/opt_wet_m3.py \
  --run-name "$RUN_NAME" \
  --seed "$SEED" \
  --checkpoint-every 25 \
  --use-ray \
  --gromacs-path "$GMX_PATH" \
  --n-eq-steps-per-sim "$N_EQ_STEPS_PER_SIM" \
  --n-steps-per-sim "$N_STEPS_PER_SIM" \
  --sample-every "$SAMPLE_EVERY" \
  --optimizer-type adagrad \
  --min-neff-factor 0.97 \
  --max-approx-iters 3 \
  --n-iters "$N_ITERS" \
  --lr "$LR" \
  --targets-dir "$TARGET_DIR" \
  --save-every 5 \
  --ray-num-cpus "$RAY_NUM_CPUS" \
  --ray-num-gpus 1 \
  --output-dir output/ \
  --swarmcg-w1 10.0 \
  --swarmcg-eps 10 \
  --peptide-selection "name BB or name SC1 or name SC2 or name SC3" \
  --aromatic-selection "name SC1 or name SC2 or name SC3" \
  --backbone-selection "name BB" \
  --water-selection "name W or name SW or name TW or type W or type SW or type TW" \
  --ap-ndx-command "a BB SC1 SC2 SC3" \
  --tail-fraction 0.1 \
  --min-tail-frames 5 \
  --pair-scope intermolecular \
  --aromatic-atom-names SC1,SC2,SC3 \
  --backbone-atom-names BB \
  --water-bead-types W,SW,TW \
  --initial-aromatic-ff-scale 1.0 \
  --initial-aromatic-water-scale 1.0 \
  --initial-backbone-water-scale 1.0 \
  --lj-cutoff-nm 1.1 \
  --descriptors-root "$DESCRIPTORS_ROOT" \
  --descriptor-conda-env "$CONDA_ENV_NAME" \
  --descriptor-python-path "$ENV_PYTHON" \
  > "$BOOT_LOG" 2>&1 &

PID=$!
echo "Launched PID $PID on GPU $GPU_ID; bootstrap log: $BOOT_LOG"

(
  while [ ! -d "$RUN_DIR" ]; do sleep 0.5; done
  while [ ! -d "$RUN_DIR/log" ]; do sleep 0.5; done
  mv "$BOOT_LOG" "$RUN_DIR/log/run.log"
  cp "$SCRIPT_DIR/400FF_ap_tfi_optimization.sh" "$RUN_DIR/start_command.sh"
  chmod +x "$RUN_DIR/start_command.sh" 2>/dev/null || true
  cp "$SCRIPT_DIR/400FF_ap_tfi_optimization.sh" "$RUN_DIR/log/start_command.txt"
  echo "Log moved to $RUN_DIR/log/run.log; launcher copied to $RUN_DIR/start_command.sh"
) &
