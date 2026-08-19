#!/usr/bin/env bash
# Task B: em2 -> settle -> eq -> prod across all 32 concentration-scan systems.
#
# Each stage is grompp'd for every system, then executed by the shared pool
# runner N-at-a-time across the four GPUs.  Restartable: grompp skips existing
# .tpr files and the pool runner skips systems whose <deffnm>.gro already exists.
#
# A single system failing a stage must NOT abort the other 31, so the pool
# runner's non-zero exit is caught and reported rather than propagated; grompp
# failures still abort, because those mean the inputs are wrong.
set -uo pipefail

cd "$(dirname "$0")"
WEEK=".."
M="$WEEK/shared_inputs/mdp"
LOGS="$WEEK/logs"
# All three overridable: the m21C systems were added later, and the GPUs were
# occupied by another user at the time, so that batch runs CPU-only from its own
# joblist (GPUS="" makes the pool runner pass -nb cpu).
JOBS=${JOBS:-joblist_conc.txt}
CONC=${CONC:-8}
NTOMP=${NTOMP:-3}
GPUS=${GPUS-0,1,2,3}

stage () {          # stage <deffnm> <mdp> <start-structure>
  local name=$1 mdp=$2 start=$3
  echo "=== [chain] grompp $name (from $start) ==="
  python "$WEEK/shared_inputs/grompp_stage.py" --systems "$JOBS" --mdp "$mdp" \
         --start "$start" --deffnm "$name" || { echo "[chain] ABORT: grompp $name failed"; exit 1; }
  echo "=== [chain] mdrun $name ==="
  if ! python "$WEEK/shared_inputs/pool_runner.py" --jobs "$JOBS" --deffnm "$name" \
         --concurrency "$CONC" --ntomp "$NTOMP" --gpus "$GPUS" \
         --status "$LOGS/B_${name}_status.json"; then
    echo "[chain] WARNING: some systems failed stage '$name'; continuing with the rest"
  fi
}

stage em2    "$M/conc_em2.mdp"    em.gro
stage settle "$M/conc_settle.mdp" em2.gro
stage eq     "$M/conc_eq2.mdp"    settle.gro
stage prod   "$M/conc_prod.mdp"   eq.gro
echo "=== [chain] Task B complete ==="
