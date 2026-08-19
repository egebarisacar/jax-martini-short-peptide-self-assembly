#!/usr/bin/env bash
# Add Martini 2.1-C to the two campaigns that were run for 2.1-E only:
#   (1) the concentration scan  -> 04_concentration_scan
#   (2) the dimer PMF           -> 03_dimer_free_energy
#
# Run sequentially, not in parallel: the four GPUs belong to another user, so
# both stages are CPU-only and there are roughly 27 free threads between them.
# Splitting those across two campaigns at once would just make both slower.
#
# Every setting is copied from the 2.1-E run so the results go on the same axes:
# 14.0 nm fixed box and 200 ns for the scan; 39 windows over 0.30-2.20 nm at
# k = 1000 kJ/mol/nm^2 and 150 ns per window for the dimer.
set -uo pipefail
cd "$(dirname "$0")"
WEEK="$PWD"
LOGS="$WEEK/logs"
mkdir -p "$LOGS"

echo "=== [m21C] stage 1/2: concentration scan (16 systems, 200 ns each) ==="
cd "$WEEK/04_concentration_scan"
JOBS=joblist_m21C.txt CONC=6 NTOMP=4 GPUS="" bash run_chain.sh \
    > "$LOGS/B_chain_m21C.log" 2>&1
echo "=== [m21C] stage 1 finished with status $? ==="

echo "=== [m21C] stage 2/2: dimer PMF (39 windows, 150 ns each) ==="
cd "$WEEK/03_dimer_free_energy"
python build_dimer.py --ff m21C --out-dir "$WEEK/03_dimer_free_energy/windows_martini21C" \
    --common-dir "$WEEK/shared_inputs" --ntomp 4 \
    > "$LOGS/A_build_m21C.log" 2>&1 \
  || { echo "[m21C] ABORT: dimer build failed"; exit 1; }

python run_dimer_pmf.py --ff m21C \
    --ffdir "$WEEK/03_dimer_free_energy/windows_martini21C" \
    --r-min 0.30 --r-max 2.20 --spacing 0.05 --k 1000 \
    --eq-steps 250000 --prod-steps 7500000 \
    --concurrency 12 --ntomp-setup 6 --ntomp-window 2 \
    --stages eq,steer,windows,run \
    > "$LOGS/A_run_m21C.log" 2>&1
echo "=== [m21C] stage 2 finished with status $? ==="
echo "=== [m21C] ALL DONE ==="
