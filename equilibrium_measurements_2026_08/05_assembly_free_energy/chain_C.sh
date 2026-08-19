#!/usr/bin/env bash
# Task C-primary: monomer-detachment PMF from a BACKBONE-RESTRAINED aggregate.
#
# The unrestrained version (dirs m3/, m21E/) is not measurable in Martini 3 --
# the 80-molecule aggregate disintegrates in 5 ns, largest cluster 80/80 -> 6/80 --
# so there is nothing left to detach from. That dissolution is kept and reported
# as a result in its own right (C1_seed_stability.json); this chain runs the
# restrained version (m3_r/, m21E_r/), where the same measurement is well posed
# in both force fields on the same reference structure.
#
# eq and steer are already done for both. Window centres run 2.70 -> 5.00 nm:
# the molecule sits naturally at r = 2.794 nm and the steered pull covers
# 2.67-5.15 nm, so EVERY window is seeded from a genuine steered configuration.
# Starting lower (the first attempt used 2.00) would have seeded seven windows
# from the same 2.695 nm frame and asked the umbrella to drive a molecule deep
# into a restrained aggregate -- a steep repulsive wall that is both badly
# sampled and not part of the binding curve being measured.
set -uo pipefail
cd "$(dirname "$0")"
WEEK=".."
PROD_STEPS=2500000     # 50 ns at dt = 20 fs
RMIN=2.70
RMAX=5.00

for FF in m3_r m21E_r; do
  if [ ! -f "$FF/steer/steer_pullx.xvg" ]; then
    echo "[C] ABORT: $FF/steer/steer_pullx.xvg missing"
    exit 1
  fi
  echo "[C] grompp windows for $FF ($RMIN -> $RMAX nm)"
  if ! python run_detach_pmf.py --ffdir "$FF" --stages windows \
       --r-min "$RMIN" --r-max "$RMAX" --prod-steps "$PROD_STEPS" \
       >> "$WEEK/logs/C_windows_$FF.log" 2>&1; then
    echo "[C] ABORT: windows stage failed for $FF"
    exit 1
  fi
done

paste -d'\n' <(sort m3_r/window_list.txt) <(sort m21E_r/window_list.txt) > joblist_detach.txt
echo "[C] $(wc -l < joblist_detach.txt) windows queued"

echo "[C] waiting for Task B production to release the GPUs ..."
while [ ! -f "$WEEK/logs/B_prod_status.json" ]; do sleep 120; done
while pgrep -f "pool_runner.py --jobs joblist_conc.txt --deffnm prod" > /dev/null; do sleep 120; done
echo "[C] GPUs free -- launching detachment windows"

python "$WEEK/shared_inputs/pool_runner.py" --jobs joblist_detach.txt --deffnm umb \
  --concurrency 8 --ntomp 3 --gpus 0,1,2,3 \
  --status "$WEEK/logs/C_windows_status.json" >> "$WEEK/logs/C_pool.log" 2>&1

echo "[C] windows finished -- running WHAM"
for FF in m3_r m21E_r; do
  python "$WEEK/shared_inputs/analyse_pmf.py" --windows "$FF/window_list.txt" --label "$FF" \
    --out-dir wham --begin-ps 10000 --bootstrap 200 \
    >> "$WEEK/logs/C_wham_$FF.log" 2>&1 \
    || echo "[C] WARNING: wham failed for $FF"
done

python "$WEEK/shared_inputs/plot_pmf.py" --dir wham --labels m21E_r,m3_r \
  --names "Martini 2.1-E,Martini 3" \
  --title "Monomer detachment from an 80-FF aggregate (backbone-restrained), 24 windows per force field, 50 ns each" \
  --xlabel "monomer-to-aggregate geometric-centre distance (nm)" \
  --reference-note "Aggregate carved from a real Martini 2.1-E trajectory; identical starting coordinates in both force fields. Backbone beads restrained (k = 1000 kJ/mol/nm^2), side chains free. Measures binding to a FIXED aggregate architecture, not the full thermodynamics including aggregate relaxation." \
  --out fig_C_detach_pmf.png >> "$WEEK/logs/C_plot.log" 2>&1 \
  || echo "[C] WARNING: plotting failed"
echo "[C] done"
