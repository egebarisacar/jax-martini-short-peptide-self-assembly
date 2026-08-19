#!/usr/bin/env bash
# Task A: wait for the 78 umbrella windows to finish, then run gmx wham with
# bootstrap error bars for each force field and render the comparison figure.
set -uo pipefail
cd "$(dirname "$0")"
WEEK=".."

echo "[A] waiting for the dimer window pool ..."
while pgrep -f "pool_runner.py --jobs joblist_dimer" > /dev/null; do sleep 120; done
echo "[A] pool finished: $(grep -c 'ok in' "$WEEK/logs/A_dimer_pool.log") windows completed"

for FF in m3 m21E; do
  ls -d "$PWD/$FF"/windows/w*/ | sort > "wlist_$FF.txt"
  echo "[A] WHAM for $FF ($(wc -l < "wlist_$FF.txt") windows)"
  python "$WEEK/shared_inputs/analyse_pmf.py" --windows "wlist_$FF.txt" --label "$FF" \
    --out-dir wham --begin-ps 20000 --bootstrap 200 \
    >> "$WEEK/logs/A_wham_$FF.log" 2>&1 \
    || echo "[A] WARNING: wham failed for $FF (see logs/A_wham_$FF.log)"
done

python "$WEEK/shared_inputs/plot_pmf.py" --dir wham --labels m21E,m3 \
  --names "Martini 2.1-E,Martini 3" \
  --title "FF dimerization PMF — geometric-centre separation, 39 windows per force field, 150 ns each" \
  --xlabel "FF-FF geometric-centre distance (nm)" \
  --reference-note "All-atom reference (Anderson, Lake & McCullagh 2018, ff14ipq): global minimum 7.0 +/- 0.5 kcal/mol = 29.3 +/- 2.1 kJ/mol at 0.625 nm, shoulder 1.2 kcal/mol at 0.975 nm." \
  --out fig_03_dimer_free_energy.png >> "$WEEK/logs/A_plot.log" 2>&1 \
  || echo "[A] WARNING: plotting failed (see logs/A_plot.log)"
echo "[A] analysis complete"
