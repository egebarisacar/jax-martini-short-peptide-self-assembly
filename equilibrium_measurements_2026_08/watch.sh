#!/usr/bin/env bash
# One-line status for every pipeline in the week.
cd "$(dirname "$0")"
py() { python -c "$1" 2>/dev/null; }
echo "== $(date '+%H:%M') =="
echo -n "A dimer   : "; echo "$(grep -c 'ok in' logs/A_dimer_pool.log)/78 done, $(grep -c FAILED logs/A_dimer_pool.log) failed"
for s in em2 settle eq prod; do
  f=logs/B_${s}_status.json
  [ -f "$f" ] && echo -n "B $s$(printf '%*s' $((7-${#s})) '')ptr: " && py "
import json;d=json.load(open('$f'))
print(f\"{d['finished']:>2}/{d['total']} done, {len(d['running'])} run, {d['queued']:>2} queued, {d['elapsed_min']:>5.0f} min, failed={len(d['failed'])}\")"
done
echo -n "C setup   : "; for FF in m3_r m21E_r; do
  e=$(awk '/^ *Step *Time/{getline; print $1}' 05_assembly_free_energy/$FF/eq/eq.log 2>/dev/null|tail -1)
  s=$(awk '/^ *Step *Time/{getline; print $1}' 05_assembly_free_energy/$FF/steer/steer.log 2>/dev/null|tail -1)
  echo -n "$FF eq=${e:-0}/250000 steer=${s:-0}  "
done; echo
[ -f logs/C_windows_status.json ] && echo -n "C windows : " && py "
import json;d=json.load(open('logs/C_windows_status.json'))
print(f\"{d['finished']}/{d['total']} done, {d['queued']} queued\")"
echo -n "GPU       : "; nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader | tr '\n' ' '
echo "| load $(uptime | grep -oE 'load average.*')"
