#!/bin/bash
# The machine is shared.  How should ~32 cores be spent on ONE FULL ROUND?
#
# IMPORTANT: every configuration below completes ALL 31 windows.  Configurations
# that run fewer windows at a time simply take more batches.  Comparing the wall
# time of a single batch would compare different amounts of work.
set -u
GMX=/home/go34rit/programs/gromacs-2025.3/bin/gmx_mpi
SRC=/ds/students/go34rit_ege_baris_acar/Thesis/jax-martini/phase0_preflight/pstar/stock/windows/w0p55/umb.tpr
B=/ds/students/go34rit_ege_baris_acar/Thesis/jax-martini/phase0_preflight/cpu_budget
NWIN=31
rm -rf $B; mkdir -p $B

round () { conc=$1; ntomp=$2
  d=$B/c${conc}t${ntomp}; mkdir -p "$d"
  for i in $(seq 1 $NWIN); do mkdir -p "$d/w$i"; cp $SRC "$d/w$i/in.tpr"; done
  s=$(date +%s.%N)
  running=0
  for i in $(seq 1 $NWIN); do
    ( cd "$d/w$i" && $GMX mdrun -s in.tpr -deffnm b -nsteps 200000 -ntomp $ntomp -nb cpu -pin off > m.log 2>&1 ) &
    running=$((running+1))
    if [ $running -ge $conc ]; then wait -n 2>/dev/null || wait; running=$((running-1)); fi
  done
  wait
  e=$(date +%s.%N)
  per=$(grep -h "^Performance:" "$d"/w*/b.log 2>/dev/null | awk '{s+=$2} END {printf "%.0f", s/NR}')
  printf "  %-24s %2d cores | %6s ns/day per window | ALL 31 WINDOWS in %6.1f s\n" \
     "$conc windows x $ntomp thread(s)" $((conc*ntomp)) "$per" $(echo "$e-$s"|bc)
}
echo "ONE FULL ROUND = 31 windows, 200000 steps each.  Every row below finishes all 31."
round 31 1
round 16 2
round  8 4
round 31 2
