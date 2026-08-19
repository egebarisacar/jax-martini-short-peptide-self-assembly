#!/bin/bash
# Is a GPU worth using for these windows?  One window, three ways.
# The workload is 31 INDEPENDENT ~1000-bead jobs, so what matters is
# aggregate throughput (jobs x ns/day each), not single-job speed.
set -u
REPO=/ds/students/go34rit_ege_baris_acar/Thesis/jax-martini
GMX=/home/go34rit/programs/gromacs-2025.3/bin/gmx_mpi
SRC=$REPO/phase0_preflight/pstar/stock/windows/w0p55
B=$REPO/phase0_preflight/gpu_bench
rm -rf $B; mkdir -p $B/{cpu2,cpu8,gpu1,gpu1_ntomp8}
cp $SRC/umb.tpr $B/cpu2/ ; cp $SRC/umb.tpr $B/cpu8/
cp $SRC/umb.tpr $B/gpu1/ ; cp $SRC/umb.tpr $B/gpu1_ntomp8/

run () { d=$1; shift; ( cd $B/$d && $GMX mdrun -s umb.tpr -deffnm bench -nsteps 200000 -pin off "$@" > mdrun.log 2>&1 ); \
         p=$(grep -A1 "^Performance:" $B/$d/bench.log | head -1 | awk '{print $2}'); echo "$d : $p ns/day"; }

echo "one window, 200000 steps (4 ns), stock Martini 3, ~1000 beads"
run cpu2         -ntomp 2 -nb cpu
run cpu8         -ntomp 8 -nb cpu
run gpu1         -ntomp 2 -nb gpu -gpu_id 1
run gpu1_ntomp8  -ntomp 8 -nb gpu -gpu_id 1
