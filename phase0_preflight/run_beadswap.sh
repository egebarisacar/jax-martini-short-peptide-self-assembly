#!/bin/bash
# The REAL SC3/TC3-Q3 bead-type set, under protocol P*, so it can be compared
# with the epsilon-multiplier emulation of the same set (3.77 +- 0.22 kJ/mol).
# Bead types ARE changed here -- this run exists only to test whether the
# emulation the optimizer can actually reach is a faithful stand-in.
set -u
REPO=/ds/students/go34rit_ege_baris_acar/Thesis/jax-martini
P=$REPO/phase0_preflight/pstar
SRC=$REPO/equilibrium_measurements_2026_08/03_dimer_free_energy
PY=/home/go34rit/miniconda3/envs/jax-martini-gpu/bin/python
GMX=/home/go34rit/programs/gromacs-2025.3/bin/gmx_mpi
lbl=beadswap
echo "=== [$lbl] $(date +%H:%M:%S) build ==="
mkdir -p $P/$lbl
$PY $SRC/build_dimer.py --ff m3 --out-dir $P/$lbl/build --common-dir $P/common_beadswap \
    --box-nm 5.2 --init-sep-nm 0.45 --ntomp 4 --gmx $GMX > $P/$lbl/build.log 2>&1 || exit 1
echo "=== [$lbl] $(date +%H:%M:%S) eq+steer+windows+run ==="
$PY $SRC/run_dimer_pmf.py --ff m3 --ffdir $P/$lbl \
    --r-min 0.30 --r-max 1.80 --spacing 0.05 --k 1000 \
    --eq-steps 250000 --prod-steps 1100000 --pull-nstout 250 \
    --concurrency 8 --ntomp-setup 4 --ntomp-window 2 --gmx $GMX > $P/$lbl/run.log 2>&1 || exit 1
echo "=== [$lbl] $(date +%H:%M:%S) DONE, $(ls -d $P/$lbl/windows/w*/umb.gro 2>/dev/null | wc -l)/31 windows ==="
