#!/bin/bash
# The REAL SC4/SC4-Q4 bead-type set -- Sasselli & Coluzza's OWN CHOSEN set
# (average tube fraction 0.58, the best of the eleven they screened; their
# directory is literally named martini3001_SC4SC4-Q4_choosen) -- under
# protocol P*, so its dimer well can be put on the same axis as
#   Martini 2.1-E        7.24 +- 0.33
#   SC3/TC3-Q3 (real)    3.70 +- 0.21
#   SC3/TC3-Q3 (eps)     3.77 +- 0.22
#   stock Martini 3      0.58 +- 0.14
#
# WHY this run existed.  The band was [3.77, 7.24], whose floor came from
# SC3/TC3-Q3 -- the only COMBINED S/T set the paper reports as tube-forming, and
# NOT one of the three it ranks above a 0.4 tube fraction.  So the floor was set
# by a marginal tube-former.  This measured where the paper's best set sits.
#
# RESULT (2026-08-13): 5.50 +- 0.19 kJ/mol at 0.675 nm.  The band is now
# [5.50, 7.24], both endpoints being force fields with a measured tube fraction
# of 0.58, one per Martini generation.  See FINDINGS-2026-08-08 SS13.
#
# VALIDATION ONLY.  SC4/SC4-Q4 needs sigma 0.340 -> 0.410 nm (+20.6 %) on the two
# ring beads, so it is permanently outside the optimizer's epsilon-only search
# space and can never be a starting force field.  Bead types are changed here for
# the same reason run_beadswap.sh changed them: to measure a reference point.
#
# ONE REAL DIFFERENCE FROM run_beadswap.sh.  SC3/TC3-Q3 shares stock's masses
# (72/54/36/36), so it could reuse stock's 1/m_i pull weights.  SC4/SC4-Q4 does
# NOT (72/54/54/54).  Reusing them would bias the reference point toward SC2/SC3
# and measure a different coordinate.  Hence --ff m3s and the sibling
# run_dimer_pmf_sbeads.py, whose only change is that mass row.
set -u
REPO=/ds/students/go34rit_ege_baris_acar/Thesis/jax-martini
P=$REPO/phase0_preflight/pstar
SRC=$REPO/equilibrium_measurements_2026_08/03_dimer_free_energy
PY=/home/go34rit/miniconda3/envs/jax-martini-gpu/bin/python
GMX=/home/go34rit/programs/gromacs-2025.3/bin/gmx_mpi
lbl=sc4sc4q4

# Concurrency is deliberately below run_beadswap.sh's 8x2: phase8b is using 31
# cores and an 800-FF test another 16, so this takes 6x2 = 12 of the 64.  Window
# count, length, spacing, spring and mdp are byte-identical to the other P* runs;
# concurrency changes wall time only, never physics.
echo "=== [$lbl] $(date +%H:%M:%S) build ==="
mkdir -p $P/$lbl
$PY $SRC/build_dimer.py --ff m3 --out-dir $P/$lbl/build --common-dir $P/common_sc4sc4q4 \
    --box-nm 5.2 --init-sep-nm 0.45 --ntomp 4 --gmx $GMX > $P/$lbl/build.log 2>&1 || exit 1
echo "=== [$lbl] $(date +%H:%M:%S) eq+steer+windows+run ==="
$PY $REPO/phase0_preflight/run_dimer_pmf_sbeads.py --ff m3s --ffdir $P/$lbl \
    --r-min 0.30 --r-max 1.80 --spacing 0.05 --k 1000 \
    --eq-steps 250000 --prod-steps 1100000 --pull-nstout 250 \
    --concurrency 6 --ntomp-setup 4 --ntomp-window 2 --gmx $GMX > $P/$lbl/run.log 2>&1 || exit 1
echo "=== [$lbl] $(date +%H:%M:%S) DONE, $(ls -d $P/$lbl/windows/w*/umb.gro 2>/dev/null | wc -l)/31 windows ==="
