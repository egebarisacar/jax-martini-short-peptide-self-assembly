#!/bin/bash
# Protocol P*: 31 windows 0.30-1.80 nm, k=1000, 5.2 nm box, 2+20 ns, 303 K, dt 20 fs, C-rescale.
# Three force fields, all under the IDENTICAL protocol so the comparison is clean:
#   stock  = stock Martini 3 (default bead types, default epsilons)
#   routeA = stock Martini 3 bead types, four grouped epsilon multipliers applied
#            (aromatic-aromatic 1.000, aromatic-backbone 1.390, aromatic-water 0.900,
#             backbone-water 0.897) -- i.e. a point the optimizer can reach
#   m21E   = Martini 2.1-E, the target
set -u
REPO=/ds/students/go34rit_ege_baris_acar/Thesis/jax-martini
P=$REPO/phase0_preflight/pstar
SRC=$REPO/equilibrium_measurements_2026_08/03_dimer_free_energy
SH=$REPO/equilibrium_measurements_2026_08/shared_inputs
PY=/home/go34rit/miniconda3/envs/jax-martini-gpu/bin/python
GMX=/home/go34rit/programs/gromacs-2025.3/bin/gmx_mpi

run_one () {   # $1 label   $2 ff-key   $3 common-dir
  lbl=$1; ff=$2; common=$3
  echo "=== [$lbl] $(date +%H:%M:%S) build ==="
  mkdir -p $P/$lbl
  $PY $SRC/build_dimer.py --ff $ff --out-dir $P/$lbl/build --common-dir $common \
      --box-nm 5.2 --init-sep-nm 0.45 --ntomp 8 --gmx $GMX  > $P/$lbl/build.log 2>&1 || return 1
  echo "=== [$lbl] $(date +%H:%M:%S) eq+steer+windows+run ==="
  $PY $SRC/run_dimer_pmf.py --ff $ff --ffdir $P/$lbl \
      --r-min 0.30 --r-max 1.80 --spacing 0.05 --k 1000 \
      --eq-steps 250000 --prod-steps 1100000 --pull-nstout 250 \
      --concurrency 14 --ntomp-setup 8 --ntomp-window 2 --gmx $GMX > $P/$lbl/run.log 2>&1 || return 1
  n=$(ls -d $P/$lbl/windows/w*/umb.gro 2>/dev/null | wc -l)
  echo "=== [$lbl] $(date +%H:%M:%S) DONE, $n/31 windows finished ==="
}

run_one stock  m3   $P/common_stock
run_one routeA m3   $P/common_routeA
run_one m21E   m21E $SH
echo "ALL DONE $(date +%H:%M:%S)"
