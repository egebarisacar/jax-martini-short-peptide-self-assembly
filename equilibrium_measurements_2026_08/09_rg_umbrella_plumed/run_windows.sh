#!/usr/bin/env bash
# Run the Rg umbrella windows: equilibration, then grompp, then production.
# PLUMED-patched GROMACS, CPU only (the GPUs belong to another user).
set -uo pipefail
cd "$(dirname "$0")"

source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate gmx-plumed
export PLUMED_KERNEL="$CONDA_PREFIX/lib/libplumedKernel.so"
GMX="$HOME/programs/gromacs-2025.0-plumed/bin/gmx"

WINDOWS=${WINDOWS:-windows_martini21E/windows.txt}
CONC=${CONC:-5}
NTOMP=${NTOMP:-3}

stage () {                       # stage <deffnm> <plumed file>
  local name=$1 plumed=$2 n=0
  echo "=== [rg] stage $name ==="
  while read -r w; do
    [ -z "$w" ] && continue
    if [ -f "$w/$name.gro" ]; then echo "  skip $(basename $w) ($name done)"; continue; fi
    if [ ! -f "$w/$name.tpr" ]; then echo "  skip $(basename $w) (no $name.tpr)"; continue; fi
    # -ntmpi 1 is required: PLUMED's MPI interface refuses to run under
    # thread-MPI with more than one rank. This is a thread-MPI build, so the
    # flag is accepted (it would be fatal on the real-MPI gmx_mpi binary).
    ( cd "$w" && "$GMX" mdrun -deffnm "$name" -plumed "$plumed" \
        -ntmpi 1 -ntomp "$NTOMP" -nb cpu -pin off > "mdrun_$name.log" 2>&1 ) &
    n=$((n+1))
    if [ $((n % CONC)) -eq 0 ]; then wait; fi
  done < "$WINDOWS"
  wait
  echo "=== [rg] stage $name finished ==="
}

stage eq plumed_eq.dat

echo "=== [rg] grompp production ==="
while read -r w; do
  [ -z "$w" ] && continue
  [ -f "$w/umb.tpr" ] && continue
  [ ! -f "$w/eq.gro" ] && { echo "  $(basename $w): no eq.gro, skipping"; continue; }
  ( cd "$w" && "$GMX" grompp -f umb.mdp -c eq.gro -p topol.top -o umb.tpr -maxwarn 5 \
      > grompp_umb.log 2>&1 ) || echo "  grompp failed in $(basename $w)"
done < "$WINDOWS"

stage umb plumed.dat
echo "=== [rg] ALL DONE ==="
