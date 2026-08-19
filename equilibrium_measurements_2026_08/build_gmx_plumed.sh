#!/usr/bin/env bash
# Build a PLUMED-patched GROMACS inside the gmx-plumed conda environment.
#
# Needed because GROMACS can only bias geometric pull coordinates on its own.
# Biasing a radius of gyration or a solvent-accessible surface area -- which is
# what the assembly free-energy task asks for -- requires PLUMED, and PLUMED has
# to be compiled into GROMACS rather than loaded at run time.
#
# Version note: the main campaign used GROMACS 2025.3, but PLUMED 2.10.1 ships a
# patch for 2025.0, so that is what is built here. Only the biased runs use this
# binary; everything else stays on 2025.3.
#
# No MPI and no GPU: umbrella windows are independent processes, so MPI buys
# nothing, and the GPUs belong to another user.
set -euo pipefail

PREFIX="$HOME/programs/gromacs-2025.0-plumed"
SRCDIR="$HOME/programs/src"
JOBS="${JOBS:-8}"

source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate gmx-plumed

mkdir -p "$SRCDIR"
cd "$SRCDIR"

if [ ! -d gromacs-2025.0 ]; then
  if [ ! -f gromacs-2025.0.tar.gz ]; then
    echo "=== downloading GROMACS 2025.0"
    curl -fsSL -o gromacs-2025.0.tar.gz https://ftp.gromacs.org/gromacs/gromacs-2025.0.tar.gz
  fi
  echo "=== unpacking"
  tar xf gromacs-2025.0.tar.gz
fi

cd gromacs-2025.0
if [ ! -f .plumed_patched ]; then
  echo "=== applying the PLUMED patch"
  plumed patch -p -e gromacs-2025.0 --shared
  touch .plumed_patched
fi

mkdir -p build && cd build
echo "=== configuring"
cmake .. \
  -DCMAKE_INSTALL_PREFIX="$PREFIX" \
  -DGMX_MPI=OFF -DGMX_GPU=OFF \
  -DGMX_BUILD_OWN_FFTW=OFF \
  -DGMX_SIMD=AVX2_256 \
  -DGMX_DOUBLE=OFF \
  -DBUILD_TESTING=OFF \
  -DGMX_BUILD_UNITTESTS=OFF \
  -DCMAKE_BUILD_TYPE=Release

echo "=== building with -j $JOBS"
make -j "$JOBS"
make install

echo "=== done"
"$PREFIX/bin/gmx" --version | head -20
echo "=== plumed support:"
"$PREFIX/bin/gmx" mdrun -h 2>&1 | grep -i plumed || echo "  (no -plumed flag found)"
