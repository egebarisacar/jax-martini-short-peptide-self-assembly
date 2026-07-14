#!/usr/bin/env bash
# =============================================================================
# jax-martini_self_assembly_environment.sh
#
# Replicates the "jax-martini-gpu" conda environment used for the FF
# self-assembly optimization work (FF_self_assembly / FF_self_assembly_descriptors
# / FF_self_assembly_AP_TFI, and the descriptor suite they call out to). Run this
# once on a new server before using 400FF_ap_tfi_optimization.sh there.
#
# What this script DOES reproduce (exactly, via a pinned pip freeze captured
# 2026-07-14 from the working environment):
#   - Python 3.11.15 (conda-forge build)
#   - jax/jaxlib 0.6.0 with the CUDA 12 wheels (nvidia-*-cu12 packages) -- these
#     bundle their own CUDA runtime, so they do NOT require a matching system
#     CUDA toolkit, only a sufficiently recent NVIDIA driver.
#   - ray, optax, dm-haiku, flax, equinox, chex (the JAX/ML stack DiffTRe uses)
#   - MDAnalysis, lipyphilic, freud-analysis (trajectory/observable analysis)
#   - scikit-image, scikit-learn, biopython, psutil (needed by the external
#     Descriptors suite's adi/sfi/vfi/tfi/ffi_analysis.py -- added 2026-07-14
#     after discovering the environment had drifted from context.md's note that
#     these were already installed; see update.md).
#   - everything else pinned in the embedded requirements list below (121
#     packages total, `pip freeze` output, byte-for-byte from the source env).
#
# What this script does NOT reproduce, and why:
#   - GROMACS itself. The jax-martini-gpu env's `gmx` (GROMACS 2026.0, CUDA,
#     thread-MPI) is a from-source build dropped directly into the env's bin/
#     directory -- it is not a conda or pip package (confirmed: absent from
#     both `conda list` and `pip freeze` for this env), so there is nothing to
#     replicate via package managers. You need a working CUDA-capable GROMACS
#     (2024+ recommended; the exact version doesn't matter, but it must be a
#     thread-MPI build for the "-ntmpi" flag this fork's code passes to work)
#     available on the other server, either your own existing install or one
#     built from source (https://manual.gromacs.org/current/install-guide/).
#     Point --gromacs-path at it when running 400FF_ap_tfi_optimization.sh.
#
# Usage:
#   bash jax-martini_self_assembly_environment.sh [env-name]
#   (env-name defaults to jax-martini-gpu)
#
# Requires: a working conda/mamba installation on PATH, and a machine with an
# NVIDIA GPU + driver new enough for CUDA 12 (any reasonably recent driver,
# e.g. 525+, is sufficient -- the CUDA 12 pip wheels bundle their own runtime).
# =============================================================================
set -euo pipefail

ENV_NAME="${1:-jax-martini-gpu}"
PYTHON_VERSION="3.11.15"

if command -v mamba >/dev/null 2>&1; then
  CONDA_BIN=mamba
elif command -v conda >/dev/null 2>&1; then
  CONDA_BIN=conda
else
  echo "ERROR: neither 'conda' nor 'mamba' found on PATH." >&2
  echo "Install Miniconda/Miniforge first: https://docs.conda.io/en/latest/miniconda.html" >&2
  exit 1
fi

echo "== Using $CONDA_BIN to create environment '$ENV_NAME' (python=$PYTHON_VERSION) =="
"$CONDA_BIN" create -y -n "$ENV_NAME" "python=$PYTHON_VERSION"

ENV_PYTHON="$("$CONDA_BIN" run -n "$ENV_NAME" python -c 'import sys; print(sys.executable)')"
echo "== Environment python: $ENV_PYTHON =="

REQUIREMENTS_FILE="$(mktemp)"
trap 'rm -f "$REQUIREMENTS_FILE"' EXIT

cat > "$REQUIREMENTS_FILE" <<'PIP_FREEZE_EOF'
absl-py==2.3.1
aiofiles==24.1.0
attrs==25.4.0
bibtexparser==1.4.3
biopython==1.87
certifi==2025.10.5
charset-normalizer==3.4.3
chex==0.1.90
click==8.3.0
contourpy==1.3.1
cycler==0.12.1
dm-haiku @ git+https://github.com/deepmind/dm-haiku@c7b81923dbf20bbc662dc961fc2a33d1c3645703
e3nn-jax @ git+https://github.com/e3nn/e3nn-jax.git@403f0ef159c537c2efa9d3d05799da85a86575d5
einops==0.8.1
equinox==0.13.0
etils==1.13.0
filelock==3.20.0
flax==0.11.2
fonttools==4.60.0
freud-analysis==3.3.1
frozendict==2.4.6
fsspec==2025.9.0
GridDataFormats==1.0.2
grpcio==1.73.0
humanize==4.13.0
idna==3.10
ImageIO==2.37.3
importlib_resources==6.5.2
jax==0.6.0
jax-cuda12-pjrt==0.6.0
jax-cuda12-plugin==0.6.0
jaxlib==0.6.0
Jinja2==3.1.6
joblib==1.5.2
kiwisolver==1.4.9
lazy_loader==0.5
lipyphilic @ https://github.com/p-j-smith/lipyphilic/archive/main.zip#sha256=2faef30298578d08e8c6e1f679d36e13ef2350e3679e0205307586437536da9c
markdown-it-py==4.0.0
MarkupSafe==3.0.3
matplotlib==3.10.0
mdanalysis==2.10.0
mdurl==0.1.2
ml_dtypes==0.5.3
monty==2025.3.3
mpmath==1.3.0
msgpack==1.1.0
narwhals==2.5.0
natsort==8.4.0
networkx==3.5
numpy==2.2.2
nvidia-cublas-cu12==12.9.2.10
nvidia-cuda-cupti-cu12==12.9.79
nvidia-cuda-nvcc-cu12==12.9.86
nvidia-cuda-nvrtc-cu12==12.9.86
nvidia-cuda-runtime-cu12==12.9.79
nvidia-cudnn-cu12==9.21.1.3
nvidia-cufft-cu12==11.4.1.4
nvidia-cusolver-cu12==11.7.5.82
nvidia-cusparse-cu12==12.5.10.65
nvidia-nccl-cu12==2.30.4
nvidia-nvjitlink-cu12==12.9.86
opt_einsum==3.4.0
optax==0.2.6
orbax-checkpoint==0.11.29
packaging==25.0
palettable==3.3.3
pandas==2.2.3
pillow==11.1.0
plotly==6.3.0
protobuf==6.32.1
psutil==7.2.2
Pygments==2.19.2
pymatgen==2025.4.19
pyparsing==3.2.5
python-dateutil==2.9.0.post0
pytz==2025.2
PyYAML==6.0.2
ray==2.49.1
referencing==0.36.2
requests==2.32.5
rich==14.2.0
rowan==1.3.2
rpds-py==0.27.0
ruamel.yaml==0.18.15
ruamel.yaml.clib==0.2.12
scikit-image==0.26.0
scikit-learn==1.9.0
scipy==1.15.1
seaborn==0.13.2
simplejson==3.20.1
six==1.17.0
spglib==2.5.0
sympy==1.14.0
tabulate==0.9.0
tensorstore==0.1.76
threadpoolctl==3.6.0
tidynamics @ git+https://github.com/pdebuyl-lab/tidynamics.git@b0c95e0b337ea1c9748bfebf1ac710182360ef53
tifffile==2026.3.3
toolz==1.0.0
tqdm==4.67.1
treescope==0.1.10
typing_extensions==4.15.0
tzdata==2025.2
uncertainties==3.2.3
urllib3==2.5.0
wadler_lindig==0.1.7
zipp==3.23.0
PIP_FREEZE_EOF

echo "== Installing $(grep -c . "$REQUIREMENTS_FILE") pinned packages into '$ENV_NAME' (this includes CUDA-12 jax wheels, ~2-3 GB download) =="
"$CONDA_BIN" run -n "$ENV_NAME" python -m pip install --upgrade pip
"$CONDA_BIN" run -n "$ENV_NAME" python -m pip install -r "$REQUIREMENTS_FILE"

echo
echo "== Verifying the install =="
"$CONDA_BIN" run -n "$ENV_NAME" python - <<'PYEOF'
import importlib
mods = ["jax", "ray", "MDAnalysis", "optax", "haiku", "flax", "skimage", "sklearn", "Bio", "psutil"]
for m in mods:
    importlib.import_module(m)
    print(f"  OK  {m}")
import jax
print(f"jax {jax.__version__}, devices: {jax.devices()}")
if not any(d.platform == "gpu" for d in jax.devices()):
    print("WARNING: jax did not detect a GPU device. Check the NVIDIA driver on this "
          "machine (CUDA 12 pip wheels need a reasonably recent driver, but do NOT "
          "need a matching system CUDA toolkit install).")
PYEOF

cat <<EOF

== Done ==
Environment '$ENV_NAME' created with the pinned package set from the source
jax-martini-gpu environment (2026-07-14 snapshot).

REMAINING MANUAL STEP -- GROMACS is not managed by this script (see header
comment for why). Before running 400FF_ap_tfi_optimization.sh on this
machine, either:
  (a) point it at an existing CUDA-capable GROMACS >= 2024 install
      (thread-MPI build) via GMX_PATH, or
  (b) build GROMACS from source: https://manual.gromacs.org/current/install-guide/

Once GROMACS is available, run (from the jax-martini repo root):
  GMX_PATH=/path/to/gmx bash 400FF_ap_tfi_optimization.sh
EOF
