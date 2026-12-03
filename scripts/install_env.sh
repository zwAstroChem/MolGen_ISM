#!/usr/bin/env bash
# Create a clean, exact reproduction environment and verify the versions.
#
# Usage:
#   bash scripts/install_env.sh /path/to/molecule_gen_env
#
# This script is intentionally pip-first: the source environment.yml used
# conda only for Python 3.8.20 and installed everything else with exact pip
# versions. It avoids conda solver differences for matplotlib/CUDA packages.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PREFIX="${1:-$HOME/.conda/envs/molecule_gen}"
PY="$PREFIX/bin/python"

command -v conda >/dev/null 2>&1 || {
  echo "conda not found; install Miniconda/Anaconda first" >&2
  exit 1
}

# Avoid permission failures when conda is installed system-wide but the
# current user cannot write its package cache.
export CONDA_PKGS_DIRS="${CONDA_PKGS_DIRS:-$HOME/.conda/pkgs}"
export CONDA_ENVS_DIRS="${CONDA_ENVS_DIRS:-$HOME/.conda/envs}"

if [ ! -x "$PY" ]; then
  conda create -p "$PREFIX" -c conda-forge python=3.8.20 pip -y
fi

"$PY" -m pip install --upgrade pip
"$PY" -m pip install -r "$HERE/requirements.txt"

"$PY" - <<'PY'
import importlib.metadata as meta
import sys
import numpy
import torch
import rdkit
from rdkit import Chem, DataStructs

print("python", sys.version.split()[0])
print("numpy", numpy.__version__)
print("torch", torch.__version__)
print("torch.cuda", torch.version.cuda)
print("torch.cuda.is_available", torch.cuda.is_available())
print("rdkit", rdkit.__version__)
print("selfies", meta.version("selfies"))

assert sys.version_info[:2] == (3, 8), "Python must be 3.8.x"
assert numpy.__version__ == "1.24.4", "NumPy must be 1.24.4"
assert torch.__version__.startswith("2.0.1"), "torch must be 2.0.1"
assert torch.version.cuda == "11.8", "torch must be built for CUDA 11.8"
assert rdkit.__version__ == "2021.09.5", "RDKit must be 2021.09.5"
assert meta.version("selfies") == "2.2.0", "selfies must be 2.2.0"
print("environment verification: OK")
PY
