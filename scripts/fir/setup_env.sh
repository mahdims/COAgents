#!/bin/bash
# Build the COAgents Python environment on a Fir login node.
# Usage:  bash scripts/fir/setup_env.sh   (takes ~10 min; light enough for a login node)
set -euo pipefail
VENV="${VENV:-$HOME/venvs/coagents}"

module load StdEnv/2023 gcc/13.3 python/3.11
mkdir -p "$(dirname "$VENV")" "$HOME/scratch/COAgents"
[ -d "$VENV" ] || virtualenv --no-download "$VENV"
source "$VENV/bin/activate"
pip install --no-index --upgrade pip

# Everything except pyvrp comes from the Alliance wheelhouse.
pip install --no-index "torch==2.4.*" "numpy>=1.26" "networkx>=3.2" "pandas>=2.0" \
    "h5py>=3.10" "torch_geometric>=2.5" matplotlib

# pyvrp is not in the wheelhouse: built from the PyPI sdist.
# Pinned to 0.10.1: pyvrp 0.14 removed Exchange10..33 used in heuristics/VRPSolution.py.
pip install "pyvrp==0.10.1"

pip check
python -c "import torch, torch_geometric, pyvrp, networkx, pandas, h5py; print('env OK')"
