#!/bin/bash
# Build the COAgents Python environment on a Fir login node.
# Usage:  bash scripts/fir/setup_env.sh   (takes ~10 min; light enough for a login node)
# Versions follow requirements.txt: pyvrp 0.11.x and NumPy 2.x.
set -euo pipefail
VENV="${VENV:-$HOME/venvs/coagents}"

module load StdEnv/2023 python/3.11
mkdir -p "$(dirname "$VENV")" "$HOME/scratch/COAgents"
[ -d "$VENV" ] || virtualenv --no-download "$VENV"
source "$VENV/bin/activate"
pip install --no-index --upgrade pip

# Everything except pyvrp comes from the Alliance wheelhouse.
pip install --no-index "numpy>=2,<3" "torch==2.4.*" "networkx>=3.2" "pandas>=2.0" \
    "h5py>=3.10" "torch_geometric>=2.5" matplotlib

# pyvrp is not in the wheelhouse: pip builds it from the PyPI sdist.
pip install "pyvrp==0.11.3"

pip check
python -c "import numpy, torch, torch_geometric, pyvrp, networkx, pandas, h5py; print('numpy', numpy.__version__, 'env OK')"
