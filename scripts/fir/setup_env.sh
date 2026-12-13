#!/bin/bash
# Build the COAgents Python environment on a Fir login node.
# Usage:  bash scripts/fir/setup_env.sh   (takes ~10 min; light enough for a login node)
# Versions follow requirements.txt: pyvrp 0.11.x and NumPy >=2.0,<2.3.
set -euo pipefail
VENV="${VENV:-$HOME/venvs/coagents}"

module load StdEnv/2023 python/3.11
mkdir -p "$(dirname "$VENV")" "$HOME/scratch/COAgents"
[ -d "$VENV" ] || virtualenv --no-download "$VENV"
source "$VENV/bin/activate"
pip install --no-index --upgrade pip

# Everything except pyvrp comes from the Alliance wheelhouse.
# NumPy 2.2.2 is the newest wheel inside the <2.3 range for Python 3.11.
pip install --no-index "numpy==2.2.2" "torch==2.4.*" "networkx>=3.2" "pandas>=2.0" \
    "h5py>=3.10" "torch_geometric>=2.5" matplotlib

# pyvrp is not in the wheelhouse: pip builds it from the PyPI sdist.
pip install "pyvrp==0.11.3" "numpy==2.2.2"

pip check
python -c "import numpy, torch, torch_geometric, pyvrp, networkx, pandas, h5py; print('numpy', numpy.__version__, 'env OK')"
