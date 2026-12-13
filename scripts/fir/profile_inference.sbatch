#!/bin/bash
# Per-stage inference profile on one GPU (see scripts/profiling/profile_inference.py).
# Submit:   sbatch scripts/fir/profile_inference.sbatch
# Override: sbatch --export=ALL,DATA=MVMoE_data_50,N=10,EXTRA="--no-bks" scripts/fir/profile_inference.sbatch
#SBATCH --account=def-reiwalt1_gpu
#SBATCH --job-name=coagents-profile
#SBATCH --gpus=h100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=%x_%j.out

set -euo pipefail
module load StdEnv/2023 python/3.11
source "${VENV:-$HOME/venvs/coagents}/bin/activate"

REPO="${REPO:-$HOME/COAgents}"
DATA="${DATA:-MVMoE_data}"
TYPE="${TYPE:-vrptw}"
N="${N:-5}"
EXTRA="${EXTRA:-}"
OUT_DIR="$HOME/scratch/COAgents/runs/profile_${SLURM_JOB_ID}"
mkdir -p "$OUT_DIR"

export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
echo "host $(hostname) | job $SLURM_JOB_ID | $DATA x $N | commit $(git -C "$REPO" rev-parse --short HEAD)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true

cd "$REPO"
python scripts/profiling/profile_inference.py -d "./dataset/$DATA/" -t "$TYPE" -n "$N" \
    --device cuda --threads "$SLURM_CPUS_PER_TASK" --out "$OUT_DIR/profile_gpu.json" $EXTRA
# same instances on the CPU cores of the node, for a like-for-like split
python scripts/profiling/profile_inference.py -d "./dataset/$DATA/" -t "$TYPE" -n "$N" \
    --device cpu --threads "$SLURM_CPUS_PER_TASK" --out "$OUT_DIR/profile_cpu.json" $EXTRA
