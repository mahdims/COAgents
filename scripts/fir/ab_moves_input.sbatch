#!/bin/bash
# Same-seed quality A/B of the move network input as a Slurm array on H100 slices.
# Each array task runs its share of the (instance, seed, variant) jobs one after another,
# so both variants of a pair share the node and the timings stay comparable.
# Submit (primary test, 1000 instances x 2 seeds):
#   sbatch --array=0-39 scripts/fir/ab_moves_input.sbatch
# A/A repeat check (separate variants with ":" here, since --export splits on commas):
#   sbatch --array=0-3 --export=ALL,N=20,SEEDS=1,VARIANTS=stock:stock_rep,TAG=aa scripts/fir/ab_moves_input.sbatch
#SBATCH --account=def-reiwalt1
#SBATCH --job-name=coagents-ab
#SBATCH --gpus=nvidia_h100_80gb_hbm3_1g.10gb:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=03:00:00
#SBATCH --output=%x_%A_%a.out

set -euo pipefail
module load StdEnv/2023 python/3.11
source "${VENV:-$HOME/venvs/coagents}/bin/activate"

REPO="${REPO:-$HOME/COAgents}"
DATA="${DATA:-MVMoE_data}"
TYPE="${TYPE:-vrptw}"
N="${N:-1000}"
FIRST="${FIRST:-0}"
SEEDS="${SEEDS:-2}"
VARIANTS="${VARIANTS:-stock,active}"
VARIANTS="${VARIANTS//:/,}"
TAG="${TAG:-main}"
NTASKS="${SLURM_ARRAY_TASK_COUNT:-1}"
TASK="${SLURM_ARRAY_TASK_ID:-0}"
OUT_DIR="$HOME/scratch/COAgents/runs/ab_${TAG}_${SLURM_ARRAY_JOB_ID:-$SLURM_JOB_ID}"
mkdir -p "$OUT_DIR"

export OMP_NUM_THREADS=1
echo "host $(hostname) | task $TASK/$NTASKS | $DATA $FIRST+$N x $SEEDS seeds | $VARIANTS | commit $(git -C "$REPO" rev-parse --short HEAD)"
nvidia-smi --query-gpu=name --format=csv,noheader || true

cd "$REPO"
python scripts/profiling/ab_moves_input.py -d "./dataset/$DATA/" -t "$TYPE" --first "$FIRST" -n "$N" \
    --seeds "$SEEDS" --variants "$VARIANTS" --device cuda --threads 1 --procs 1 \
    --task "$TASK" --ntasks "$NTASKS" --out "$OUT_DIR/task_${TASK}.json"
