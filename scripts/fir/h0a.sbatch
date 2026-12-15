#!/bin/bash
# Stage-0 check H0(a): one arm of scripts/training/h0a.py per array task, one CPU core each.
# Task t solves COUNT items starting at START + t * COUNT * STRIDE, every STRIDE-th item.
# Submit: sbatch --array=0-59 --export=ALL,ARM=random_best,SET=$HOME/scratch/autoresearch-data/sets/gval1,OUT=$HOME/scratch/COAgents/runs/h0a scripts/fir/h0a.sbatch
#SBATCH --account=def-reiwalt1
#SBATCH --job-name=coagents-h0a
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=03:00:00
#SBATCH --output=%x_%A_%a.out
set -euo pipefail
module load StdEnv/2023 python/3.11
source "${VENV:-$HOME/venvs/coagents}/bin/activate"
cd "${REPO:-$SLURM_SUBMIT_DIR}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
COUNT=${COUNT:-10}
STRIDE=${STRIDE:-1}
mkdir -p "$OUT"
python scripts/training/h0a.py --set "$SET" --arm "$ARM" --stride "$STRIDE" --count "$COUNT" \
    --start $(( ${START:-0} + SLURM_ARRAY_TASK_ID * COUNT * STRIDE )) --candidates "${CANDIDATES:-4}" \
    --charge-ms "${CHARGE_MS:-0}" --top-k "${TOPK:-1}" --moves "${MOVES:-released}" \
    --out "$OUT/${ARM}${TAG:-}_${SLURM_ARRAY_TASK_ID}.jsonl"
