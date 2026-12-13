#!/bin/bash
# Paired search evaluation on one CPU core per array task (scripts/training/eval_search.py).
# Each task solves COUNT instances starting at TASK_ID * COUNT for one arm.
# Submit: sbatch --array=0-9 --export=ALL,ARM=released,MOVES=released,JUMP=released,OUT=$HOME/scratch/COAgents/runs/ab scripts/fir/eval_search.sbatch
#SBATCH --account=def-reiwalt1
#SBATCH --job-name=coagents-evalsearch
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=03:00:00
#SBATCH --output=%x_%A_%a.out
set -euo pipefail
module load StdEnv/2023 python/3.11
source "${VENV:-$HOME/venvs/coagents}/bin/activate"
cd "${REPO:-$SLURM_SUBMIT_DIR}"
export OMP_NUM_THREADS=1
COUNT=${COUNT:-20}
mkdir -p "$OUT"
python scripts/training/eval_search.py -d "${DATA:-dataset/MVMoE_data}" -t "${PROBLEM:-vrptw}" --moves "$MOVES" --jump "$JUMP" \
    --start $((SLURM_ARRAY_TASK_ID * COUNT)) --count "$COUNT" --iters "${ITERS:-200}" --seed "${SEED:-0}" \
    --device cpu --threads 1 --out "$OUT/${ARM}_${SLURM_ARRAY_TASK_ID}.jsonl"
