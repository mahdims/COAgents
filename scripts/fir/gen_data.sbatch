#!/bin/bash
# Training corpus generation, one shard per array task (training/gen_data.py).
# Submit: sbatch --array=0-14 --export=ALL,OUT=$HOME/scratch/COAgents/corpus/vrptw100_train,SEED_BASE=10000000 scripts/fir/gen_data.sbatch
#SBATCH --account=def-reiwalt1
#SBATCH --job-name=coagents-gendata
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=02:00:00
#SBATCH --output=%x_%A_%a.out
set -euo pipefail
module load StdEnv/2023 python/3.11
source "${VENV:-$HOME/venvs/coagents}/bin/activate"
REPO="${REPO:-$SLURM_SUBMIT_DIR}"
cd "$REPO"
export OMP_NUM_THREADS=1
SHARD=$SLURM_ARRAY_TASK_ID
F="$OUT/shard_$(printf %05d "$SHARD").h5"
[ -f "$F" ] && { echo "exists: $F"; exit 0; }
python -m training.gen_data --problem "${PROBLEM:-vrptw}" --n "${N:-100}" --out "$OUT" --shard "$SHARD" \
    --per-shard "${PER_SHARD:-20}" --seed-base "$SEED_BASE" --hgs-seconds "${HGS:-30}" ${EXTRA:-}
