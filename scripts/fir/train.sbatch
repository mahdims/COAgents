#!/bin/bash
# Train or fine-tune one model on one H100 (training/train.py); ARGS holds the train.py arguments.
# For label checks use ENTRY=eval_labels. Pass --workers in ARGS for train.py.
# Submit: sbatch --export=ALL,ARGS="--model moves --problem vrptw --corpus ... --run-dir ... --budget-minutes 60" scripts/fir/train.sbatch
#SBATCH --account=def-reiwalt1
#SBATCH --job-name=coagents-train
#SBATCH --gpus=h100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=%x_%j.out
set -euo pipefail
module load StdEnv/2023 python/3.11
source "${VENV:-$HOME/venvs/coagents}/bin/activate"
cd "${REPO:-$SLURM_SUBMIT_DIR}"
echo "host $(hostname) | job $SLURM_JOB_ID | commit $(git rev-parse --short HEAD)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
python -m training.${ENTRY:-train} $ARGS
