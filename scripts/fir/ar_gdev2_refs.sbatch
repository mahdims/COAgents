#!/bin/bash
# HGS 60 s references for gdev2; submitted by scripts/fir/ar_gdev2.sh (needs D, SET, HARNESS_PIN).
#SBATCH --account=def-reiwalt1
#SBATCH --job-name=ar-gdev2-refs
#SBATCH --array=0-39
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:30:00
set -euo pipefail
cd "$HARNESS_PIN"
source scripts/fir/env.sh
export OMP_NUM_THREADS=1
python -m autoresearch.harness.generated ref --dir "$D/sets/$SET" --task $SLURM_ARRAY_TASK_ID --ntasks 40 --seconds 60
