#!/bin/bash
# Round 10 iteration 2, step 1: improve-site snapshots from training-generator instances (collect.py).
# 64 tasks x 6 runs = 384 instances (96 per stratum), keep 0.25 of improve sites -> about 150k snapshots.
# Submitted by scripts/fir/r10s/submit.sh (needs PIN, OUT).
#SBATCH --account=def-reiwalt1
#SBATCH --job-name=ar-r10s-collect
#SBATCH --array=0-63
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:45:00
set -euo pipefail
cd "$PIN"; source scripts/fir/env.sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python scripts/fir/r10s/collect.py --out "$OUT/snap" --task $SLURM_ARRAY_TASK_ID --runs 6 --keep 0.25
