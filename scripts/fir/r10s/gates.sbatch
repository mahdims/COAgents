#!/bin/bash
# Round 10 iteration 2, step 3: the two student gates (gates.py) on held-out generator instances, one pinned
# core per run: median CPU per student decision <= 3 ms, improve-rate recovery >= 0.5.
#SBATCH --account=def-reiwalt1
#SBATCH --job-name=ar-r10s-gates
#SBATCH --cpus-per-task=64
#SBATCH --mem=96G
#SBATCH --time=00:40:00
set -euo pipefail
cd "$PIN"; source scripts/fir/env.sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python scripts/fir/r10s/gates.py --student "$OUT/student.npz" --out "$OUT/gates" --per-stratum 15 --workers 60 | tee "$OUT/gates.txt"
