#!/bin/bash
# Round 10 iteration 2, step 2: train the student (train_student.py) on CPU; the model is about 20k parameters.
#SBATCH --account=def-reiwalt1
#SBATCH --job-name=ar-r10s-train
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=01:00:00
set -euo pipefail
cd "$PIN"; source scripts/fir/env.sh
ls "$OUT"/snap/snap_*.npz | wc -l
python scripts/fir/r10s/train_student.py --data "$OUT/snap" --out "$OUT/student.npz" --epochs 12 --threads 16 | tee "$OUT/train.txt"
