#!/bin/bash
# Round 10 batch 2: closed-loop student on gdev2, T2 (charged CPU 30/60 s), seeds 23 24, 6 arms (arms10b.json),
# 2,400 runs on 62 pinned cores, fully charged. Lines registered in analyze10b.py. Resumable: resubmit after a timeout.
#
#   cd <sparse pin of autoresearch/r10-batch2>; sbatch scripts/fir/r10/batch2.sbatch
#
#SBATCH --account=def-reiwalt1
#SBATCH --job-name=ar-r10-b2
#SBATCH --cpus-per-task=64
#SBATCH --mem=160G
#SBATCH --time=02:00:00
#SBATCH --output=%x_%j.out
set -euo pipefail
PIN=${PIN:-$SLURM_SUBMIT_DIR}
D=${D:-$SCRATCH/autoresearch-data}
SETDIR=$D/sets/gdev2
OUT=${OUT:-$D/diag/r10-b2}
STUDENT=${STUDENT:-$D/r10-student/student.npz}
cd "$PIN"
test -f scripts/fir/r10/trace10.py && test -f "$SETDIR/manifest.json" && test -f "$STUDENT"
source scripts/fir/env.sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p "$OUT"
git -C "$PIN" rev-parse HEAD > "$OUT/commit.txt"; sha256sum "$STUDENT" > "$OUT/student.sha256"
sed "s|STUDENT_NPZ|$STUDENT|" scripts/fir/r10/arms10b.json > "$OUT/arms.json"
rc=0
python scripts/fir/r10/run10.py "$PIN" "$SETDIR" "$OUT/runs" "$OUT/arms.json" --seeds 23 24 --workers 62 --tier T2 >> "$OUT/run.log" 2>&1 || rc=$?
python scripts/fir/r10/analyze10b.py "$OUT/runs" | tee "$OUT/analysis.txt"
exit $rc
