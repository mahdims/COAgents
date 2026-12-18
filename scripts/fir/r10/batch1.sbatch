#!/bin/bash
# Round 10, batch 1 (docs/autoresearch/ideas/round10-review.md, "First Fir batch"): tracer on gdev2, T2 budgets
# (charged CPU 30/60 s), seeds 21 22, 10 arms (arms10.json), 4,000 runs on 62 pinned cores.
# Steps: decision-equivalence check (ITER_CAP 300, one instance per stratum; the job stops if it fails), the
# batch (resumable: finished runs are skipped, so resubmit the same script after a timeout), the analysis.
# Reads only gdev2's manifest and instance files; no holdout, no harness ledger, no idea budget.
#
#   cd <sparse pin of autoresearch/r10-batch1>; sbatch scripts/fir/r10/batch1.sbatch
#
#SBATCH --account=def-reiwalt1
#SBATCH --job-name=ar-r10-b1
#SBATCH --cpus-per-task=64
#SBATCH --mem=160G
#SBATCH --time=03:00:00
#SBATCH --output=%x_%j.out
set -euo pipefail
PIN=${PIN:-$SLURM_SUBMIT_DIR}
D=${D:-$SCRATCH/autoresearch-data}
SETDIR=$D/sets/gdev2
OUT=${OUT:-$D/diag/r10-b1}
cd "$PIN"
test -f scripts/fir/r10/trace10.py && test -f "$SETDIR/manifest.json"
source scripts/fir/env.sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p "$OUT"
git -C "$PIN" rev-parse HEAD > "$OUT/commit.txt"
if [ ! -f "$OUT/eq.ok" ]; then
  python scripts/fir/r10/eq10.py "$PIN" "$OUT/eq" --set "$SETDIR" --cap 300 --workers 40 | tee "$OUT/eq.txt"
  touch "$OUT/eq.ok"
fi
rc=0
python scripts/fir/r10/run10.py "$PIN" "$SETDIR" "$OUT/runs" scripts/fir/r10/arms10.json --seeds 21 22 --workers 62 --tier T2 >> "$OUT/run.log" 2>&1 || rc=$?
python scripts/fir/r10/analyze10.py "$OUT/runs" | tee "$OUT/analysis.txt"   # runs even after failed runs; it counts them
exit $rc
