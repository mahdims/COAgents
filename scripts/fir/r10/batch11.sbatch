#!/bin/bash
# Round 11, batch 1 (card 0021, jumps and landings): trace11 on gdev2, T2 budgets
# (charged CPU 30/60 s), seeds 25 26, 8 arms (arms11.json), 3,200 runs on 62 pinned cores; tracer and solver from PIN_SOLVER (main c187594b).
# Steps: decision-equivalence check (ITER_CAP 300, one instance per stratum; the job stops if it fails), the
# batch (resumable: finished runs are skipped, so resubmit the same script after a timeout), the analysis.
# Reads only gdev2's manifest and instance files; no holdout, no harness ledger, no idea budget.
#
#   cd <sparse pin of autoresearch/r11-batch1>; sbatch --export=ALL,PIN_SOLVER=<sparse pin of main c187594b> scripts/fir/r10/batch11.sbatch
# The scripts run from this branch; the solver they wrap is PIN_SOLVER. min4-free runs about 2.5-4x its charged CPU;
# run10.py kills any run after 10x its budget + 300 s.
#
#SBATCH --account=def-reiwalt1
#SBATCH --job-name=ar-r11-b1
#SBATCH --cpus-per-task=64
#SBATCH --mem=160G
#SBATCH --time=03:00:00
#SBATCH --output=%x_%j.out
set -euo pipefail
PIN=${PIN:-$SLURM_SUBMIT_DIR}
D=${D:-$SCRATCH/autoresearch-data}
SETDIR=$D/sets/gdev2
OUT=${OUT:-$D/diag/r11-b1}
: "${PIN_SOLVER:?set PIN_SOLVER to the main c187594b pin}"
git -C "$PIN_SOLVER" rev-parse HEAD | grep -q ^c187594b || { echo "PIN_SOLVER is not main c187594b"; exit 1; }
cd "$PIN"
test -f scripts/fir/r10/trace11.py && test -f "$SETDIR/manifest.json"
source scripts/fir/env.sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p "$OUT"
{ git -C "$PIN" rev-parse HEAD; git -C "$PIN_SOLVER" rev-parse HEAD; } > "$OUT/commit.txt"
if [ ! -f "$OUT/eq.ok" ]; then
  python scripts/fir/r10/eq10.py "$PIN_SOLVER" "$OUT/eq" --set "$SETDIR" --cap 300 --workers 40 | tee "$OUT/eq.txt"
  touch "$OUT/eq.ok"
fi
rc=0
python scripts/fir/r10/run10.py "$PIN_SOLVER" "$SETDIR" "$OUT/runs" scripts/fir/r10/arms11.json --seeds 25 26 --workers 62 --tier T2 >> "$OUT/run.log" 2>&1 || rc=$?
python scripts/fir/r10/analyze11.py "$OUT/runs" | tee "$OUT/analysis.txt"   # runs even after failed runs; it counts them
exit $rc
