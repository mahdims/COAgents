#!/bin/bash
# Round 10 iteration 2 chain on Fir: collect (array) -> train -> gates, each afterok. Run from the pin root:
#   bash scripts/fir/r10s/submit.sh            (OUT defaults to $SCRATCH/autoresearch-data/r10-student)
set -euo pipefail
export PIN=${PIN:-$(pwd)} OUT=${OUT:-$SCRATCH/autoresearch-data/r10-student}
test -f "$PIN/scripts/fir/r10s/collect.py"
mkdir -p "$OUT/logs"; git -C "$PIN" rev-parse HEAD > "$OUT/commit.txt"
C=$(sbatch --parsable --output="$OUT/logs/%x_%A_%a.out" "$PIN/scripts/fir/r10s/collect.sbatch")
T=$(sbatch --parsable --dependency=afterok:$C --output="$OUT/logs/%x_%j.out" "$PIN/scripts/fir/r10s/train.sbatch")
G=$(sbatch --parsable --dependency=afterok:$T --output="$OUT/logs/%x_%j.out" "$PIN/scripts/fir/r10s/gates.sbatch")
echo "collect $C, train $T, gates $G; outputs in $OUT"
