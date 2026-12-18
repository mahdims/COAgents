#!/bin/bash
# never/bar confirmation on gdev2: harness --diagnostic run, tier T2 (30/60 s, 2 seeds; T3fir
# takes holdout sets only), wall mode, 62 pinned workers. Submitted by scripts/fir/ar_gdev2.sh
# (needs D, SET, HARNESS_PIN, NEVER_PIN). Each arm is paired against base, and bar - never is
# printed pooled; the per-problem never vs bar split comes from $D/runs/<run id>/runs.jsonl.
#SBATCH --account=def-reiwalt1
#SBATCH --job-name=ar-gdev2-diag
#SBATCH --cpus-per-task=64
#SBATCH --mem=160G
#SBATCH --time=01:30:00
set -euo pipefail
case "$SET" in gdev*) ;; *) echo "refusing set $SET"; exit 1 ;; esac
cd "$HARNESS_PIN"
source scripts/fir/env.sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m autoresearch.harness.generated finish --dir "$D/sets/$SET"
python -m autoresearch.harness.batch --root "$D" --set "$SET" --tier T2 --diagnostic --mode wall --workers 62 \
  --arm "base=coagents:$HARNESS_PIN" \
  --arm "never=coagents:$NEVER_PIN?moveNetwork=false" \
  --arm "bar=coagents:$HARNESS_PIN?descendRootSweeps=3,descendRootNoNetwork=true"
