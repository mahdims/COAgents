#!/bin/bash
# Fir: build the generated dev set gdev2 (200 instances, 50 per stratum) and run the
# never/bar confirmation as a harness --diagnostic run on it. Run on a login node:
#
#   export HARNESS_PIN=<sparse pin of main eed176e6>   # runs the harness; also the base and bar arms
#   export NEVER_PIN=<sparse pin of this branch>         # main + the moveNetwork option
#   export GEN_PATH=<checkout with training/vrp/instances.py>
#   bash scripts/fir/ar_gdev2.sh
#
# Steps: make (here, about a minute) -> HGS 60 s references (array job) -> finish + batch
# (afterok). Seeds 31000000 + stratum*100000 + k, k < 50: disjoint from gval1 (30000000
# base, k < 150), gdev1 (30500000 base, k < 6) and training (below 30000000).
# Writes only $D/sets/gdev2, $D/runs/<run id>, $D/diagnostics.jsonl and job logs; no
# holdout set is read and nothing goes to the ledger or any idea's retry count.
set -euo pipefail
: "${HARNESS_PIN:?}" "${NEVER_PIN:?}" "${GEN_PATH:?}"
HERE=$(cd "$(dirname "$0")" && pwd)
export D=${D:-$SCRATCH/autoresearch-data} SET=gdev2 HARNESS_PIN NEVER_PIN
mkdir -p "$D/jobs"
cd "$HARNESS_PIN"
source scripts/fir/env.sh
python -m autoresearch.harness.generated make --dir "$D/sets/$SET" --split dev \
    --per-stratum 50 --seed-base 31000000 --gen-path "$GEN_PATH"
R=$(sbatch --parsable --output="$D/jobs/%x_%A_%a.out" "$HERE/ar_gdev2_refs.sbatch")
J=$(sbatch --parsable --dependency=afterok:$R --output="$D/jobs/%x_%j.out" "$HERE/ar_gdev2_diag.sbatch")
echo "refs $R, diagnostic $J"
