#!/bin/bash
# Jump-side confirmation (docs/ideas/binpacking-gate.md, amendment 2026-12-22).
# One task per instance: 10 cells x 40 indices (82-101, 122-141) = 400 tasks, all arms
# of an instance in one task on one core. Output: $OUT/<cls>x<n>_<index>.jsonl
#SBATCH --account=def-reiwalt1_cpu
#SBATCH --job-name=bpp-confirm
#SBATCH --array=0-399
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --time=00:40:00
#SBATCH --output=logs/%x_%A_%a.out
set -euo pipefail
module load StdEnv/2023 python/3.11
source ~/venvs/coagents/bin/activate
export OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1
OUT=${OUT:?set OUT to the result folder}
CELLS=(3x200 3x500 5x200 5x500 7x200 7x500 8x200 8x500 10x200 10x500)
IDX=($(seq 82 101) $(seq 122 141))
T=$SLURM_ARRAY_TASK_ID
CELL=${CELLS[$((T % 10))]} ; I=${IDX[$((T / 10))]}
F=$OUT/${CELL}_${I}.jsonl
COMMON="--cells $CELL --first $I --count 1 --bounded 6,7 --workers 1 --out $F"
# Floor, two seeds, to 80 s (A/A and the curve for G4)
python scripts/binpacking/gate.py run $COMMON --arms sweep --seeds 0 1 --budgets 10 20 40 80
# Landing arms, seed 0, to 40 s
python scripts/binpacking/gate.py run $COMMON --arms land-first land-oracle land-net@2 land-net@6 land-net@18 land-net@54 --seeds 0 --budgets 10 20 40
