#!/bin/bash
# Small end-to-end test of RunHH.py on Fir: one 50-customer VRPTW instance,
# both learned models on a GPU slice. Takes about 1 minute (16 s solve).
# Submit from anywhere:  sbatch scripts/fir/test_runhh.sbatch
# Override the instance: sbatch --export=ALL,DATA=MVMoE_data_50,INST=instance_3 scripts/fir/test_runhh.sbatch
#SBATCH --account=def-reiwalt1
#SBATCH --job-name=coagents-test
#SBATCH --gpus=nvidia_h100_80gb_hbm3_1g.10gb:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G                 # peak RSS 1.4 GB in the test runs
#SBATCH --time=00:15:00
#SBATCH --output=%x_%j.out

set -euo pipefail
module load StdEnv/2023 python/3.11
source "$HOME/venvs/coagents/bin/activate"

REPO="${REPO:-$HOME/COAgents}"
DATA="${DATA:-MVMoE_data_50}"
INST="${INST:-instance_0}"
RUN_DIR="$HOME/scratch/COAgents/runs/test_${SLURM_JOB_ID}"
mkdir -p "$RUN_DIR"
cd "$RUN_DIR"

export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
echo "host $(hostname) | job $SLURM_JOB_ID | $DATA/$INST | commit $(git -C "$REPO" rev-parse --short HEAD)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
python -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available())"

/usr/bin/time -v python "$REPO/RunHH.py" -d "$REPO/dataset/$DATA/" -i "$INST" -t vrptw -g 0 2>&1 | tee run.log
