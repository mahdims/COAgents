# Activate the COAgents environment on Fir (Alliance Canada).
# Usage:  source scripts/fir/env.sh      (from the repo root on Fir)
module load StdEnv/2023 python/3.11
source "$HOME/venvs/coagents/bin/activate"
export COAGENTS_HOME="$HOME/COAgents"
export COAGENTS_SCRATCH="$HOME/scratch/COAgents"
