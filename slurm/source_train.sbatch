#!/bin/bash
#SBATCH --job-name=dlp3-train
#SBATCH --account=torch_pr_1374_tandon_advanced
#SBATCH --partition=a100_tandon
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x_%j.out
# Usage: sbatch --export=ALL,ARMS=select,SEEDS=41,SMOKE=1 slurm/source_train.sbatch
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source "$SCRATCH/dlp3env/bin/activate"
export HF_HOME="$SCRATCH/hf_cache" HF_HUB_OFFLINE=1 PYTHONPATH="$PWD/src" TOKENIZERS_PARALLELISM=false
export SEEING_ADAPTERS="${SEEING_ADAPTERS:-$SCRATCH/dlp3-adapters}"
nvidia-smi --query-gpu=name,memory.total --format=csv
python torch_run.py source-train --arms "${ARMS:-agree,select}" --seeds "${SEEDS:-41}" ${SMOKE:+--smoke}
