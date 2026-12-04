#!/bin/bash
# Example: full APR workflow for one project on one GPU node.
# Submit from the project directory containing config.yml
# (create it with: python -m paprika.workflows.apr.cli config --host H --guest G --complex C).
#SBATCH --nodes 1
#SBATCH --ntasks 1
#SBATCH --gpus 2
#SBATCH --job-name apr

set -euo pipefail
source ~/miniconda3/etc/profile.d/conda.sh
conda activate beren

NS=${NS:-10}
GPUS=${GPUS:-0,1}

# Every stage exits non-zero if any tag/window fails, so the job stops there.
python -m paprika.workflows.apr.cli init --gpu "$GPUS"
python -m paprika.workflows.apr.cli run --ns "$NS" --gpu "$GPUS"
python -m paprika.workflows.apr.cli analysis
