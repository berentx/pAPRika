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

GPUS=${GPUS:-0,1}

# Production length per phase comes from ns_attach / ns_pull / ns_release in
# config.yml; add --ns N to `run` to override it for every selected window.
# Every stage exits non-zero if any tag/window fails, so the job stops there.
python -m paprika.workflows.apr.cli init --gpu "$GPUS"
python -m paprika.workflows.apr.cli run --gpu "$GPUS"
python -m paprika.workflows.apr.cli analysis
