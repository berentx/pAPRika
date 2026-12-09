#!/usr/bin/env bash
set -euo pipefail

IMAGE="${IMAGE:-sunhwan/beren-paprika-remd:latest}"
MPS_PER_GPU="${MPS_PER_GPU:-auto}"

# Uncomment if pulling from a private registry on the Fovus node:
# docker login --username "$DOCKER_USER" --password "$DOCKER_PASS"

docker run --rm --gpus all \
    -v "$PWD":/run \
    --workdir=/run \
    -e MPS_PER_GPU="$MPS_PER_GPU" \
    "$IMAGE" \
    bash -euo pipefail -c '
[ -r /usr/local/bin/cuda-compat-env.sh ] && . /usr/local/bin/cuda-compat-env.sh
echo "=== Host / GPU info ==="
echo "CPUs: $(nproc)"
echo "LD_LIBRARY_PATH: ${LD_LIBRARY_PATH:-<unset>}"
nvidia-smi || true

if [[ -n "${CUDA_VISIBLE_DEVICES:-}" ]] \
   && [[ "${CUDA_VISIBLE_DEVICES,,}" != "all" ]] \
   && [[ "${CUDA_VISIBLE_DEVICES,,}" != "void" ]] \
   && [[ "${CUDA_VISIBLE_DEVICES,,}" != "nodevfiles" ]]; then
    IFS="," read -ra _devs <<< "$CUDA_VISIBLE_DEVICES"
    N_GPU=${#_devs[@]}
else
    N_GPU=$(nvidia-smi -L | grep -c "^GPU ")
fi

if [[ "${N_GPU:-0}" -lt 1 ]]; then
    echo "ERROR: no CUDA GPUs detected" >&2
    exit 1
fi

if [[ "$MPS_PER_GPU" == "auto" ]]; then
    MPS_PER_GPU=$(( $(nproc) / N_GPU )); (( MPS_PER_GPU > 30 )) && MPS_PER_GPU=30; (( MPS_PER_GPU < 1 )) && MPS_PER_GPU=1
    echo "=== MPS_PER_GPU derived: min($(nproc) / ${N_GPU}, 30) = ${MPS_PER_GPU}"
fi

GPUS=$(seq -s, 0 $((N_GPU - 1)))
echo "Using ${N_GPU} GPU(s): --gpu ${GPUS} --mps-per-gpu ${MPS_PER_GPU}"

export CUDA_MPS_PIPE_DIRECTORY=/tmp/nvidia-mps CUDA_MPS_LOG_DIRECTORY=/tmp/nvidia-mps-log
mkdir -p "$CUDA_MPS_PIPE_DIRECTORY" "$CUDA_MPS_LOG_DIRECTORY"
nvidia-cuda-mps-control -d && echo "=== MPS_DAEMON_STARTED"

python -m paprika.workflows.apr.cli init --gpu "$GPUS" --mps-per-gpu "$MPS_PER_GPU"
python -m paprika.workflows.apr.cli run  --gpu "$GPUS" --mps-per-gpu "$MPS_PER_GPU"
python -m paprika.workflows.apr.cli analysis
echo quit | nvidia-cuda-mps-control || true
'
