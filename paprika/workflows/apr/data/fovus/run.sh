#!/usr/bin/env bash
set -euo pipefail

IMAGE="${IMAGE:-sunhwan/beren-paprika-remd:20261214-b9b8bf8}"
MPS_PER_GPU="${MPS_PER_GPU:-auto}"
LAST_JOB_TASK="${LAST_JOB_TASK:-}"
APR_RUN_ARGS="${APR_RUN_ARGS:-}"

# Fovus loads IMAGE from the docker-save tar named by imagePath in fovus_config.json
# (/fovus-storage/files/images/...), so no registry pull or docker login is needed here.

# Cloud-to-cloud continuation from a completed Fovus job (--last-job-id):
# restore previous outputs from /fovus-last-job/<task> once, without overwriting
# the newly staged config.yml / run.sh / inputs. The sentinel makes spot
# preemption retries idempotent so newer checkpoints are never clobbered.
if [[ -n "$LAST_JOB_TASK" ]] && [[ ! -f .fovus_last_job_restored ]]; then
    SRC="/fovus-last-job/${LAST_JOB_TASK}"
    if [[ ! -d "$SRC" ]]; then
        echo "ERROR: expected previous task outputs at $SRC" >&2
        ls -la /fovus-last-job 2>&1 || true
        exit 1
    fi
    echo "=== Restoring previous task state from $SRC ==="
    shopt -s nullglob
    for item in "$SRC"/*; do
        base="$(basename "$item")"
        case "$base" in
            config.yml|run.sh|fovus-*|.fovus*|*.sdf|*.mol2|*.frcmod)
                ;;
            *.pdb)
                if [[ "$base" == "complex_matched.pdb" ]] && [[ ! -e "$PWD/$base" ]]; then
                    cp -a "$item" "$PWD/"
                fi
                ;;
            *)
                cp -a "$item" "$PWD/"
                ;;
        esac
    done
    shopt -u nullglob
    touch .fovus_last_job_restored
fi

docker run --rm --gpus all \
    -v "$PWD":/run \
    --workdir=/run \
    -e MPS_PER_GPU="$MPS_PER_GPU" \
    -e APR_RUN_ARGS="$APR_RUN_ARGS" \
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
if [[ -n "${APR_RUN_ARGS:-}" ]]; then
    read -r -a _run_args <<< "$APR_RUN_ARGS"
    python -m paprika.workflows.apr.cli run --gpu "$GPUS" --mps-per-gpu "$MPS_PER_GPU" "${_run_args[@]}"
else
    python -m paprika.workflows.apr.cli run --gpu "$GPUS" --mps-per-gpu "$MPS_PER_GPU"
fi
python -m paprika.workflows.apr.cli analysis
echo quit | nvidia-cuda-mps-control || true
'
