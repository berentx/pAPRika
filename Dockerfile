FROM mambaorg/micromamba:2-cuda12.9.1-ubuntu24.04

USER root

RUN apt-get update && \
    apt-get install -y --no-install-recommends \
      git \
      libxrender1 \
      libxext6 \
      ca-certificates && \
    rm -rf /var/lib/apt/lists/*

ARG MAMBA_DOCKERFILE_ACTIVATE=1

# Install conda dependencies first so source edits reuse this layer
COPY devtools/conda-envs/apr_env.yaml /tmp/apr_env.yaml
RUN micromamba install -y -n base -f /tmp/apr_env.yaml && \
    micromamba clean --all --yes && \
    rm -f /tmp/apr_env.yaml

# Optional NVIDIA cuPotential OpenMM plugin (engine: cupotential)
ARG INSTALL_CUPOTENTIAL=1
RUN if [ "$INSTALL_CUPOTENTIAL" = "1" ]; then \
      pip install --no-cache-dir nv-openmm-plugin; \
    fi

# nv-openmm-plugin 0.3.5 links against CUDA 13.4; install cuda-compat-13-4 so
# data-center cloud GPUs (e.g. Fovus) with older drivers (R535–R610) work too.
RUN if [ "$INSTALL_CUPOTENTIAL" = "1" ]; then \
      apt-get update && \
      apt-get install -y --no-install-recommends cuda-compat-13-4 && \
      rm -rf /var/lib/apt/lists/*; \
    fi

# Helper + entrypoint wrapper: prepend /usr/local/cuda-13.4/compat only when
# the host CUDA driver is older than 13.4 (avoids breaking GeForce or newer
# drivers). Source /usr/local/bin/cuda-compat-env.sh manually under Singularity.
RUN cat <<'EOF' > /usr/local/bin/cuda-compat-env.sh
if [ -r /usr/local/cuda-13.4/compat/libcuda.so.1 ]; then
  case ":${LD_LIBRARY_PATH:-}:" in
    *":/usr/local/cuda-13.4/compat:"*) ;;
    *)
      _cuda_ver=$(/opt/conda/bin/python -c '
import ctypes
try:
    lib = ctypes.CDLL("libcuda.so.1")
    v = ctypes.c_int(0)
    print(v.value if lib.cuDriverGetVersion(ctypes.byref(v)) == 0 else 0)
except Exception:
    print(0)
' 2>/dev/null || echo 0)
      if [ "${_cuda_ver:-0}" -gt 0 ] && [ "${_cuda_ver}" -lt 13040 ]; then
        export LD_LIBRARY_PATH="/usr/local/cuda-13.4/compat${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
      fi
      unset _cuda_ver
      ;;
  esac
fi
EOF
RUN cat <<'EOF' > /usr/local/bin/paprika-entrypoint.sh
#!/usr/bin/env bash
set -ef -o pipefail
. /usr/local/bin/cuda-compat-env.sh
exec /usr/local/bin/_entrypoint.sh "$@"
EOF
RUN chmod +x /usr/local/bin/paprika-entrypoint.sh /usr/local/bin/cuda-compat-env.sh
ENTRYPOINT ["/usr/local/bin/paprika-entrypoint.sh"]

# Ensure conda + AmberTools work under Singularity/Apptainer on Fovus
# (singularity exec does not run Docker's ENTRYPOINT / activate.d scripts)
ENV PATH="/opt/conda/bin:${PATH}" \
    CONDA_PREFIX="/opt/conda" \
    AMBERHOME="/opt/conda" \
    PERL5LIB="/opt/conda/lib/perl/mm_pbsa"

WORKDIR /pAPRika
COPY . /pAPRika

RUN pip install --no-cache-dir --no-deps --no-build-isolation . && \
    chmod -R a+rX /pAPRika
