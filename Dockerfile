# syntax=docker/dockerfile:1.7
#
# Deployment image for the DeepSeek-V4.1-Flash Hopper SM90a optimization stack.
# Self-contained: vllm/vllm-openai:v0.35.0 (CUDA 13.2 + Python 3.14 + nvcc)
# + the 29-file vLLM Python overlay baked into site-packages
# + all 24 SM90a CUDA extensions pre-compiled into /opt/ds-v41-opt/kernels/build.
#
# The build needs NO GPU: nvcc cross-compiles sm_90a on CPU runners and the
# `-lcuda` extensions are linked/loaded against the CUDA driver stub library.
#
# Build:
#   docker build -t dsv41-flash-h200:local .
#   docker build -t dsv41-flash-h200:local --build-arg HOPPER_BUILD_JOBS=8 .
#
# Run (4x H200 SXM, TP=4):
#   docker run -d --name ds-v41-flash \
#     --gpus '"device=0,1,2,3"' --ipc=host --ulimit memlock=-1 \
#     -p 8010:8000 \
#     -v ~/.cache/huggingface:/root/.cache/huggingface \
#     -v ~/.cache/vllm:/root/.cache/vllm \
#     -v ~/.triton:/root/.triton \
#     -v ~/.tilelang:/root/.tilelang \
#     -e VLLM_API_KEY="sk-your-secret-key" \
#     dsv41-flash-h200:local
#
# Run (8x H200 SXM, TP=8): same command with
#   --gpus '"device=0,1,2,3,4,5,6,7"' -e TP_SIZE=8
#
# See scripts/docker-entrypoint.sh for all supported env vars (MODEL_ID,
# SERVED_MODEL_NAME, TP_SIZE, NUM_SPEC, DRAFT_HEAD_QUANT, MAX_NUM_SEQS,
# HF_HUB_OFFLINE, HOPPER_* toggles, DEEPSEEK_SEARCH_*, ...).

ARG VLLM_IMAGE=vllm/vllm-openai:v0.35.0
FROM ${VLLM_IMAGE}

# Parallel nvcc jobs used while compiling the 24 CUDA extensions.
ARG HOPPER_BUILD_JOBS=4

SHELL ["/bin/bash", "-o", "pipefail", "-c"]

ENV HOPPER_KERNEL_BUILD_DIR=/opt/ds-v41-opt/kernels/build \
    VLLM_USE_RUST_FRONTEND=0 \
    VLLM_KEEP_PAGE_CACHE=1 \
    VLLM_ENGINE_READY_TIMEOUT_S=3600

# ---------------------------------------------------------------------------
# 1. Build the 24 SM90a CUDA extensions.
#    Kept in its own layer and before the overlay so overlay changes do not
#    invalidate the (expensive) compile cache.
# ---------------------------------------------------------------------------
COPY kernels/build_exts.py /opt/ds-v41-opt/kernels/build_exts.py
COPY kernels/hopper_*.cu /opt/ds-v41-opt/kernels/
COPY kernels/draft3l /opt/ds-v41-opt/kernels/draft3l

RUN <<'BUILD_EOF'
set -euo pipefail

# Extensions that pass -lcuda (indexer/prefill) need libcuda.so at link time
# and libcuda.so.1 at import time. On GPU-less builders there is no driver
# library, so install NVIDIA's driver stub and expose it only for this RUN.
if [ ! -e /usr/local/cuda/lib64/stubs/libcuda.so ]; then
    CUDA_VER_DASH="$(nvcc --version | sed -n 's/.*release \([0-9]*\.[0-9]*\).*/\1/p' | head -n1 | tr '.' '-')"
    apt-get update
    apt-get install -y --no-install-recommends "cuda-driver-dev-${CUDA_VER_DASH}"
    rm -rf /var/lib/apt/lists/*
fi

STUB_DIR="$(mktemp -d)"
ln -sf /usr/local/cuda/lib64/stubs/libcuda.so "${STUB_DIR}/libcuda.so.1"
export LIBRARY_PATH="/usr/local/cuda/lib64/stubs:${LIBRARY_PATH:-}"
export LD_LIBRARY_PATH="${STUB_DIR}:${LD_LIBRARY_PATH:-}"
export MAX_JOBS=1

# build_exts.py hardcodes ThreadPoolExecutor(max_workers=8). Cap the worker
# count from the outside (without modifying repo sources) so small CI runners
# do not go OOM while compiling the 24 kernels.
python3 - "${HOPPER_BUILD_JOBS}" <<'PY'
import concurrent.futures
import runpy
import sys
from concurrent.futures import ThreadPoolExecutor as _RealTPE

limit = max(1, int(sys.argv[1]))


class _LimitedThreadPoolExecutor(_RealTPE):
    def __init__(self, max_workers=None, *args, **kwargs):
        if max_workers is None or max_workers > limit:
            max_workers = limit
        super().__init__(max_workers=max_workers, *args, **kwargs)


concurrent.futures.ThreadPoolExecutor = _LimitedThreadPoolExecutor
runpy.run_path(
    "/opt/ds-v41-opt/kernels/build_exts.py", run_name="__main__"
)
PY

rm -rf "${STUB_DIR}" /opt/ds-v41-opt/kernels/build/_obj
BUILD_EOF

# ---------------------------------------------------------------------------
# 2. Apply the 29-file vLLM v0.35.0 Python overlay into site-packages.
# ---------------------------------------------------------------------------
COPY overlay/vllm /opt/ds-v41-opt/overlay/vllm

RUN set -euo pipefail; \
    VLLM_DIR="$(python3 -c 'import importlib.util; print(importlib.util.find_spec("vllm").submodule_search_locations[0])')"; \
    if [ ! -d "${VLLM_DIR}/models/deepseek_v41" ]; then \
        echo "ERROR: ${VLLM_DIR} does not look like a vLLM v0.35.0 installation with deepseek_v41." >&2; \
        exit 1; \
    fi; \
    cp -a /opt/ds-v41-opt/overlay/vllm/. "${VLLM_DIR}/"; \
    find "${VLLM_DIR}" -name '__pycache__' -type d -prune -exec rm -rf {} +; \
    rm -rf /opt/ds-v41-opt/overlay

# ---------------------------------------------------------------------------
# 3. In-container launcher and metadata.
# ---------------------------------------------------------------------------
COPY scripts/docker-entrypoint.sh /usr/local/bin/ds-v41-entrypoint.sh
COPY LICENSE NOTICE /opt/ds-v41-opt/
RUN chmod 0755 /usr/local/bin/ds-v41-entrypoint.sh

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=10s --start-period=30m --retries=3 \
    CMD-SHELL curl -fsS "http://127.0.0.1:${PORT:-8000}/health" >/dev/null || exit 1

ENTRYPOINT ["/usr/local/bin/ds-v41-entrypoint.sh"]
