FROM vllm/vllm-openai:v0.35.0 AS builder

WORKDIR /opt/dsv41
COPY kernels/ ./kernels/

# 降低并行度，避免免费 Runner 内存不足
RUN sed -i 's/max_workers = min(8,/max_workers = min(2,/' \
    ./kernels/build_exts.py \
    && MAX_JOBS=1 python3 ./kernels/build_exts.py

FROM vllm/vllm-openai:v0.35.0

RUN mkdir -p /opt/ds-v41-opt/kernels/build

COPY --from=builder \
    /opt/dsv41/kernels/build/*.so \
    /opt/ds-v41-opt/kernels/build/

COPY overlay/vllm/ /tmp/dsv41-overlay/

# 将项目 Overlay 合并到 vLLM 安装目录
RUN python3 - <<'PY'
import os
import shutil
import vllm

dst = os.path.dirname(vllm.__file__)

shutil.copytree(
    "/tmp/dsv41-overlay",
    dst,
    dirs_exist_ok=True
)
PY

ENV HOPPER_KERNEL_BUILD_DIR=/opt/ds-v41-opt/kernels/build
