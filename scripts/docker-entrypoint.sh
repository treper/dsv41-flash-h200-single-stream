#!/bin/bash
# In-container launcher for the DeepSeek-V4.1-Flash Hopper SM90a deployment image.
# Mirrors the vLLM arguments used by scripts/serve-tp4.sh and scripts/serve-tp8.sh.
#
# Environment variables:
#   MODEL_ID               HF repo id or local path
#                          (default: deepseek-ai/DeepSeek-V4.1-Flash-1214)
#   SERVED_MODEL_NAME      served model name (default: deepseek-v4.1-flash)
#   TP_SIZE                tensor parallel size (default: 4; set 8 for 8x H200)
#   NUM_SPEC               DSpark speculative tokens: 5, 6, 7, 8, or 9 (default: 7)
#   DRAFT_HEAD_QUANT       fp8, bf16, or none (default: fp8)
#   MAX_NUM_SEQS           max concurrent sequences (default: 16 for TP=4, 32 for TP>=8)
#   MAX_NUM_BATCHED_TOKENS default: 32768
#   HOST / PORT            vLLM listen address (default: 0.0.0.0 / 8000)
#   HF_HUB_OFFLINE         default: 1 (set 0 to allow Hugging Face downloads)
#   VLLM_API_KEY           optional API key (accepted as Bearer or x-api-key)
#   ENGRAM_CONFIG          override --engram-config JSON
#   HOPPER_*               kernel toggles are read directly from the environment.
#   VLLM_API_KEY / DEEPSEEK_SEARCH_* are inherited by the vLLM frontend.
#
# Any extra arguments after the image name are appended to `vllm serve`.
set -euo pipefail

MODEL_ID="${MODEL_ID:-deepseek-ai/DeepSeek-V4.1-Flash-1214}"
SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-deepseek-v4.1-flash}"
TP_SIZE="${TP_SIZE:-4}"
NUM_SPEC="${NUM_SPEC:-7}"
DRAFT_HEAD_QUANT="${DRAFT_HEAD_QUANT:-fp8}"
HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-8000}"
MAX_NUM_BATCHED_TOKENS="${MAX_NUM_BATCHED_TOKENS:-32768}"
MAX_NUM_SEQS="${MAX_NUM_SEQS:-}"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"

if ! [[ "${TP_SIZE}" =~ ^[0-9]+$ ]] || [ "${TP_SIZE}" -lt 1 ]; then
  echo "ERROR: TP_SIZE must be a positive integer, got '${TP_SIZE}'" >&2
  exit 1
fi
if ! [[ "${NUM_SPEC}" =~ ^[0-9]+$ ]]; then
  echo "ERROR: NUM_SPEC must be an integer, got '${NUM_SPEC}'" >&2
  exit 1
fi

if [ -z "${MAX_NUM_SEQS}" ]; then
  if [ "${TP_SIZE}" -ge 8 ]; then
    MAX_NUM_SEQS=32
  else
    MAX_NUM_SEQS=16
  fi
fi

case "${NUM_SPEC}" in
  5) CG_SIZES="[6,12,18,24,30,36,42,48,60,72,96,128,192,256,384,512]" ;;
  6) CG_SIZES="[7,14,21,28,35,42,49,56,70,84,112,128,192,256,384,512]" ;;
  7) CG_SIZES="[8,16,24,32,40,48,64,80,96,128,192,256,384,512]" ;;
  8) CG_SIZES="[9,18,27,36,45,54,72,90,108,128,192,256,384,512]" ;;
  9) CG_SIZES="[10,20,30,40,50,60,80,100,120,128,192,256,384,512]" ;;
  *) echo "ERROR: unsupported NUM_SPEC=${NUM_SPEC} (use 5, 6, 7, 8, or 9)" >&2; exit 1 ;;
esac

if [ "${DRAFT_HEAD_QUANT}" = "none" ] || [ "${DRAFT_HEAD_QUANT}" = "bf16" ]; then
  DRAFT_HEAD_JSON="null"
else
  DRAFT_HEAD_JSON="\"${DRAFT_HEAD_QUANT}\""
fi

if [ -z "${ENGRAM_CONFIG:-}" ]; then
  ENGRAM_CONFIG='{"cpu_offload":true,"use_thp":true}'
fi

SPEC_CONFIG="{\"method\":\"dspark\",\"num_speculative_tokens\":${NUM_SPEC},\"draft_sample_method\":\"probabilistic\",\"rejection_sample_method\":\"block\",\"enable_adaptive_verification\":false,\"draft_lm_head_quantization\":${DRAFT_HEAD_JSON}}"
CG_CONFIG="{\"cudagraph_capture_sizes\":${CG_SIZES}}"

mkdir -p /root/.cache/huggingface /root/.cache/vllm /root/.triton /root/.tilelang

KERNEL_DIR="${HOPPER_KERNEL_BUILD_DIR:-/opt/ds-v41-opt/kernels/build}"
if [ ! -f "${KERNEL_DIR}/hopper_mxfp4_moe_v4.so" ]; then
  echo "WARNING: prebuilt SM90a kernels not found in ${KERNEL_DIR}; Hopper optimizations will be disabled." >&2
fi

echo "[ds-v41] model=${MODEL_ID} served=${SERVED_MODEL_NAME} tp=${TP_SIZE} num_spec=${NUM_SPEC} draft_head=${DRAFT_HEAD_QUANT} max_num_seqs=${MAX_NUM_SEQS} offline=${HF_HUB_OFFLINE}" >&2

exec vllm serve "${MODEL_ID}" \
  --served-model-name "${SERVED_MODEL_NAME}" \
  --host "${HOST}" \
  --port "${PORT}" \
  --tokenizer-mode deepseek_v41 \
  --tensor-parallel-size "${TP_SIZE}" \
  --max-num-batched-tokens "${MAX_NUM_BATCHED_TOKENS}" \
  --max-num-seqs "${MAX_NUM_SEQS}" \
  --tool-call-parser deepseek_v41 --enable-auto-tool-choice \
  --reasoning-parser deepseek_v41 \
  --mm-encoder-tp-mode data \
  --engram-config "${ENGRAM_CONFIG}" \
  --speculative-config "${SPEC_CONFIG}" \
  --compilation-config "${CG_CONFIG}" \
  "$@"
