#!/usr/bin/env bash
# Serve Qwen4-35B-A3B on one NVIDIA Ampere (sm_80) GPU: vLLM's own qwen4 image with this repo's patches mounted over it.
# Stop it with Ctrl-C (or `docker stop qwen4-sm80`).
#
#   MODEL=/path/to/Qwen4-35B-A3B-FP8 DRAFT=/path/to/Qwen4-35B-A3B-Dflash2 ./run.sh       # official FP8 (auto: lossless + Humming)
#   MODEL=/path/to/Qwen4-35B-A3B-W4A16-W8A8Attn-FP8PLE DRAFT=... ./run.sh                # 4-bit max speed (auto: w8a8)
#   MODEL=/path/to/Qwen4-35B-A3B-W4A16-FP8PLE DRAFT=... ./run.sh                         # 4-bit without conversion (auto: w8a16)
#   MODEL=... SPEC=mtp ./run.sh                                                          # Qwen's own draft layer, no second download
#   MODEL=... DRAFT=... GPU=1 PORT=8030 BIND=0.0.0.0 ./run.sh                            # any vLLM flag can follow
#
# MODEL  downloaded Qwen/Qwen4-35B-A3B-FP8 (recommended, 100% lossless), Tech2wild W4A16-FP8PLE, or make_w8a8_attn.py output
# DRAFT  downloaded RadixArk/Qwen4-35B-A3B-Dflash2 folder (required for SPEC=dflash2)
# MODE   acceleration mode: auto (default: lossless for official FP8, w8a8 if int8 attn, else w8a16),
#        lossless (draft-only INT8, untouched target), w8a8, w8a16 (on-the-fly weight-only INT8 attn + lm_head), or v2 (all BF16)
# MOE_BACKEND  MoE kernel backend: auto (default: humming for official FP8 on sm_80, else vLLM default), humming, or marlin
# SPEC   how tokens are drafted: dflash2 (default, 7 a step), mtp (Qwen's built-in layer, 2 a step) or none
# KV     KV cache dtype: bf16 (default, ~1.4M tokens) or fp8 (adds --block-size 2304 for dflash2, ~2.7M tokens)
# GPU    GPU index or UUID as nvidia-smi shows it (default 0)
# PORT   host port (default 8000); BIND host address (default 127.0.0.1; there is no API key)
# TABLE  where the 20.5 GB n-gram table lives: cpu (default, system RAM), gpu (no system RAM, less KV cache) or disk
# VISION on to accept pictures (default off, text only)
# LEN    context length (default 262144)
# BATCH  prompt tokens per prefill chunk (default 8192)
# SEQS   requests served at once (default 64)
# UTIL   share of GPU memory vLLM may take (default 0.97); lower it if the GPU also drives a display or runs anything else
# CACHE  where compiled kernels are kept between runs (default ~/.cache/qwen4-sm80)
# IMAGE  defaults to the image build these patches were made against (pinned by digest)
# NAME   container name (default qwen4-sm80)
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MODEL="${MODEL:?set MODEL to the downloaded model folder}"
MODE="${MODE:-auto}"
MOE_BACKEND="${MOE_BACKEND:-auto}"
SPEC="${SPEC:-dflash2}"
KV="${KV:-bf16}"
GPU="${GPU:-0}"
PORT="${PORT:-8000}"
BIND="${BIND:-127.0.0.1}"
TABLE="${TABLE:-cpu}"
VISION="${VISION:-off}"
LEN="${LEN:-262144}"
BATCH="${BATCH:-8192}"
SEQS="${SEQS:-64}"
UTIL="${UTIL:-0.97}"
CACHE="${CACHE:-${HOME}/.cache/qwen4-sm80}"
# vllm/vllm-openai:qwen4 as published 3 Dec 2026 (vLLM 0.1.dev26393+gf247de72b). The patches replace whole files of that
# build; a newer image may need them redone (see patches/sm80.diff).
IMAGE="${IMAGE:-vllm/vllm-openai@sha256:63a160daa7b2c7eac713d2097c6d84d52d4ccf9a935788acdd610a563d39d286}"
VLLM=/usr/local/lib/python3.14/dist-packages/vllm

[[ -f "${MODEL}/config.json" ]] || { echo "no config.json in ${MODEL}" >&2; exit 1; }

is_fp8=0
if grep -Eq '"quant_method"[[:space:]]*:[[:space:]]*"fp8"' "${MODEL}/config.json" 2>/dev/null; then
    is_fp8=1
fi

if [[ "${MODE}" == "auto" ]]; then
    if (( is_fp8 )); then
        MODE="lossless"
    elif grep -q '"int-quantized"' "${MODEL}/config.json" 2>/dev/null; then
        MODE="w8a8"
    else
        MODE="w8a16"
    fi
fi

moe_args=()
case "${MOE_BACKEND}" in
    auto)
        if (( is_fp8 )); then
            moe_args=(--kernel-config.moe_backend humming)
        fi ;;
    humming|marlin)
        moe_args=(--kernel-config.moe_backend "${MOE_BACKEND}") ;;
    default) ;;
    *) echo "MOE_BACKEND: auto, humming, marlin or default" >&2; exit 1 ;;
esac

case "${MODE}" in
    w8a8)
        draft_lm="i8_hybrid"; draft_mlp="w8"; target_lm="i8_hybrid"; target_attn_w8="0" ;;
    w8a16)
        draft_lm="i8_hybrid"; draft_mlp="w8"; target_lm="i8_hybrid"; target_attn_w8="1" ;;
    lossless)
        draft_lm="i8_hybrid"; draft_mlp="w8"; target_lm="off";       target_attn_w8="0" ;;
    v2|off)
        draft_lm="off";       draft_mlp="off"; target_lm="off";      target_attn_w8="0" ;;
    *) echo "MODE: auto, w8a8, w8a16, lossless or v2" >&2; exit 1 ;;
esac

mounts=()
kv_args=()
df_extra=""
case "${KV}" in
    bf16) ;;
    fp8)
        kv_args+=(--kv-cache-dtype fp8)
        if [[ "${SPEC}" == "dflash2" ]]; then
            kv_args+=(--block-size 2304)
            df_extra=',"kv_cache_dtype":"bfloat16"'
        fi ;;
    *) echo "KV: bf16 or fp8" >&2; exit 1 ;;
esac

case "${SPEC}" in
    dflash2)
        DRAFT="${DRAFT:?set DRAFT to the downloaded RadixArk/Qwen4-35B-A3B-Dflash2 folder, or use SPEC=mtp}"
        [[ -f "${DRAFT}/config.json" ]] || { echo "no config.json in ${DRAFT}" >&2; exit 1; }
        # vLLM recognises a DFlash drafter by "dflash" in its path
        mounts+=(-v "${DRAFT}:/qwen4-dflash2:ro")
        spec=(--speculative-config "{\"method\":\"dflash\",\"model\":\"/qwen4-dflash2\",\"num_speculative_tokens\":7${df_extra}}") ;;
    mtp)
        spec=(--speculative-config '{"method":"mtp","num_speculative_tokens":2,"index_share_for_mtp_iteration":true}') ;;
    none) spec=() ;;
    *) echo "SPEC: dflash2, mtp or none" >&2; exit 1 ;;
esac
case "${TABLE}" in
    cpu)  table=() ;;
    gpu)  table=(--engram-config.cpu_offload false) ;;
    disk) table=(--engram-config.disk_offload true) ;;
    *) echo "TABLE: cpu, gpu or disk" >&2; exit 1 ;;
esac
# vLLM's Rust frontend can take seconds, sometimes minutes, to prepare a picture; the Python one does not
case "${VISION}" in
    off) rust=1; text=(--language-model-only) ;;
    on)  rust=0; text=() ;;
    *) echo "VISION: on or off" >&2; exit 1 ;;
esac
mkdir -p "${CACHE}"

while IFS= read -r f; do
    mounts+=(-v "${HERE}/patches/vllm/${f}:${VLLM}/${f}:ro")
done < <(cd "${HERE}/patches/vllm" && find . -name '*.py' | sed 's|^\./||' | sort)

exec docker run --rm --name "${NAME:-qwen4-sm80}" \
    --gpus "\"device=${GPU}\"" --ipc=host \
    -p "${BIND}:${PORT}:8000" \
    -v "${MODEL}:/model:ro" \
    -v "${CACHE}:/root/.cache" \
    "${mounts[@]}" \
    -e CUDA_DEVICE_ORDER=PCI_BUS_ID -e HF_HUB_OFFLINE=1 -e TRITON_CACHE_DIR=/root/.cache/triton \
    -e VLLM_USE_RUST_FRONTEND="${rust}" -e VLLM_MARLIN_USE_ATOMIC_ADD=1 \
    -e QWEN4_DRAFT_LM_HEAD_MARLIN="${draft_lm}" \
    -e QWEN4_DRAFT_MLP_MARLIN="${draft_mlp}" \
    -e QWEN4_TARGET_LM_HEAD_MARLIN="${target_lm}" \
    -e QWEN4_TARGET_ATTN_W8A16="${target_attn_w8}" \
    "${IMAGE}" /model \
    --served-model-name qwen4-35b --host 0.0.0.0 --port 8000 \
    --trust-remote-code \
    --max-model-len "${LEN}" \
    --gpu-memory-utilization "${UTIL}" \
    --max-num-batched-tokens "${BATCH}" \
    --max-num-seqs "${SEQS}" \
    "${text[@]}" \
    --enable-prefix-caching \
    --reasoning-parser qwen4 \
    --enable-auto-tool-choice --tool-call-parser qwen4 \
    "${kv_args[@]}" "${spec[@]}" "${table[@]}" "${moe_args[@]}" \
    "$@"
