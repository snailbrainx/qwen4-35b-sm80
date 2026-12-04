#!/usr/bin/env bash
# Serve Qwen4-35B-A3B on one NVIDIA Ampere (sm_80) GPU: vLLM's own qwen4 image with this repo's patches mounted over it.
# Stop it with Ctrl-C (or `docker stop qwen4-sm80`).
#
#   MODEL=/path/to/Qwen4-35B-A3B-W4A16-FP8PLE DRAFT=/path/to/Qwen4-35B-A3B-Dflash2 ./run.sh      # GPU 0, port 8000
#   MODEL=... SPEC=mtp ./run.sh                                  # Qwen's own draft layer, no second download
#   MODEL=... DRAFT=... GPU=1 PORT=8030 BIND=0.0.0.0 ./run.sh    # any vLLM flag can follow, e.g. ./run.sh --max-num-seqs 16
#
# MODEL  the downloaded Tech2wild/Qwen4-35B-A3B-W4A16-FP8PLE folder (required)
# DRAFT  the downloaded RadixArk/Qwen4-35B-A3B-Dflash2 folder (required for SPEC=dflash2)
# SPEC   how tokens are drafted: dflash2 (default, 7 a step), mtp (Qwen's built-in layer, 2 a step) or none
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
MODEL="${MODEL:?set MODEL to the downloaded Tech2wild/Qwen4-35B-A3B-W4A16-FP8PLE folder}"
SPEC="${SPEC:-dflash2}"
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
mounts=()
case "${SPEC}" in
    dflash2)
        DRAFT="${DRAFT:?set DRAFT to the downloaded RadixArk/Qwen4-35B-A3B-Dflash2 folder, or use SPEC=mtp}"
        [[ -f "${DRAFT}/config.json" ]] || { echo "no config.json in ${DRAFT}" >&2; exit 1; }
        # vLLM recognises a DFlash drafter by "dflash" in its path
        mounts+=(-v "${DRAFT}:/qwen4-dflash2:ro")
        spec=(--speculative-config '{"method":"dflash","model":"/qwen4-dflash2","num_speculative_tokens":7}') ;;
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
    "${spec[@]}" "${table[@]}" \
    "$@"
