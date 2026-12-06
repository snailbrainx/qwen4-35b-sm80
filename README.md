# Qwen4-35B-A3B on Ampere (sm_80)

Patches that make [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) run faster on NVIDIA Ampere GPUs with
vLLM, and scripts to serve it on one 64 GB GPU with the full 262k context.

On one NVIDIA CMP 170HX (GA100, sm_80, 64 GB):
- **At 180 W:** 308 tok/s on prose, 555 on code and 728 on lists for one user (318 / 590 / 781 streaming), 1,162 / 1,830 / 2,847
  across 8 users, and 12,079 tok/s prefill at 8k (11,638 at 32k; 10,515 at 166k).
- **At 250 W (stock TDP):** 328 tok/s on prose, 579 on code and 743 on lists for one user (339 / 616 / 788 streaming),
  1,337 / 2,098 / 3,123 across 8 users, up to 2,235 / 3,659 / 5,323 across 32 users (2,576 / 4,311 / 5,863 streaming), and
  13,509 tok/s prefill at 8k (12,884 at 32k; 12,211 at 115k; 11,711 at 225k).

The model is served by vLLM's own image `vllm/vllm-openai:qwen4`, which already runs on sm_80. This repository mounts twelve
files over it: sm_80 decode and prefill kernels, INT8-hybrid `lm_head` and selective W8A16 DFlash2 kernels, and support for a
DFlash2 drafter. The image itself is not modified. It should behave the same on an A100 (also sm_80), but that is untested.

## Quick start

You need one sm_80 GPU with 64 GB, Docker with the NVIDIA runtime, and about 25 GB of free system RAM.

```bash
# 1. download the 4-bit routed-expert weights (about 46 GB)
hf download Tech2wild/Qwen4-35B-A3B-W4A16-FP8PLE --local-dir ~/models/Qwen4-35B-A3B-W4A16-FP8PLE
# 2. download the DFlash2 drafter (0.8 GB)
hf download RadixArk/Qwen4-35B-A3B-Dflash2 --local-dir ~/models/Qwen4-35B-A3B-Dflash2
# 3. optional (recommended): quantize the 80 attention layers to W8A8 INT8 (~15 s, ~2.5 GB extra disk via hardlinks)
python3 tools/make_w8a8_attn.py \
  ~/models/Qwen4-35B-A3B-W4A16-FP8PLE \
  ~/models/Qwen4-35B-A3B-W4A16-W8A8Attn-FP8PLE
# 4. serve on GPU 0, port 8000 (skips step 3 cleanly too: MODE=auto picks w8a16 on the untouched folder)
MODEL=~/models/Qwen4-35B-A3B-W4A16-W8A8Attn-FP8PLE DRAFT=~/models/Qwen4-35B-A3B-Dflash2 ./run.sh
# 5. test
curl -s localhost:8000/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "qwen4-35b",
  "messages": [{"role": "user", "content": "Write a haiku about GPUs."}],
  "chat_template_kwargs": {"enable_thinking": false}}'
```

Step 3 leaves the 4-bit group-32 MSE routed experts, vision encoder, shared experts, hyper-connections, n-gram table, embeddings,
and `lm_head` untouched; only the 80 `linear_attn` and `self_attn` projections are converted to per-channel W8A8 INT8 so GA100's
624 INT8 TOPS tensor cores handle attention and prefill. If you skip step 3 and point `MODEL` at the untouched
`Qwen4-35B-A3B-W4A16-FP8PLE` folder, `run.sh` automatically selects `MODE=w8a16` (on-the-fly weight-only INT8 at startup, zero
extra files on disk).

The first start takes about 4-5 minutes. Compiled kernels are cached in `~/.cache/qwen4-sm80`. A few more compile the first time
they meet a new prompt length or number of users, so run a benchmark twice and keep the second result.

Thinking is on by default. `"chat_template_kwargs": {"enable_thinking": false}` turns it off.

`run.sh` takes its settings from environment variables:

| Variable | Default | Meaning |
|---|---|---|
| `MODEL` | (required) | model folder (`W4A16-W8A8Attn-FP8PLE` or untouched `W4A16-FP8PLE`) |
| `DRAFT` | (required for `dflash2`) | downloaded DFlash2 drafter folder |
| `MODE` | `auto` | `auto` (`w8a8` if `MODEL` has INT8 attention, else `w8a16`), `w8a8`, `w8a16` (weight-only INT8 `M<=48`), `lossless` (draft-only INT8, untouched target), or `v2` (all BF16) |
| `SPEC` | `dflash2` | `dflash2` (7 draft tokens/step), `mtp` (Qwen's built-in 2-token draft layer, no second download), or `none` |
| `KV` | `bf16` | `bf16` (~1.42M KV tokens) or `fp8` (adds `--block-size 2304` for DFlash2, ~2.7M KV tokens) |
| `GPU` | `0` | GPU index or UUID |
| `PORT` / `BIND` | `8000` / `127.0.0.1` | OpenAI-compatible API address. There is no API key, so only bind `0.0.0.0` on a trusted network |
| `TABLE` | `cpu` | where the 20.5 GB n-gram table lives: `cpu` (system RAM), `gpu` (no system RAM, ~620k KV), or `disk` |
| `VISION` | `off` | `on` to accept pictures and short clips ([details](#optional-images)) |
| `LEN` | `262144` | context length |
| `BATCH` | `8192` | prompt tokens per prefill chunk |
| `SEQS` | `64` | requests served at once |
| `UTIL` | `0.97` | share of GPU memory vLLM may take; lower it if the GPU drives a display or runs anything else |
| `CACHE` | `~/.cache/qwen4-sm80` | compiled kernels |
| `IMAGE` | tested build, pinned by digest | the patches replace whole files of that build |
| `NAME` | `qwen4-sm80` | container name, to run several at once |

Any extra arguments are passed to `vllm serve`.

## Results

Measured on one CMP 170HX (PCIe Gen2 x16), 6 Dec 2026, thinking off, `KV=bf16`, `TABLE=cpu`, `SPEC=dflash2`.

### Default (`w8a8` mode) — 180 W vs 250 W

**Writing, total tok/s over all users (whole-request / streaming)**

| Users | Power | Lists | Code | Prose |
|---:|---|---:|---:|---:|
| 1 | 180 W | 728 / 781 | 555 / 590 | 308 / 318 |
| 1 | 250 W | **743 / 788** | **579 / 616** | **328 / 339** |
| 2 | 180 W | 1,233 / 1,339 | 950 / 1,027 | 514 / 593 |
| 2 | 250 W | **1,278 / 1,408** | **1,000 / 1,092** | **530 / 571** |
| 4 | 180 W | 1,969 / 2,189 | 1,309 / 1,545 | 838 / 938 |
| 4 | 250 W | **2,116 / 2,364** | **1,454 / 1,650** | **881 / 1,019** |
| 8 | 180 W | 2,847 / 3,108 | 1,830 / 2,167 | 1,162 / 1,299 |
| 8 | 250 W | **3,123 / 3,428** | **2,098 / 2,457** | **1,337 / 1,523** |
| 16 | 180 W *(quick eval)* | — | 2,471 / 3,036 | 1,578 / 1,746 |
| 16 | 250 W | **4,127 / 4,559** | **2,836 / 3,242** | **1,792 / 1,997** |
| 32 | 250 W | **5,323 / 5,863** | **3,659 / 4,311** | **2,235 / 2,576** |

**Reading a prompt, one user (cold prefill)**

| Prompt length | 180 W (tok/s / TTFT) | 250 W (tok/s / TTFT) |
|---:|---:|---:|
| 2k | 11,668 / 0.18 s | **12,962 / 0.16 s** |
| 8k | 12,079 / 0.65 s | **13,509 / 0.58 s** |
| 32k | 11,638 / 2.69 s | **12,884 / 2.43 s** |
| 54.5k *(needle)* | 11,116 / 4.9 s | **12,380 / 4.4 s** |
| 115k | — | **12,211 / 9.4 s** |
| 166k *(needle)* | 10,515 / 15.8 s | **11,863 / 14.0 s** |
| 225k | — | **11,711 / 19.2 s** |

The BF16 KV cache holds **1.42 million tokens** (`5.42x` 262k) in text mode and **1.38 million tokens** (`5.28x` 262k) with
`VISION=on`.

### Mode comparison at 180 W (whole-request tok/s)

| Mode | 1u Lists / Code / Prose | 8u Lists / Code / Prose | Cold prefill 8k / 32k | Teacher-forced drift vs untouched W4A16 |
|---|---:|---:|---:|---|
| Unpatched image (`MTP=1`, 90% mem) | 195 / 192 / 180 | 1,144 / 955 / 970 | 10,661 / 9,851 | ref |
| `MODE=v2` (all BF16 attn & head) | 642 / 553 / 306 | 2,654 / 1,801 / 1,110 | 11,012 / 10,475 | 0.000 KL · 100% top-5 |
| `MODE=lossless` (draft-only INT8) | 669 / 533 / 295 | 2,705 / 1,797 / 1,114 | 11,042 / 10,503 | **0.000 KL · 100% top-5** (untouched target) |
| `MODE=w8a16` (weight-only INT8, no disk conversion) | 709 / **606** / 307 | 2,688 / 1,771 / 1,121 | 10,864 / 10,389 | **0.017 KL · 97.5% top-1 · 100% top-5** |
| **`MODE=w8a8`** (default, W8A8 attn + INT8-hybrid head) | **728** / 555 / **308** | **2,847 / 1,830 / 1,162** | **12,079 / 11,638** | **0.028 KL · 97.5% top-1 · 99.4% top-5** |

How it was measured: lists are "count from 1 to 200", code is one Python task per user, prose is an explanation of hash maps,
each 400 tokens at temperature 0, median of 5 runs (`whole` includes TTFT; `stream` measures token generation after the first
token). 16-user rows are from a single-run concurrency sweep with the same prompt style. Each server ran a warmup pass first.
Runs vary by about 5% on most rows and up to 10-15% on code depending on draft acceptance length.

## Optional: Qwen's own draft layer

Both options draft several tokens ahead and the target model verifies every one, so they change speed and not the target
distribution. The default (`dflash2`) uses a separate small drafter that guesses 7 tokens per step. `SPEC=mtp` uses the draft
layer built into Qwen4, which guesses 2. It needs no second download, and is faster for prose from about 16 users and for
high-entropy text. Total tok/s with `SPEC=mtp` (180 W, `v2` kernels):

| Users at once | Lists | Code | Prose | Random words |
|---:|---:|---:|---:|---:|
| 1 | 270 | 269 | 235 | 197 |
| 2 | 473 | 456 | 405 | 305 |
| 4 | 827 | 717 | 663 | 483 |
| 8 | 1,460 | 1,186 | 1,130 | 772 |
| 16 | 2,212 | 1,776 | 1,719 | 1,112 |
| 32 | 2,964 | 2,374 | 2,310 | 1,373 |

## Optional: images

Add `VISION=on` to send pictures as well as text:

```bash
VISION=on MODEL=~/models/Qwen4-35B-A3B-W4A16-W8A8Attn-FP8PLE DRAFT=~/models/Qwen4-35B-A3B-Dflash2 ./run.sh
```

The vision encoder stays in BF16 in all modes (including `w8a8`) and adds about 0.8 GB of GPU memory. Pictures use the standard
OpenAI `image_url` format. Measured with a new picture each time, one user, 10 runs (180 W):

| Picture | Tokens | Wait for the first token | Slowest of 10 |
|---|---:|---:|---:|
| 640x480 | 331 | 0.08 s | 0.09 s |
| 1280x720 | 911 | 0.18 s | 0.18 s |
| 1920x1080 | 2,071 | 0.41 s | 0.41 s |
| 3840x2160 | 8,191 | 2.7 s | 2.7 s |

With 32 users each sending a 1280x720 picture, it writes 954 tok/s in total, and answered 85 of 85 questions about generated test
pictures (small text up to 4K, shape counts, bar charts, two pictures at once). Short videos (`video_url`) also work: 8 of 8 on
4-30 second clips. `VISION=on` uses vLLM's Python frontend, because the Rust frontend can take seconds to minutes to prepare a
picture.

## Optional: FP8 KV cache

Set `KV=fp8` to roughly double KV capacity (about 2.7M tokens with `TABLE=cpu`, or ~992k with `TABLE=gpu`; `run.sh` adds
`--block-size 2304` and keeps the DFlash2 draft cache in bf16). Checked with `MODE=lossless`: passed 9/9 smoke, 13/15
`quality_eval`, and 6/6 needle recalls at 54.5k and 166k tokens. It runs about 0.3 ms/step slower on decode and ~9% slower on
32k cold prefill than `KV=bf16`, so `bf16` stays the default.

## Output quality

Checked on 6 Dec 2026 (thinking off, temperature 0):

- **60 multi-step word problems (`tools/compare.py`):** **60/60** correct on `w8a8` (with `VISION=on`), matching `v2` and
  unpatched (60/60).
- **15-task math/logic/JSON/tool/coding suite:** **13/15** on `w8a8`, `w8a16`, and `lossless` — an exact 15-for-15 match to
  untouched `Tech2wild/Qwen4-35B-A3B-W4A16-FP8PLE` (official `Qwen/Qwen4-35B-A3B-FP8` scored 12/15 on the same prompts).
- **Long-context needle recall:** **6/6** on `w8a8`, `w8a16`, and `KV=fp8` (3/3 at 54.5k tokens and 3/3 at 166k tokens across
  10%, 50%, and 90% depth).
- **Smoke (`tools/smoke.py`) + Vision check:** **9/9** text smoke plus live image check passed on `w8a8` with `VISION=on`.
- **Teacher-forced logprob drift vs untouched `W4A16` (160 prefixes across prose, Python, math, CUDA; `workers=1`, top-20):**
  - `MODE=lossless`: 0.000 KL (target weights and logits untouched).
  - `MODE=w8a16`: **97.5% top-1**, **100.0% top-5**, mean top-20 **KL 0.0172** (Python 0.0031, math 0.0021).
  - `MODE=w8a8`: **97.5% top-1**, **99.4% top-5**, mean top-20 **KL 0.0276** (Python 0.0027, math 0.0030).
- **Baseline kernel fidelity (`v2` vs unpatched, same weights, without speculation):** mean negative log-likelihood over 20,049
  tokens of Python stdlib text was 0.3965 patched vs 0.3961 unpatched.

## What the patches do

- **INT8-hybrid `lm_head` (`sm80_marlin_v3.py`, `qwen3_dflash2.py`, `dflash/utils.py`):** packs a single row-major INT8 copy of
  `lm_head` (~486 MiB, shared between target and draft when both use it). For `M <= 32`, a custom sm_80 Triton weight-only
  `W8A16` kernel runs at up to 1.95x over BF16 (`cos = 0.99996`, no activation quantization). For `M > 32`, the exact same
  buffer dispatches to `cutlass_scaled_mm` INT8 tensor cores (`1.20x-1.58x` over BF16 up to `M = 512`). In `MODE=lossless`, this
  applies only to the DFlash2 draft `lm_head`.
- **Selective Marlin W8A16 DFlash2 (`sm80_marlin_v3.py`):** packs only the 11 wide DFlash2 layers (`fc`, `gate_up_proj`,
  `down_proj`) to Marlin `uint8b128` (`cos = 0.99997`) on the fly at startup (~0.06 s) for `M <= 32/48`, keeping small shapes
  (`qkv_proj`, `o_proj`, conv projections) and larger batches on BF16 CuTe-DSL/Triton. Using W8 instead of W4 preserves full
  prose draft acceptance length while cutting step latency.
- **INT8 attention (`tools/make_w8a8_attn.py` or `MODE=w8a16`):** either offline W8A8 per-channel INT8 weights + dynamic token
  INT8 activations on the 80 `linear_attn`/`self_attn` projections (runs on CUTLASS INT8 tensor cores for both decode and
  prefill), or on-the-fly weight-only Marlin `W8A16` for `M <= 48` (`MODE=w8a16`, untouched BF16 for `M > 48` and prefill).
- **Small BF16 matrix multiplies (`low_latency_gemm.py`, `_skinny_gemm.py`, `qwen3_dflash2.py`):** Hopper-only CuTe-DSL skinny
  GEMMs unlocked on sm_80 with chip-tuned tiles, plus split-K Triton tensor-core GEMMs for 5-128 rows.
- **Hyper-connections & shared expert (`hyperconnection.py`, `hc.py`, `hc_down_silu.py`, `_hc_down_silu_fma.py`, `model.py`):**
  fused sm_80 hyper-connection mixing/projections and fused shared-expert `gate_up_proj + silu_and_mul`.
- **Sparse attention (`qsa.py`):** dedicated sm_80 sparse prefill kernel plus exact dense causal fast-path for the first 2,048
  positions.
- **DFlash2 taps (`model.py`, `config.py`):** exposes the auxiliary hidden states a DFlash2 drafter reads from Qwen4.

`patches/sm80.diff` shows every change against the image's files.

## Limits

- One GPU; text only unless you set `VISION=on`.
- `run.sh` passes `--trust-remote-code`, so vLLM runs the Python files in the model folder (identical to Qwen's published files
  as of 4 Dec 2026).
- Made against the image build of 3 Dec 2026 (vLLM `0.1.dev26393+gf247de72b`). Expect to redo the patches when that image or
  upstream vLLM changes these files.

## Credits

- [Tech2wild](https://huggingface.co/Tech2wild/Qwen4-35B-A3B-W4A16-FP8PLE): the 4-bit group-32 MSE routed-expert weights, and
  the patch connecting a DFlash2 drafter to this model.
- [RadixArk](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2): the DFlash2 drafter. Its page lists no licence, so it is
  not part of this repository.

## Licence

Apache-2.0, see `LICENSE`. Modified files under `patches/vllm/` keep their upstream Apache-2.0 SPDX headers; `NOTICE` lists
every changed and added file. Model weights are not part of this repository; Qwen4-35B-A3B is released by Qwen under Apache-2.0.
