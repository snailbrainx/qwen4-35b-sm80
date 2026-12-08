# Qwen4-35B-A3B on Ampere (sm_80)

Patches that make [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) run faster on NVIDIA Ampere GPUs with
vLLM, and scripts to serve it on one 64 GB GPU with the full 262k context — supporting **official 100% lossless FP8**
(recommended default) as well as optional **4-bit (`W4A16` / `W4A16-W8A8Attn`)** weights for higher decode speed and a
larger KV cache.

On one NVIDIA CMP 170HX (GA100, sm_80, 64 GB):
- **Official FP8 (`Qwen/Qwen4-35B-A3B-FP8`, 100% lossless, 180 W):** 274 tok/s on prose, 556 on code and 656 on lists
  for one user streaming (266 / 514 / 615 whole-request), 1,047 / 1,846 / 2,816 across 8 users streaming (964 / 1,506 /
  2,546 whole), and **11,652 tok/s** cold prefill at 8k (11,109 at 32k) — **+9.2% faster prefill** and **+6–11.5% faster
  decode** than vLLM's default Marlin FP8 backend on sm_80, with untouched target weights (`60/60` word problems, `13/15`
  `quality_eval`, `0.3796` 20k-token NLL vs `0.3779` Marlin FP8).
- **Optional 4-bit (`W4A16-W8A8Attn`, `MODE=w8a8`) — 180 W / 250 W:**
  - **At 180 W:** 308 tok/s on prose, 555 on code and 728 on lists for one user (318 / 590 / 781 streaming),
    1,162 / 1,830 / 2,847 across 8 users, and 12,079 tok/s prefill at 8k (11,638 at 32k; 10,515 at 166k).
  - **At 250 W (stock TDP):** 328 tok/s on prose, 579 on code and 743 on lists for one user (339 / 616 / 788 streaming),
    1,337 / 2,098 / 3,123 across 8 users, up to 2,235 / 3,659 / 5,323 across 32 users (2,576 / 4,311 / 5,863 streaming),
    and 13,509 tok/s prefill at 8k (12,884 at 32k; 12,211 at 115k; 11,711 at 225k).

The model is served by vLLM's own image `vllm/vllm-openai:qwen4`, which already runs on sm_80. This repository mounts
thirteen files over it: sm_80 Humming FP8 MoE tuning, sm_80 decode and prefill kernels, INT8-hybrid `lm_head` and
selective W8A16 DFlash2 kernels, and support for a DFlash2 drafter. The image itself is not modified. It should behave
the same on an A100 (also sm_80), though A100 (108 SMs) is untested; the 74-SM Humming tile overrides apply only on
74-SM cards and fall back cleanly to Humming's `Sm80Heuristics` on A100.

## Quick start (Recommended: Official FP8, 100% lossless)

You need one sm_80 GPU with 64 GB, Docker with the NVIDIA runtime, and about 25 GB of free system RAM. No third-party
model quantization or offline weight conversion is required:

```bash
# 1. download Qwen's official FP8 weights (about 57 GB, includes the 20.5 GB n-gram table)
hf download Qwen/Qwen4-35B-A3B-FP8 --local-dir ~/models/Qwen4-35B-A3B-FP8
# 2. download the DFlash2 drafter (0.8 GB)
hf download RadixArk/Qwen4-35B-A3B-Dflash2 --local-dir ~/models/Qwen4-35B-A3B-Dflash2
# 3. serve on GPU 0, port 8000 (auto-detects official FP8 -> MODE=lossless + MOE_BACKEND=humming)
MODEL=~/models/Qwen4-35B-A3B-FP8 DRAFT=~/models/Qwen4-35B-A3B-Dflash2 ./run.sh
# 4. test
curl -s localhost:8000/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "qwen4-35b",
  "messages": [{"role": "user", "content": "Write a haiku about GPUs."}],
  "chat_template_kwargs": {"enable_thinking": false}}'
```

When pointed at `Qwen/Qwen4-35B-A3B-FP8`, `run.sh` automatically selects:
- `MODE=lossless`: target FP8 routed experts, BF16 attention, BF16 `lm_head`, vision encoder, and BF16 KV cache stay
  **100% untouched**; only the DFlash2 drafter uses INT8 (mathematically lossless because the target verifies every
  drafted token via exact rejection sampling).
- `MOE_BACKEND=humming`: switches sm_80 FP8 `128x128` MoE from Marlin to `HummingIndexedExperts` (already bundled in
  vLLM's image, just not auto-prioritized on sm_80) with CMP 170HX (`74`-SM) higher-occupancy tile overrides.

## Optional: 4-bit weights (`W4A16` / `W4A16-W8A8Attn`) for max speed & larger KV cache

If you want ~10–15% higher single-user decode speed and ~1.42M BF16 KV tokens on one 64 GB card (at `+1.9%` to `+2.4%`
Python stdlib perplexity vs official FP8), point `MODEL` at the 4-bit weights instead — `run.sh` auto-detects them on
the same `main` branch:

```bash
# 1. download the 4-bit routed-expert weights (about 43 GB)
hf download Tech2wild/Qwen4-35B-A3B-W4A16-FP8PLE --local-dir ~/models/Qwen4-35B-A3B-W4A16-FP8PLE
# 2. optional (fastest 4-bit): quantize the 80 attention layers to W8A8 INT8 (~15 s, ~7.6 GB extra via hardlinks)
python3 tools/make_w8a8_attn.py \
  ~/models/Qwen4-35B-A3B-W4A16-FP8PLE \
  ~/models/Qwen4-35B-A3B-W4A16-W8A8Attn-FP8PLE
# 3. serve (auto picks w8a8 for W8A8Attn, or w8a16 for untouched W4A16-FP8PLE)
MODEL=~/models/Qwen4-35B-A3B-W4A16-W8A8Attn-FP8PLE DRAFT=~/models/Qwen4-35B-A3B-Dflash2 ./run.sh
```

Step 2 leaves the 4-bit group-32 MSE routed experts, vision encoder, shared experts, hyper-connections, n-gram table,
embeddings, and `lm_head` untouched; only the 80 `linear_attn` and `self_attn` projections are converted to per-channel
W8A8 INT8 so GA100's INT8 tensor cores handle attention and prefill. If you skip step 2 and point `MODEL` at untouched
`Qwen4-35B-A3B-W4A16-FP8PLE`, `run.sh` automatically selects `MODE=w8a16` (on-the-fly weight-only INT8 at startup, zero
extra files on disk).

## Configuration

The first start takes about 4-5 minutes. Compiled kernels are cached in `~/.cache/qwen4-sm80`. A few more compile the
first time they meet a new prompt length or number of users, so run a benchmark twice and keep the second result.

Thinking is on by default. `"chat_template_kwargs": {"enable_thinking": false}` turns it off.

`run.sh` takes its settings from environment variables:

| Variable | Default | Meaning |
|---|---|---|
| `MODEL` | (required) | model folder (`Qwen4-35B-A3B-FP8`, `W4A16-W8A8Attn-FP8PLE`, or `W4A16-FP8PLE`) |
| `DRAFT` | (required for `dflash2`) | downloaded DFlash2 drafter folder |
| `MODE` | `auto` | `auto` (`lossless` for official FP8, `w8a8` if int8 attn, else `w8a16`), `lossless` (draft-only INT8, untouched target), `w8a8`, `w8a16` (weight-only INT8 `M<=48`), or `v2` (all BF16) |
| `MOE_BACKEND` | `auto` | `auto` (`humming` for official FP8 on sm_80, else vLLM default), `humming`, `marlin`, or `default` |
| `SPEC` | `dflash2` | `dflash2` (7 draft tokens/step), `mtp` (Qwen's built-in 2-token draft layer, no second download), or `none` |
| `KV` | `bf16` | `bf16` (~818k tokens on FP8 / ~1.42M on 4-bit) or `fp8` (adds `--block-size 2304` for DFlash2, ~1.5M FP8 / ~2.7M 4-bit) |
| `GPU` | `0` | GPU index or UUID |
| `PORT` / `BIND` | `8000` / `127.0.0.1` | OpenAI-compatible API address. There is no API key, so only bind `0.0.0.0` on a trusted network |
| `TABLE` | `cpu` | where the 20.5 GB n-gram table lives: `cpu` (system RAM), `gpu` (no system RAM, 4-bit only on 64 GB), or `disk` |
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

Measured on one CMP 170HX (PCIe Gen2 x16), thinking off, `KV=bf16`, `TABLE=cpu`, `SPEC=dflash2`.

### Official FP8 (100% lossless, 180 W, `MODE=lossless`) — Humming vs Marlin

Measured 8 Dec 2026 (`UTIL=0.95` for isolated comparison; **`817,549` BF16 KV tokens / `3.12x` 262k** at default `UTIL=0.97`):

| Backend (1× 170HX, 180 W) | Cold prefill `8k / 32k` | 1u Lists / Code / Prose *(whole / stream)* | 8u Lists / Code / Prose *(whole / stream)* | 16u Prose / Rand1k *(stream)* | 20k Python NLL |
|---|---:|---:|---:|---:|---:|
| Official FP8 (`Marlin`, vLLM default on sm_80) | 10,678 / 10,314 | 568 / 512 / 265 *(619 / 553 / 273)* | 2,392 / 1,555 / 867 *(2,780 / 1,829 / 939)* | 1,304 / 803 | `0.3779` *(ref)* |
| Official FP8 (`Humming` default heuristics) | **11,657 / 11,254** | **622 / 540 / 266** *(**665 / 588 / 279**)* | — / 1,531 / 904 *(— / **1,886** / 1,005)* | 1,314 / 789 | — |
| **Official FP8 (`Humming` + 170HX `c=3/4` patch)** | **11,652 / 11,109** | **615 / 514 / 266** *(**656 / 556 / 274**)* | **2,546 / 1,506 / 964** *(**2,816 / 1,846 / 1,047**)* | **1,334 / 816** | **`0.3796`** (`+0.17%` PPL) |

*Note on `TP=2` (2× CMP 170HX over PCIe Gen2 x16, no NVLink):* splitting Official FP8 across 2 cards unlocks **2.77M BF16
KV tokens** (`10.6×` 262k, `19.2 GiB` weights/card), but 80 all-reduces per pass over PCIe Gen2 makes it slower than 1
card (`7,744 / 7,665` prefill, `593 / 502 / 265` 1u stream, `2,007 / 1,587 / 785` 8u stream). Stick to 1 card for speed;
use `TP=2` only if you need multi-million-token BF16 KV concurrency.

### Optional 4-bit (`W4A16-W8A8Attn`, `MODE=w8a8`) — 180 W vs 250 W

Measured 6 Dec 2026:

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

**Reading a prompt, one user (cold prefill, 4-bit `w8a8`)**

| Prompt length | 180 W (tok/s / TTFT) | 250 W (tok/s / TTFT) |
|---:|---:|---:|
| 2k | 11,668 / 0.18 s | **12,962 / 0.16 s** |
| 8k | 12,079 / 0.65 s | **13,509 / 0.58 s** |
| 32k | 11,638 / 2.69 s | **12,884 / 2.43 s** |
| 54.5k *(needle)* | 11,116 / 4.9 s | **12,380 / 4.4 s** |
| 115k | — | **12,211 / 9.4 s** |
| 166k *(needle)* | 10,515 / 15.8 s | **11,863 / 14.0 s** |
| 225k | — | **11,711 / 19.2 s** |

The BF16 KV cache on 4-bit holds **1.42 million tokens** (`5.42x` 262k) in text mode and **1.38 million tokens**
(`5.28x` 262k) with `VISION=on`.

### Mode & Weight Comparison at 180 W (whole-request tok/s)

| Weights & Mode | BF16 KV (`util=0.97`) | 1u Lists / Code / Prose | 8u Lists / Code / Prose | Cold prefill `8k / 32k` | 20k Python NLL (`Δ` PPL vs Official FP8) |
|---|---:|---:|---:|---:|---|
| **Official FP8 + `Humming` (`MODE=lossless`, default)** | **818k** (`3.12x`) | **615 / 514 / 266** | **2,546 / 1,506 / 964** | **11,652 / 11,109** | **`0.3796` (`+0.17%`)** *(untouched FP8 weights)* |
| Official FP8 + `Marlin` (`MODE=lossless`) | ~810k | 568 / 512 / 265 | 2,392 / 1,555 / 867 | 10,678 / 10,314 | `0.3779` *(ref)* |
| 4-bit `W4A16` unpatched (`MTP=1`, 90% mem) | 1.28M | 195 / 192 / 180 | 1,144 / 955 / 970 | 10,661 / 9,851 | `0.3967` (`+1.90%`) |
| 4-bit `W4A16` + `MODE=lossless` (draft-only INT8) | 1.40M | 669 / 533 / 295 | 2,705 / 1,797 / 1,114 | 11,042 / 10,503 | `0.3967` (`+1.90%`) |
| 4-bit `W4A16` + `MODE=w8a16` (on-the-fly INT8 attn) | 1.40M | 709 / **606** / 307 | 2,688 / 1,771 / 1,121 | 10,864 / 10,389 | `~0.398` (`~+2.0%`) |
| 4-bit `W4A16-W8A8Attn` + `MODE=w8a8` | **1.42M** | **728** / 555 / **308** | **2,847 / 1,830 / 1,162** | **12,079 / 11,638** | `0.4016` (`+2.40%`) |

How it was measured: lists are "count from 1 to 200", code is one Python task per user, prose is an explanation of hash
maps, each 400 tokens at temperature 0 (`whole` includes TTFT; `stream` measures token generation after the first token).
Each server ran a warmup pass first. Runs vary by about 5% on most rows and up to 10-15% on code depending on draft
acceptance length.

## Optional: Qwen's own draft layer (`SPEC=mtp`)

Both options draft several tokens ahead and the target model verifies every one, so they change speed and not the target
distribution. The default (`dflash2`) uses a separate small drafter that guesses 7 tokens per step. `SPEC=mtp` uses the
draft layer built into Qwen4, which guesses 2. It needs no second download, and is faster for prose from about 16 users
and for high-entropy text. Total tok/s with `SPEC=mtp` (180 W, `v2` kernels, 4-bit `W4A16`):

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
VISION=on MODEL=~/models/Qwen4-35B-A3B-FP8 DRAFT=~/models/Qwen4-35B-A3B-Dflash2 ./run.sh
```

The vision encoder stays in BF16 in all modes (including `w8a8`) and adds about 0.8 GB of GPU memory. Pictures use the
standard OpenAI `image_url` format. Measured with a new picture each time, one user, 10 runs (180 W):

| Picture | Tokens | Wait for the first token | Slowest of 10 |
|---|---:|---:|---:|
| 640x480 | 331 | 0.08 s | 0.09 s |
| 1280x720 | 911 | 0.18 s | 0.18 s |
| 1920x1080 | 2,071 | 0.41 s | 0.41 s |
| 3840x2160 | 8,191 | 2.7 s | 2.7 s |

With 32 users each sending a 1280x720 picture, it writes 954 tok/s in total, and answered 85 of 85 questions about
generated test pictures (small text up to 4K, shape counts, bar charts, two pictures at once). Short videos (`video_url`)
also work: 8 of 8 on 4-30 second clips. `VISION=on` uses vLLM's Python frontend, because the Rust frontend can take
seconds to minutes to prepare a picture.

## Optional: FP8 KV cache

Set `KV=fp8` to roughly double KV capacity (~1.5M tokens on Official FP8 or ~2.7M tokens on 4-bit with `TABLE=cpu`;
`run.sh` adds `--block-size 2304` and keeps the DFlash2 draft cache in bf16). Checked with `MODE=lossless`: passed 9/9
smoke, 13/15 `quality_eval`, and 6/6 needle recalls at 54.5k and 166k tokens. It runs about 0.3 ms/step slower on decode
and ~9% slower on 32k cold prefill than `KV=bf16`, so `bf16` stays the default.

## Output quality

Checked side-by-side against unpatched Official `Qwen/Qwen4-35B-A3B-FP8` (Marlin) on 8 Dec 2026 (temperature 0, thinking
off):

- **20,049-token Python stdlib mean NLL (`tools/compare.py --nll`, `SPEC=none`):**
  - Unpatched Official FP8 (`Marlin`): **`0.3779`** (PPL `1.4592`, reference)
  - Official FP8 (`Humming` + 170HX `c=3/4` patch, `MODE=lossless`): **`0.3796`** (`+0.17%` PPL — identical untouched FP8
    weights & BF16 scales; pure BF16 multiply/accumulate order)
  - 4-bit `Tech2wild W4A16-FP8PLE` (unpatched): `0.3967` (`+1.90%` PPL)
  - 4-bit `W4A16-W8A8Attn` + `MODE=w8a8`: `0.4016` (`+2.40%` PPL)
- **60 multi-step word problems (`tools/compare.py`):** **`60/60`** on Official FP8 (`Marlin`), **`60/60`** on Official
  FP8 (`Humming` tuned), **`60/60`** on 4-bit `W4A16-W8A8Attn` (`w8a8`), `59/60` on unpatched `W4A16`.
- **15-task math/logic/JSON/tool/coding suite:** **`13/15`** on Official FP8 (`Humming` tuned) and 4-bit `w8a8` / `w8a16`
  / `lossless` (`12/15` on unpatched Official FP8 Marlin).
- **Teacher-forced logprob drift vs Official FP8 (`Marlin`, 160 prefixes across prose, Python, math, CUDA; top-20):**
  - Official FP8 (`Humming`): **96.9% top-1**, **100.0% top-5**, mean top-20 **KL 0.0181** (Python 0.0026, math 0.0022),
    `+0.08%` top-1 PPL.
  - 4-bit `W4A16` (unpatched): 95.0% top-1, 100.0% top-5, KL 0.0517 (Python 0.0295, math 0.0068).
  - 4-bit `W4A16-W8A8Attn` (`MODE=w8a8`): 93.8% top-1, 99.4% top-5, KL 0.0527 (Python 0.0206, math 0.0097).
- **Long-context needle recall:** **6/6** (3/3 at 54.5k tokens and 3/3 at 166k tokens across 10%, 50%, and 90% depth).
- **Smoke (`tools/smoke.py`) + Vision:** **9/9** text smoke passed on Official FP8 (`Humming`) and 4-bit (`w8a8`);
  **85/85** test images and **8/8** short videos passed with `VISION=on`.

## What the patches do

- **SM80 Humming FP8 MoE tuning (`fused_humming_moe.py` + `MOE_BACKEND=humming`):** vLLM's image bundles `humming-kernels`
  with full sm_80 FP8 `128x128` MoE support, but only auto-prioritizes Humming over Marlin on sm_90. Selecting
  `--kernel-config.moe_backend humming` unlocks **+9.2% cold prefill** and **+6–7% 1u decode** on Official FP8 with zero
  weight quantization; on 74-SM CMP 170HX cards (`num_sms == 74`), our override raises `num_ctas_per_sm` from `1` to
  `3/4` on decode (`8x128x64`, `sk=False`) and uses `64x256x64 c=2` on prefill chunks for another ~10% MoE gain (`+11.5%`
  8u prose over Marlin).
- **INT8-hybrid `lm_head` (`sm80_marlin_v3.py`, `qwen3_dflash2.py`, `dflash/utils.py`):** packs a single row-major INT8
  copy of `lm_head` (~486 MiB). For `M <= 32`, a custom sm_80 Triton weight-only `W8A16` kernel runs at up to 1.95x over
  BF16 (`cos = 0.99996`, no activation quantization). For `M > 32`, the exact same buffer dispatches to `cutlass_scaled_mm`
  INT8 tensor cores (`1.20x-1.58x` over BF16 up to `M = 512`). In `MODE=lossless` (default for Official FP8), this
  applies **only to the DFlash2 draft `lm_head`**; the target `lm_head` stays untouched BF16.
- **Selective Marlin W8A16 DFlash2 (`sm80_marlin_v3.py`):** packs only the 11 wide DFlash2 draft layers (`fc`,
  `gate_up_proj`, `down_proj`) to Marlin `uint8b128` (`cos = 0.99997`) on the fly at startup (~0.06 s) for `M <= 32/48`,
  keeping small shapes (`qkv_proj`, `o_proj`, conv projections) and larger batches on BF16 CuTe-DSL/Triton. Using W8
  instead of W4 preserves full prose draft acceptance length while cutting step latency — 100% lossless on target output.
- **Optional INT8 attention (`tools/make_w8a8_attn.py` or `MODE=w8a16`, 4-bit modes):** either offline W8A8 per-channel
  INT8 weights + dynamic token INT8 activations on the 80 `linear_attn`/`self_attn` projections (CUTLASS INT8 tensor
  cores), or on-the-fly weight-only Marlin `W8A16` for `M <= 48` (`MODE=w8a16`, untouched BF16 for `M > 48` and prefill).
- **Small BF16 matrix multiplies (`low_latency_gemm.py`, `_skinny_gemm.py`, `qwen3_dflash2.py`):** Hopper-only CuTe-DSL
  skinny GEMMs unlocked on sm_80 with chip-tuned tiles, plus split-K Triton tensor-core GEMMs for 5-128 rows.
- **Hyper-connections & shared expert (`hyperconnection.py`, `hc.py`, `hc_down_silu.py`, `_hc_down_silu_fma.py`,
  `model.py`):** fused sm_80 hyper-connection mixing/projections and fused shared-expert `gate_up_proj + silu_and_mul`.
- **Sparse attention (`qsa.py`):** dedicated sm_80 sparse prefill kernel plus exact dense causal fast-path for the first
  2,048 positions.
- **DFlash2 taps (`model.py`, `config.py`):** exposes the auxiliary hidden states a DFlash2 drafter reads from Qwen4.

`patches/sm80.diff` shows every change against the image's files.

## Limits

- One GPU; text only unless you set `VISION=on`.
- `run.sh` passes `--trust-remote-code`, so vLLM runs the Python files in the model folder (identical to Qwen's published
  files as of 4 Dec 2026).
- Made against the image build of 3 Dec 2026 (vLLM `0.1.dev26393+gf247de72b`). Expect to redo the patches when that
  image or upstream vLLM changes these files.

## Credits

- [Qwen](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8): official `Qwen4-35B-A3B` FP8 weights.
- [Tech2wild](https://huggingface.co/Tech2wild/Qwen4-35B-A3B-W4A16-FP8PLE): optional 4-bit group-32 MSE routed-expert
  weights, and the patch connecting a DFlash2 drafter to this model.
- [RadixArk](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2): the DFlash2 drafter. Its page lists no licence, so
  it is not part of this repository.

## Licence

Apache-2.0, see `LICENSE`. Modified files under `patches/vllm/` keep their upstream Apache-2.0 SPDX headers; `NOTICE`
lists every changed and added file. Model weights are not part of this repository; Qwen4-35B-A3B is released by Qwen
under Apache-2.0.
