# Qwen4-35B-A3B on Ampere (sm_80)

Patches that make [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) run faster on NVIDIA Ampere GPUs with
vLLM, and a script to serve it on one GPU with the full 262k context: 290 tok/s on prose, 518 on code and 646 on lists for one
user, and up to 4,293 tok/s in total for 32.

The model is served by vLLM's own image `vllm/vllm-openai:qwen4`, which already runs on sm_80. This repository mounts ten
patched files over it: faster kernels for this chip, and support for a DFlash2 drafter. The image itself is not modified.

Tested on an NVIDIA CMP 170HX: a GA100 (the A100's chip), sm_80, 64 GB, power-capped at 180 W. It should behave the same on
an A100 (also sm_80), but that is untested.

## Quick start

You need one sm_80 GPU with 64 GB, Docker with the NVIDIA runtime, and about 25 GB of free system RAM.

```bash
# 1. the model: 4-bit experts, the rest as Qwen published it (about 46 GB)
hf download Tech2wild/Qwen4-35B-A3B-W4A16-FP8PLE --local-dir ~/models/Qwen4-35B-A3B-W4A16-FP8PLE
# 2. the drafter (0.8 GB)
hf download RadixArk/Qwen4-35B-A3B-Dflash2 --local-dir ~/models/Qwen4-35B-A3B-Dflash2
# 3. serve it on GPU 0, port 8000
MODEL=~/models/Qwen4-35B-A3B-W4A16-FP8PLE DRAFT=~/models/Qwen4-35B-A3B-Dflash2 ./run.sh
# 4. ask it something
curl -s localhost:8000/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "qwen4-35b",
  "messages": [{"role": "user", "content": "Write a haiku about GPUs."}],
  "chat_template_kwargs": {"enable_thinking": false}}'
```

The first start takes about 5 minutes. Compiled kernels are cached in `~/.cache/qwen4-sm80`. A few more compile the first
time they meet a new prompt length or number of users, so run a benchmark twice and keep the second result.

Thinking is on by default. `"chat_template_kwargs": {"enable_thinking": false}` turns it off.

`run.sh` takes its settings from environment variables:

| Variable | Default | Meaning |
|---|---|---|
| `MODEL` | (required) | the downloaded model folder |
| `DRAFT` | (required for `dflash2`) | the downloaded drafter folder |
| `SPEC` | `dflash2` | how tokens are drafted: `dflash2`, `mtp` (Qwen's built-in draft layer, no second download) or `none` |
| `GPU` | `0` | GPU index or UUID |
| `PORT` / `BIND` | `8000` / `127.0.0.1` | where the OpenAI-compatible API listens. There is no API key, so only bind to `0.0.0.0` on a trusted network |
| `TABLE` | `cpu` | where the 20.5 GB n-gram table lives: `cpu` (system RAM), `gpu` (no system RAM, about half the KV cache) or `disk` (untested here) |
| `LEN` | `262144` | context length |
| `BATCH` | `8192` | prompt tokens per prefill chunk |
| `SEQS` | `64` | requests served at once |
| `UTIL` | `0.97` | share of GPU memory vLLM may take; lower it if the GPU also drives a display or runs anything else |
| `CACHE` | `~/.cache/qwen4-sm80` | compiled kernels |
| `IMAGE` | the tested build, pinned by digest | the patches replace whole files of that build |
| `NAME` | `qwen4-sm80` | container name, to run several at once |

Any extra arguments are passed to `vllm serve`.

## DFlash2 or MTP?

Both draft several tokens ahead, and the model checks every one of them, so they change the speed and not the model.

- **`SPEC=dflash2`** (default): a separate small model guesses 7 tokens a step. Much faster on lists and code at any number
  of users, and on prose for up to about 4.
- **`SPEC=mtp`**: Qwen's own draft layer guesses 2 tokens a step. Faster on prose from about 8 users, and on text that is hard to
  predict.

## Results

One CMP 170HX at 180 W, PCIe Gen2 x16, 4 Dec 2026, thinking off. Each server first ran a throwaway pass of every test.

**Writing, total tok/s over all users**

| Users at once | Lists, DFlash2 | Lists, MTP | Code, DFlash2 | Code, MTP | Prose, DFlash2 | Prose, MTP |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | **646** | 270 | **518** | 269 | **290** | 235 |
| 2 | **1,073** | 473 | **868** | 456 | **463** | 405 |
| 4 | **1,864** | 827 | **1,225** | 717 | **833** | 663 |
| 8 | **2,671** | 1,460 | **1,744** | 1,186 | 1,108 | **1,130** |
| 16 | **3,447** | 2,212 | **2,338** | 1,776 | 1,465 | **1,719** |
| 32 | **4,293** | 2,964 | **2,928** | 2,374 | 1,821 | **2,310** |

Lists are "count from 1 to 200", code is one Python task per user, prose is an explanation of hash maps: 400 tokens at
temperature 0, median of 5 runs. With 32 users the slowest first token took 0.2-0.3 s. Runs vary by about 5% on most rows and
up to 15% on code.

**Harder text**: 1k-token prompts of random words, temperature 0.7, total tok/s

| Users at once | 2 | 4 | 8 | 16 | 32 |
|---|---:|---:|---:|---:|---:|
| DFlash2 | 256 | 431 | 575 | 721 | 892 |
| MTP | **305** | **483** | **772** | **1,112** | **1,373** |

**Reading a prompt, one user**

| Prompt length | 8k | 32k | 65k | 131k | 262k |
|---|---:|---:|---:|---:|---:|
| DFlash2, tok/s | 11,095 | 10,481 | 10,301 | 10,028 | 9,524 |
| DFlash2, wait for the first token | 0.7 s | 3.1 s | 6.4 s | 13.1 s | 27.5 s |
| MTP, tok/s | 10,916 | 10,052 | 9,883 | 9,579 | 9,122 |

Writing after a long prompt stays level: 168-179 tok/s (DFlash2) and 186-199 (MTP) from 1k to 262k tokens of context.
The KV cache holds 1.34 million tokens with DFlash2 and 1.40 million with MTP, about five full 262k contexts.

**Against the image without patches** (one MTP draft token, 90% of GPU memory, the same card model and tests)

| | Unpatched | MTP | **DFlash2** |
|---|---:|---:|---:|
| One user: lists / code / prose | 195 / 192 / 180 | 270 / 269 / 235 | **646 / 518 / 290** |
| 8 users: lists / code / prose | 1,144 / 955 / 970 | 1,460 / 1,186 / 1,130 | **2,671 / 1,744 / 1,108** |
| Reading 32k / 262k tokens | 9,851 / 8,914 | 10,052 / 9,122 | **10,481 / 9,524** |

## Output quality

The patches change how the maths is computed, not the weights. Checked on 4 Dec 2026 against the unpatched image, with the same
weights and thinking off:

- Mean negative log-likelihood over 20,049 tokens of fixed text: 0.3965 patched, 0.3961 unpatched (both without speculation).
- 60 multi-step word problems: 60 correct unpatched, with DFlash2 and with MTP.
- Codes hidden in 54k- and 166k-token prompts: 6 of 6 recalled (DFlash2).
- Greedy replies are not identical, but the unpatched image does not repeat its own replies either (4 of 28 the same on a second
  run, against 2 of 28 for patched and unpatched). `tools/compare.py` runs these comparisons, `tools/smoke.py` a quick check.

These compare the patches, not the 4-bit weights with the original model.

## What the patches do

- **Small matrix multiplies**: the image's low-latency kernels were Hopper-only and now run on sm_80, with tiles tuned for this
  chip, plus Triton kernels for 5-128 rows, used by both the model and the drafter (`low_latency_gemm.py`,
  `_skinny_gemm.py`, `qwen3_dflash2.py`).
- **Hyper-connections**: the mixing and projection kernels run fused on sm_80 (`hyperconnection.py`, `hc.py`,
  `hc_down_silu.py`, `_hc_down_silu_fma.py`).
- **Shared expert**: its gate/up projection and activation are one step instead of two (`model.py`).
- **Sparse attention**: a separate prefill kernel for this chip, and exact dense attention for the first 2,048 positions, where
  the sparse selection would keep every block anyway (`qsa.py`).
- **DFlash2**: vLLM can read the hidden states a DFlash2 drafter needs from this model (`model.py`, `config.py`).

`patches/sm80.diff` shows every change against the image's files.

## Limits

- Text only (`--language-model-only`), and one GPU.
- The KV cache is bf16. The FP8 KV cache has not been tested with this repository.
- `run.sh` passes `--trust-remote-code`, so vLLM runs the Python files in the model folder. On 4 Dec 2026 they were identical to
  the ones Qwen publishes.
- Made against the image build of 3 Dec 2026 (vLLM `0.1.dev26393+gf247de72b`). Expect to redo the patches when that image or
  upstream vLLM changes these files.

## Credits

- [Tech2wild](https://github.com/tonyd2wild/Qwen4-35B-A3B-RTX3090): the 4-bit weights, and the patch that connects a DFlash2
  drafter to this model.
- [RadixArk](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2): the DFlash2 drafter. Its page lists no licence, so it is not
  part of this repository.

## Licence

Apache-2.0, see `LICENSE`. The files under `patches/vllm/` are modified copies of vLLM source (Apache-2.0, copyright the vLLM
contributors), and their SPDX headers are kept. `NOTICE` lists what was changed. The model weights are not part of this
repository; Qwen4-35B-A3B is released by Qwen under Apache-2.0.
