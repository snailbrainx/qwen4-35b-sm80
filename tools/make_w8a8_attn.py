#!/usr/bin/env python3
"""Quantize the 80 attention projections of Tech2wild/Qwen4-35B-A3B-W4A16-FP8PLE to W8A8 INT8.

Hardlinks the 29 untouched shards (routed experts, vision encoder, PLE table, embeddings, lm_head)
and rewrites only the 5 shards containing linear_attn and self_attn weights (~2.5 GB extra disk,
~15 seconds on CPU).

  python3 tools/make_w8a8_attn.py ~/models/Qwen4-35B-A3B-W4A16-FP8PLE ~/models/Qwen4-35B-A3B-W4A16-W8A8Attn-FP8PLE
"""

import json
import os
import re
import shutil
import sys
import time
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

ATTN_RE = re.compile(
    r".*\.layers\.\d+\.("
    r"linear_attn\.(in_proj_qkv|in_proj_z|in_proj_qkvz|out_proj)"
    r"|self_attn\.(q_proj|k_proj|v_proj|qkv_proj|o_proj|indexer\.index_qk_proj)"
    r")\.weight$"
)


def quantize_per_channel_int8(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, float]:
    wf = w.float()
    scale = (wf.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8) / 127.0).to(torch.float32)
    q = torch.round(wf / scale).clamp(-127, 127).to(torch.int8)
    deq = q.float() * scale
    cos = torch.nn.functional.cosine_similarity(wf.flatten(), deq.flatten(), dim=0).item()
    return q.contiguous(), scale.contiguous(), cos


def main() -> None:
    if len(sys.argv) != 3:
        print(f"Usage: {sys.argv[0]} <src_w4a16_dir> <dst_w8a8attn_dir>", file=sys.stderr)
        sys.exit(2)

    src = Path(sys.argv[1]).resolve()
    dst = Path(sys.argv[2]).resolve()
    if src == dst:
        print("Source and destination directories must differ.", file=sys.stderr)
        sys.exit(2)
    if not (src / "config.json").is_file() or not (src / "model.safetensors.index.json").is_file():
        print(f"Missing config.json or model.safetensors.index.json in {src}", file=sys.stderr)
        sys.exit(2)

    t0 = time.perf_counter()
    dst.mkdir(parents=True, exist_ok=True)

    index = json.loads((src / "model.safetensors.index.json").read_text())
    weight_map: dict[str, str] = index["weight_map"]

    affected_shards = sorted({shard for name, shard in weight_map.items() if ATTN_RE.match(name)})
    if not affected_shards:
        print("No matching attention projections found in source index.", file=sys.stderr)
        sys.exit(1)

    # Copy small metadata files and hardlink untouched shards.
    for entry in sorted(src.iterdir()):
        target = dst / entry.name
        if target.exists() or target.is_symlink():
            target.unlink()
        if entry.name in ("config.json", "model.safetensors.index.json") or entry.name in affected_shards:
            continue
        if entry.suffix == ".safetensors":
            try:
                os.link(entry, target)
            except OSError:
                shutil.copy2(entry, target)
        elif entry.is_file():
            shutil.copy2(entry, target)

    new_weight_map = dict(weight_map)
    min_cos = 1.0
    cos_sum = 0.0
    q_count = 0

    for shard_name in affected_shards:
        tensors = load_file(str(src / shard_name), device="cpu")
        out_tensors: dict[str, torch.Tensor] = {}
        for name, tensor in tensors.items():
            if ATTN_RE.match(name):
                q, scale, cos = quantize_per_channel_int8(tensor)
                scale_name = name[: -len(".weight")] + ".weight_scale"
                out_tensors[name] = q
                out_tensors[scale_name] = scale
                new_weight_map[scale_name] = shard_name
                min_cos = min(min_cos, cos)
                cos_sum += cos
                q_count += 1
            else:
                out_tensors[name] = tensor
        save_file(out_tensors, str(dst / shard_name))
        print(f"wrote {shard_name} ({len(out_tensors)} tensors)")

    if q_count == 0 or min_cos < 0.999:
        print(f"Self-test failed: quantized={q_count}, min_cos={min_cos:.6f}", file=sys.stderr)
        sys.exit(1)

    # Update index.json
    new_index = dict(index)
    new_index["weight_map"] = new_weight_map
    (dst / "model.safetensors.index.json").write_text(json.dumps(new_index, indent=2) + "\n")

    # Update config.json quantization_config to compressed-tensors mixed-precision
    cfg = json.loads((src / "config.json").read_text())
    qc = cfg.get("quantization_config") or {}
    groups = qc.get("config_groups") or {}
    if "group_0" not in groups:
        print("Expected group_0 (routed experts) in source quantization_config.", file=sys.stderr)
        sys.exit(1)

    groups["group_1"] = {
        "targets": [
            r"re:.*\.linear_attn\.(in_proj_qkv|in_proj_z|in_proj_qkvz|out_proj)$",
            r"re:.*\.self_attn\.(q_proj|k_proj|v_proj|qkv_proj|o_proj|indexer\.index_qk_proj)$",
        ],
        "weights": {
            "num_bits": 8,
            "type": "int",
            "symmetric": True,
            "strategy": "channel",
            "group_size": None,
            "dynamic": False,
            "actorder": None,
            "observer": "minmax",
        },
        "input_activations": {
            "num_bits": 8,
            "type": "int",
            "symmetric": True,
            "strategy": "token",
            "group_size": None,
            "dynamic": True,
            "observer": None,
        },
        "output_activations": None,
        "format": "int-quantized",
    }
    qc["format"] = "mixed-precision"
    qc["config_groups"] = groups
    qc["ignore"] = [
        "lm_head",
        r"re:.*embed_tokens.*",
        r"re:.*visual.*",
        r"re:.*shared_expert.*",
        r"re:.*linear_attn\.(conv1d|norm|in_proj_a|in_proj_b|in_proj_ba).*",
        r"re:.*self_attn\.(q_norm|k_norm|indexer\.q_layernorm|indexer\.k_layernorm).*",
        r"re:.*hyper_connection.*",
        r"re:.*ple.*",
        r"re:.*mtp.*",
        r"re:.*gate$",
    ]
    cfg["quantization_config"] = qc
    (dst / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")

    dt = time.perf_counter() - t0
    print(
        f"Done in {dt:.1f}s: quantized {q_count} attention tensors across {len(affected_shards)} shards "
        f"(min_cos={min_cos:.6f}, mean_cos={cos_sum / q_count:.6f}) -> {dst}"
    )


if __name__ == "__main__":
    main()
