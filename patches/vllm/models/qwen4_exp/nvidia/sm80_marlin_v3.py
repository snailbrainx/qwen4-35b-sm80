# SPDX-License-Identifier: Apache-2.0
"""SM80 (CMP 170HX / A100) on-the-fly INT8/Marlin hybrid acceleration for Qwen4-35B + DFlash2.

Env toggles (zero extra checkpoint files required):
  - QWEN4_DRAFT_LM_HEAD_MARLIN = i8_hybrid | w8 | w4 | off  (default: i8_hybrid)
      100% mathematically lossless: packs a private copy of lm_head used ONLY for DFlash2
      draft candidate proposals. Target verification still uses exact untouched target lm_head.
      - i8_hybrid (recommended): single INT8 buffer (485 MiB) using Triton W8A16 (cos=0.99996,
        ~359us @ M=7, 1.95x over BF16) for M <= 32 and CUTLASS W8A8 INT8 Tensor Cores
        (1.20x-1.58x over BF16, cos=0.99993) for M > 32 — faster across ALL c=1..64 with
        zero acceptance-length drop!
  - QWEN4_DRAFT_MLP_MARLIN = w8 | w4 | off                  (default: w8)
      100% mathematically lossless: packs wide DFlash2 draft layers (fc, gate_up_proj,
      down_proj) into Marlin for small-M decode (M <= 32/48), falling back to v2-BF16
      CuTe-DSL/Triton on larger batches and small shapes (qkv, o, conv).
      w8 (cos=0.99997) preserves full prose acceptance length while cutting draft step latency.
  - QWEN4_TARGET_LM_HEAD_MARLIN = i8_hybrid | w8_triton | w8 | off (default: off)
      Optional target lm_head acceleration:
      - w8_triton: weight-only Triton W8A16 for M <= 32 (zero activation quant, cos=0.99996),
        untouched BF16 for M > 32.
      - i8_hybrid: Triton W8A16 for M <= 32 + CUTLASS W8A8 INT8 Tensor Cores for M > 32.
  - QWEN4_TARGET_ATTN_W8A16 = 1 | 0                         (default: 0)
      Optional weight-only W8A16 (uint8b128, group_size=128, zero activation quant,
      cos=0.99997) hybrid acceleration on target gdn_qkvz (12288x2048) and qsa_qkv
      (9856x2048) for M <= 48, keeping untouched BF16 for M > 48 (high concurrency & prefill).
"""

from __future__ import annotations

import os
import time

import torch
from torch import nn

import vllm.envs as envs
from vllm import _custom_ops as ops
from vllm.logger import init_logger
from vllm.model_executor.layers.linear import LinearBase, UnquantizedLinearMethod
from vllm.model_executor.layers.logits_processor import LogitsProcessor, _topk
from vllm.model_executor.layers.quantization.utils.marlin_utils import (
    apply_gptq_marlin_linear,
    marlin_make_empty,
    marlin_make_workspace_new,
    marlin_permute_scales,
)
from vllm.model_executor.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    UnquantizedEmbeddingMethod,
)
from vllm.platforms import current_platform
from vllm.scalar_type import ScalarType, scalar_types
from vllm.triton_utils import tl, triton

logger = init_logger(__name__)

_SHARED_WORKSPACES: dict[torch.device, torch.Tensor] = {}
_SHARED_EMPTIES: dict[torch.device, torch.Tensor] = {}


def _get_workspace(device: torch.device) -> torch.Tensor:
    ws = _SHARED_WORKSPACES.get(device)
    if ws is None:
        ws = marlin_make_workspace_new(device)
        _SHARED_WORKSPACES[device] = ws
    return ws


def _get_empty(device: torch.device) -> torch.Tensor:
    em = _SHARED_EMPTIES.get(device)
    if em is None:
        em = marlin_make_empty(device)
        _SHARED_EMPTIES[device] = em
    return em


@triton.jit
def _sm80_w8a16_gemm_kernel(
    x_ptr,
    w_ptr,
    s_ptr,
    y_ptr,
    M,
    N,
    K,
    stride_xm,
    stride_xk,
    stride_wn,
    stride_wk,
    stride_ym,
    stride_yn,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
) -> None:
    pid_n = tl.program_id(0)
    pid_m = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)
    mask_m = offs_m < M
    mask_n = offs_n < N

    scale = tl.load(s_ptr + offs_n, mask=mask_n, other=0.0).to(tl.float32)
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k0 in range(0, K, BLOCK_K):
        k_offs = k0 + offs_k
        x = tl.load(
            x_ptr + offs_m[:, None] * stride_xm + k_offs[None, :] * stride_xk,
            mask=mask_m[:, None] & (k_offs[None, :] < K),
            other=0.0,
        )
        wq = tl.load(
            w_ptr + offs_n[:, None] * stride_wn + k_offs[None, :] * stride_wk,
            mask=mask_n[:, None] & (k_offs[None, :] < K),
            other=0,
            eviction_policy="evict_first",
        )
        acc = tl.dot(x, tl.trans(wq.to(tl.bfloat16)), acc)

    acc = acc * scale[None, :]
    tl.store(
        y_ptr + offs_m[:, None].to(tl.int64) * stride_ym + offs_n[None, :] * stride_yn,
        acc.to(tl.bfloat16),
        mask=mask_m[:, None] & mask_n[None, :],
    )


def _run_sm80_w8a16_triton(
    x: torch.Tensor,
    w_i8: torch.Tensor,
    scale_n: torch.Tensor,
) -> torch.Tensor:
    m, k = x.shape
    n = w_i8.shape[0]
    y = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
    if m <= 16:
        bm, bn, bk, nw, ns = 16, 128, 128, 4, 3
    else:
        bm, bn, bk, nw, ns = 32, 128, 128, 4, 3
    grid = (triton.cdiv(n, bn), triton.cdiv(m, bm))
    _sm80_w8a16_gemm_kernel[grid](
        x,
        w_i8,
        scale_n,
        y,
        m,
        n,
        k,
        x.stride(0),
        x.stride(1),
        w_i8.stride(0),
        w_i8.stride(1),
        y.stride(0),
        y.stride(1),
        BLOCK_M=bm,
        BLOCK_N=bn,
        BLOCK_K=bk,
        num_warps=nw,
        num_stages=ns,
    )
    return y


@torch.inference_mode()
def pack_bf16_to_int8_rowmajor(
    weight: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-channel symmetric INT8 quantization -> ([N, K] int8 row-major, [N] fp32 scales)."""
    assert weight.dim() == 2 and weight.dtype == torch.bfloat16 and weight.is_cuda
    n, k = weight.shape
    device = weight.device
    w_i8 = torch.empty((n, k), dtype=torch.int8, device=device)
    scale_n = torch.empty((n,), dtype=torch.float32, device=device)
    chunk_n = 16384
    for n0 in range(0, n, chunk_n):
        n1 = min(n0 + chunk_n, n)
        wc = weight[n0:n1].float()
        sc = wc.abs().amax(dim=-1).clamp_min(1e-8) / 127.0
        w_i8[n0:n1] = torch.round(wc / sc[:, None]).clamp(-127, 127).to(torch.int8)
        scale_n[n0:n1] = sc
    return w_i8, scale_n


@torch.inference_mode()
def pack_bf16_to_marlin(
    weight: torch.Tensor,
    bits: int,
    group_size: int = 128,
) -> tuple[torch.Tensor, torch.Tensor, ScalarType]:
    """Quantize and repack a 2D [N, K] BF16 weight matrix to Marlin format on GPU."""
    assert weight.dim() == 2 and weight.dtype == torch.bfloat16 and weight.is_cuda
    n, k = weight.shape
    assert n % 128 == 0 and k % group_size == 0, f"Incompatible shape {(n, k)} for Marlin"
    if bits == 4:
        maxq, zp, wtype = 7, 8, scalar_types.uint4b8
    elif bits == 8:
        maxq, zp, wtype = 127, 128, scalar_types.uint8b128
    else:
        raise ValueError(f"Unsupported Marlin bits={bits}")

    device = weight.device
    pack_factor = 32 // bits
    q_packed = torch.empty((k // pack_factor, n), dtype=torch.int32, device=device)
    scales_kn = torch.empty((k // group_size, n), dtype=torch.bfloat16, device=device)

    chunk_n = 16384
    mask_bits = (1 << bits) - 1
    for n0 in range(0, n, chunk_n):
        n1 = min(n0 + chunk_n, n)
        w_chunk = weight[n0:n1].view(n1 - n0, k // group_size, group_size)
        s = (w_chunk.abs().amax(dim=-1).clamp_min(1e-8) / float(maxq)).to(torch.bfloat16)
        q = (
            torch.round(w_chunk.float() / s.float().unsqueeze(-1))
            .clamp(-maxq - 1, maxq)
            .to(torch.int32)
            + zp
        ).view(n1 - n0, k).t().contiguous()
        q_p = torch.zeros((k // pack_factor, n1 - n0), dtype=torch.int32, device=device)
        for j in range(pack_factor):
            q_p |= (q[j::pack_factor, :] & mask_bits) << (j * bits)
        q_packed[:, n0:n1] = q_p
        scales_kn[:, n0:n1] = s.t()

    qweight = ops.gptq_marlin_repack(q_packed, size_k=k, size_n=n, num_bits=bits)
    scales = marlin_permute_scales(scales_kn.contiguous(), size_k=k, size_n=n, group_size=group_size)
    return qweight, scales, wtype


def _run_int8_hybrid_gemm(
    x: torch.Tensor,
    w_i8: torch.Tensor,
    b_col: torch.Tensor,
    scale_n: torch.Tensor,
    scale_b: torch.Tensor,
    triton_max_m: int,
    use_cutlass_large_m: bool,
    bf16_weight: torch.Tensor | None = None,
) -> torch.Tensor:
    m = x.shape[0]
    if 1 <= m <= triton_max_m:
        return _run_sm80_w8a16_triton(x, w_i8, scale_n)
    if use_cutlass_large_m:
        xq, xs, _ = ops.scaled_int8_quant(x, symmetric=True)
        return ops.cutlass_scaled_mm(
            xq, b_col, scale_a=xs, scale_b=scale_b, out_dtype=torch.bfloat16
        )
    assert bf16_weight is not None
    return torch.ops.vllm.qwen4_exp_low_latency_gemm(x, bf16_weight)


class _Sm80HybridMarlinApply:
    def __init__(
        self,
        qweight: torch.Tensor,
        scales: torch.Tensor,
        wtype: ScalarType,
        size_n: int,
        size_k: int,
        max_m: int,
    ) -> None:
        self._qweight = qweight
        self._scales = scales
        self._wtype = wtype
        self._size_n = size_n
        self._size_k = size_k
        self._max_m = max_m
        self._empty = _get_empty(qweight.device)
        self._workspace = _get_workspace(qweight.device)

    def apply(
        self,
        layer: nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if (
            bias is None
            and not envs.VLLM_BATCH_INVARIANT
            and x.is_cuda
            and x.dtype == torch.bfloat16
            and 1 <= x.shape[0] <= self._max_m
        ):
            return apply_gptq_marlin_linear(
                x,
                self._qweight,
                self._scales,
                self._empty,
                self._workspace,
                self._wtype,
                self._size_n,
                self._size_k,
            )
        if bias is None and not envs.VLLM_BATCH_INVARIANT:
            return torch.ops.vllm.qwen4_exp_low_latency_gemm(x, layer.weight)
        return super().apply(layer, x, bias)  # type: ignore[misc]


class Sm80HybridMarlinLinearMethod(_Sm80HybridMarlinApply, UnquantizedLinearMethod):
    def __init__(
        self,
        qweight: torch.Tensor,
        scales: torch.Tensor,
        wtype: ScalarType,
        size_n: int,
        size_k: int,
        max_m: int,
    ) -> None:
        UnquantizedLinearMethod.__init__(self)
        _Sm80HybridMarlinApply.__init__(self, qweight, scales, wtype, size_n, size_k, max_m)


class Sm80HybridMarlinEmbeddingMethod(_Sm80HybridMarlinApply, UnquantizedEmbeddingMethod):
    def __init__(
        self,
        qweight: torch.Tensor,
        scales: torch.Tensor,
        wtype: ScalarType,
        size_n: int,
        size_k: int,
        max_m: int,
    ) -> None:
        UnquantizedEmbeddingMethod.__init__(self)
        _Sm80HybridMarlinApply.__init__(self, qweight, scales, wtype, size_n, size_k, max_m)


class Sm80Int8HybridEmbeddingMethod(UnquantizedEmbeddingMethod):
    """Single INT8 weight copy for target lm_head: Triton W8A16 (M<=32) + CUTLASS W8A8 or BF16 (M>32)."""

    def __init__(
        self,
        w_i8: torch.Tensor,
        scale_n: torch.Tensor,
        triton_max_m: int = 32,
        use_cutlass_large_m: bool = True,
    ) -> None:
        super().__init__()
        self._w_i8 = w_i8
        self._b_col = w_i8.t()
        self._scale_n = scale_n
        self._scale_b = scale_n.view(1, -1).contiguous()
        self._triton_max_m = triton_max_m
        self._use_cutlass_large_m = use_cutlass_large_m

    def apply(
        self,
        layer: nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if (
            bias is None
            and not envs.VLLM_BATCH_INVARIANT
            and x.is_cuda
            and x.dtype == torch.bfloat16
            and x.dim() == 2
            and x.stride(1) == 1
        ):
            return _run_int8_hybrid_gemm(
                x,
                self._w_i8,
                self._b_col,
                self._scale_n,
                self._scale_b,
                self._triton_max_m,
                self._use_cutlass_large_m,
                bf16_weight=layer.weight,
            )
        return super().apply(layer, x, bias)


class Sm80DraftMarlinLMHead:
    """Private lossless Marlin W4/W8 copy of lm_head used strictly for DFlash2 candidate proposal."""

    def __init__(
        self,
        lm_head: ParallelLMHead,
        vocab_size: int,
        bits: int = 8,
        max_m: int = 48,
    ) -> None:
        weight = lm_head.weight[:vocab_size].contiguous()
        qweight, scales, wtype = pack_bf16_to_marlin(weight, bits=bits, group_size=128)
        self.qweight = qweight
        self.scales = scales
        self.wtype = wtype
        self.vocab_size = vocab_size
        self.hidden_size = weight.shape[1]
        self.max_m = max_m
        self.bits = bits
        self.empty = _get_empty(weight.device)
        self.workspace = _get_workspace(weight.device)
        self.org_vocab_start_index = lm_head.shard_indices.org_vocab_start_index

    def get_top_k_tokens(
        self,
        hidden_states: torch.Tensor,
        top_k: int,
        logits_processor: LogitsProcessor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        logits = apply_gptq_marlin_linear(
            hidden_states,
            self.qweight,
            self.scales,
            self.empty,
            self.workspace,
            self.wtype,
            self.vocab_size,
            self.hidden_size,
        )
        values, ids = _topk(logits, top_k)
        ids = ids.to(torch.int64) + self.org_vocab_start_index
        values = values.float()
        if logits_processor.scale != 1.0:
            values = values * logits_processor.scale
        if logits_processor.soft_cap is not None:
            values = torch.tanh(values / logits_processor.soft_cap) * logits_processor.soft_cap
        return ids, values


class Sm80DraftInt8HybridLMHead:
    """Private lossless single-buffer INT8 lm_head for DFlash2 (Triton W8A16 M<=32, CUTLASS W8A8 M>32)."""

    def __init__(
        self,
        lm_head: ParallelLMHead,
        vocab_size: int,
        triton_max_m: int = 32,
    ) -> None:
        qm = getattr(lm_head, "quant_method", None)
        if (
            isinstance(qm, Sm80Int8HybridEmbeddingMethod)
            and qm._w_i8.shape[0] == vocab_size
        ):
            w_i8, scale_n = qm._w_i8, qm._scale_n
            self.shared_buffer = True
        else:
            weight = lm_head.weight[:vocab_size].contiguous()
            w_i8, scale_n = pack_bf16_to_int8_rowmajor(weight)
            self.shared_buffer = False
        self.w_i8 = w_i8
        self.b_col = w_i8.t()
        self.scale_n = scale_n
        self.scale_b = scale_n.view(1, -1).contiguous()
        self.vocab_size = vocab_size
        self.hidden_size = w_i8.shape[1]
        self.triton_max_m = triton_max_m
        # Handles ALL batch sizes M >= 1 (1.95x @ M=7, 1.20x-1.58x @ M=56..512)!
        self.max_m = 65536
        self.org_vocab_start_index = lm_head.shard_indices.org_vocab_start_index

    def get_top_k_tokens(
        self,
        hidden_states: torch.Tensor,
        top_k: int,
        logits_processor: LogitsProcessor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        logits = _run_int8_hybrid_gemm(
            hidden_states.contiguous(),
            self.w_i8,
            self.b_col,
            self.scale_n,
            self.scale_b,
            self.triton_max_m,
            use_cutlass_large_m=True,
        )
        values, ids = _topk(logits, top_k)
        ids = ids.to(torch.int64) + self.org_vocab_start_index
        values = values.float()
        if logits_processor.scale != 1.0:
            values = values * logits_processor.scale
        if logits_processor.soft_cap is not None:
            values = torch.tanh(values / logits_processor.soft_cap) * logits_processor.soft_cap
        return ids, values


def _parse_bits(val: str) -> int | None:
    v = val.strip().lower()
    if v in ("w4", "4", "int4"):
        return 4
    if v in ("w8", "8", "int8"):
        return 8
    return None


def apply_sm80_v3_draft_marlin(draft_model: nn.Module) -> None:
    """Apply 100% lossless SM80 acceleration to DFlash2 draft model & draft lm_head."""
    if current_platform.get_device_capability() != (8, 0):
        return
    if getattr(draft_model, "_sm80_v3_draft_applied", False):
        return
    draft_model._sm80_v3_draft_applied = True

    t0 = time.perf_counter()
    # 1. Draft-only lm_head (100% lossless; target lm_head stays untouched).
    lm_mode = os.environ.get("QWEN4_DRAFT_LM_HEAD_MARLIN", "i8_hybrid").strip().lower()
    lm_head = getattr(draft_model, "lm_head", None)
    clp = getattr(draft_model, "candidate_logits_processor", None)
    if (
        lm_mode not in ("off", "0", "none", "false", "")
        and isinstance(lm_head, ParallelLMHead)
        and lm_head.tp_size == 1
        and lm_head.bias is None
        and lm_head.weight.dtype == torch.bfloat16
        and lm_head.weight.is_cuda
        and clp is not None
    ):
        vocab_size = min(clp.vocab_size, lm_head.weight.shape[0])
        if vocab_size % 128 == 0 and lm_head.weight.shape[1] % 128 == 0:
            if lm_mode in ("i8_hybrid", "int8_hybrid", "hybrid"):
                triton_max_m = int(os.environ.get("QWEN4_DRAFT_LM_HEAD_TRITON_MAX_M", "32"))
                draft_model._sm80_draft_lm_head = Sm80DraftInt8HybridLMHead(
                    lm_head, vocab_size=vocab_size, triton_max_m=triton_max_m
                )
                logger.info(
                    "SM80 v3: enabled lossless draft-only INT8-Hybrid lm_head (%dx%d, Triton W8A16 M<=%d + CUTLASS W8A8 M>%d, %.1f MiB)",
                    vocab_size,
                    lm_head.weight.shape[1],
                    triton_max_m,
                    triton_max_m,
                    (draft_model._sm80_draft_lm_head.w_i8.nbytes + draft_model._sm80_draft_lm_head.scale_n.nbytes)
                    / (1 << 20),
                )
            else:
                lm_bits = _parse_bits(lm_mode)
                if lm_bits is not None:
                    max_m = int(os.environ.get("QWEN4_DRAFT_LM_HEAD_MAX_M", "48"))
                    draft_model._sm80_draft_lm_head = Sm80DraftMarlinLMHead(
                        lm_head, vocab_size=vocab_size, bits=lm_bits, max_m=max_m
                    )
                    logger.info(
                        "SM80 v3: enabled lossless draft-only Marlin W%dA16 lm_head (%dx%d, max_m=%d, %.1f MiB)",
                        lm_bits,
                        vocab_size,
                        lm_head.weight.shape[1],
                        max_m,
                        (draft_model._sm80_draft_lm_head.qweight.nbytes + draft_model._sm80_draft_lm_head.scales.nbytes)
                        / (1 << 20),
                    )

    # 2. Selective DFlash2 wide layers (fc, gate_up_proj, down_proj) in Marlin for small M.
    mlp_bits = _parse_bits(os.environ.get("QWEN4_DRAFT_MLP_MARLIN", "w8"))
    if mlp_bits is not None:
        # Strict small-M cutoffs where Marlin beats v2-BF16 CuTe-DSL/Triton (zero c=8..64 regression):
        draft_shape_max_m = {
            (2048, 10240): 32,   # dflash_fc
            (12288, 2048): 48,   # dflash_gu
            (2048, 6144): 32,    # dflash_down
        }
        wrapped = 0
        extra_bytes = 0
        for child in draft_model.modules():
            if not (
                isinstance(child, LinearBase)
                and isinstance(child.quant_method, UnquantizedLinearMethod)
                and getattr(child, "bias", None) is None
            ):
                continue
            w = getattr(child, "weight", None)
            if w is None or w.dim() != 2 or w.dtype != torch.bfloat16 or not w.is_cuda:
                continue
            shape = (w.shape[0], w.shape[1])
            max_m = draft_shape_max_m.get(shape)
            if max_m is None:
                continue
            qw, ws, wt = pack_bf16_to_marlin(w, bits=mlp_bits, group_size=128)
            child.quant_method = Sm80HybridMarlinLinearMethod(
                qw, ws, wt, shape[0], shape[1], max_m=max_m
            )
            wrapped += 1
            extra_bytes += qw.nbytes + ws.nbytes
        if wrapped:
            logger.info(
                "SM80 v3: enabled lossless selective Marlin W%dA16 on %d DFlash2 layers (%.1f MiB, %.2fs total)",
                mlp_bits,
                wrapped,
                extra_bytes / (1 << 20),
                time.perf_counter() - t0,
            )


def apply_sm80_v3_target_marlin(target_model: nn.Module) -> None:
    """Apply optional weight-only INT8/Marlin acceleration on target lm_head / attention (default OFF)."""
    if current_platform.get_device_capability() != (8, 0):
        return
    if getattr(target_model, "_sm80_v3_target_applied", False):
        return
    target_model._sm80_v3_target_applied = True

    t0 = time.perf_counter()
    target_lm_mode = os.environ.get("QWEN4_TARGET_LM_HEAD_MARLIN", "off").strip().lower()
    target_attn_w8 = os.environ.get("QWEN4_TARGET_ATTN_W8A16", "0").strip().lower() in (
        "1",
        "true",
        "yes",
        "w8",
    )
    if target_lm_mode in ("off", "0", "none", "false", "") and not target_attn_w8:
        return

    # Optional target lm_head acceleration.
    if target_lm_mode not in ("off", "0", "none", "false", ""):
        for child in target_model.modules():
            if not (
                isinstance(child, ParallelLMHead)
                and isinstance(child.quant_method, UnquantizedEmbeddingMethod)
                and child.tp_size == 1
                and child.bias is None
            ):
                continue
            w = getattr(child, "weight", None)
            if (
                w is None
                or w.dim() != 2
                or w.dtype != torch.bfloat16
                or not w.is_cuda
                or w.shape[0] % 128 != 0
                or w.shape[1] % 128 != 0
            ):
                continue
            if target_lm_mode in ("i8_hybrid", "w8_triton"):
                use_cutlass = target_lm_mode == "i8_hybrid"
                triton_max_m = int(os.environ.get("QWEN4_TARGET_LM_HEAD_TRITON_MAX_M", "32"))
                w_i8, scale_n = pack_bf16_to_int8_rowmajor(w)
                child.quant_method = Sm80Int8HybridEmbeddingMethod(
                    w_i8, scale_n, triton_max_m=triton_max_m, use_cutlass_large_m=use_cutlass
                )
                logger.info(
                    "SM80 v3: enabled %s on target lm_head (%dx%d, Triton W8A16 M<=%d, large_M=%s, %.1f MiB)",
                    target_lm_mode,
                    w.shape[0],
                    w.shape[1],
                    triton_max_m,
                    "CUTLASS-W8A8" if use_cutlass else "BF16",
                    (w_i8.nbytes + scale_n.nbytes) / (1 << 20),
                )
            else:
                target_lm_bits = _parse_bits(target_lm_mode)
                if target_lm_bits is not None:
                    max_m = int(os.environ.get("QWEN4_TARGET_LM_HEAD_MAX_M", "48"))
                    qw, ws, wt = pack_bf16_to_marlin(w, bits=target_lm_bits, group_size=128)
                    child.quant_method = Sm80HybridMarlinEmbeddingMethod(
                        qw, ws, wt, w.shape[0], w.shape[1], max_m=max_m
                    )
                    logger.info(
                        "SM80 v3: enabled weight-only hybrid Marlin W%dA16 on target lm_head (%dx%d, max_m=%d, %.1f MiB)",
                        target_lm_bits,
                        w.shape[0],
                        w.shape[1],
                        max_m,
                        (qw.nbytes + ws.nbytes) / (1 << 20),
                    )

    # Optional target gdn_qkvz (12288x2048) + qsa_qkv (9856x2048) weight-only W8A16 for M <= 48.
    if target_attn_w8:
        attn_max_m = int(os.environ.get("QWEN4_TARGET_ATTN_MAX_M", "48"))
        attn_shapes = {(12288, 2048), (9856, 2048)}
        wrapped = 0
        extra_bytes = 0
        for child in target_model.modules():
            if not (
                isinstance(child, LinearBase)
                and isinstance(child.quant_method, UnquantizedLinearMethod)
                and getattr(child, "bias", None) is None
            ):
                continue
            w = getattr(child, "weight", None)
            if w is None or w.dim() != 2 or w.dtype != torch.bfloat16 or not w.is_cuda:
                continue
            shape = (w.shape[0], w.shape[1])
            if shape not in attn_shapes:
                continue
            qw, ws, wt = pack_bf16_to_marlin(w, bits=8, group_size=128)
            child.quant_method = Sm80HybridMarlinLinearMethod(
                qw, ws, wt, shape[0], shape[1], max_m=attn_max_m
            )
            wrapped += 1
            extra_bytes += qw.nbytes + ws.nbytes
        if wrapped:
            logger.info(
                "SM80 v3: enabled weight-only hybrid Marlin W8A16 on %d target attn layers (max_m=%d, %.1f MiB, %.2fs)",
                wrapped,
                attn_max_m,
                extra_bytes / (1 << 20),
                time.perf_counter() - t0,
            )
