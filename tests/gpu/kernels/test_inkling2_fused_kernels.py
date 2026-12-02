#!/usr/bin/env python
"""Forward/backward parity and latency/VRAM benchmark for Inkling 2 fused Triton kernels."""

from __future__ import annotations

import gc
import json
import math
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

from halo.kernels.inkling2 import (
    fused_block_attention_residual,
    fused_dynamic_short_conv,
    fused_relative_sink_decode,
    fused_softcapped_swiglu,
    softcapped_swiglu_eager,
)

DEV = torch.device("cuda")


def _eager_block_residual(block_states: torch.Tensor, partial: torch.Tensor, queries: torch.Tensor, eps: float = 1e-6):
    stacked = torch.cat([block_states, partial.unsqueeze(-2)], dim=-2).float()
    rstd = torch.rsqrt(stacked.pow(2).mean(dim=-1, keepdim=True) + eps)
    normed = stacked * rstd
    h = normed.shape[-1]
    weights = (normed @ queries.float().T * h**-0.5).softmax(dim=-2)
    return weights.transpose(-1, -2) @ normed


def _eager_dynamic_short_conv(
    hidden_states: torch.Tensor,
    dynamic_weights: torch.Tensor,
    static_weight_t: torch.Tensor,
    positions: torch.Tensor,
    num_heads: int,
    kernel_size: int,
) -> torch.Tensor:
    b, t, h = hidden_states.shape
    dw = dynamic_weights.float().view(b, t, num_heads, 1, kernel_size)
    weights = static_weight_t.float().view(num_heads, -1, kernel_size) + dw
    reach = positions[:, None] >= torch.arange(kernel_size, device=positions.device)
    weights = weights * reach[None, :, None, None, :]
    residual = hidden_states.float()
    context = F.pad(residual.transpose(1, 2), (kernel_size - 1, 0))
    windows = context.unfold(-1, kernel_size, 1).flip(-1).transpose(1, 2)
    windows = windows.reshape(b, t, num_heads, -1, kernel_size)
    out = (windows * weights).sum(-1).reshape(b, t, h)
    return ((out + residual) / math.sqrt(2 * kernel_size + 1)).to(hidden_states.dtype)


def _measure_fwd_bwd(fn, inputs, probe, iters: int = 20):
    for _ in range(3):
        for x in inputs:
            x.grad = None
        y = fn(*inputs)
        (y * probe).sum().backward()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    s.record()
    for _ in range(iters):
        for x in inputs:
            x.grad = None
        y = fn(*inputs)
        (y * probe).sum().backward()
    e.record()
    torch.cuda.synchronize()
    ms = s.elapsed_time(e) / iters
    peak_mb = (torch.cuda.max_memory_allocated() - base) / 1e6
    return y.detach(), [x.grad.detach().clone() for x in inputs], ms, peak_mb


def test_softcapped_swiglu() -> dict:
    # Inkling-2-Mini 8,192 tokens x top-8 = 65,536 expert rows, intermediate = 1024 (fits in 4 GB free)
    rows, width = 32768, 1024
    torch.manual_seed(0)
    g = torch.randn(rows, width, device=DEV, dtype=torch.bfloat16, requires_grad=True)
    u = torch.randn(rows, width, device=DEV, dtype=torch.bfloat16, requires_grad=True)
    probe = torch.randn(rows, width, device=DEV, dtype=torch.bfloat16)

    ref_y, ref_grads, ref_ms, ref_mb = _measure_fwd_bwd(
        lambda a, b: softcapped_swiglu_eager(a, b, 4.0, 25.0), [g, u], probe, iters=20
    )
    tri_y, tri_grads, tri_ms, tri_mb = _measure_fwd_bwd(
        lambda a, b: fused_softcapped_swiglu(a, b, 4.0, 25.0), [g, u], probe, iters=20
    )
    torch.testing.assert_close(tri_y, ref_y, rtol=1e-2, atol=2e-2)
    torch.testing.assert_close(tri_grads[0], ref_grads[0], rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(tri_grads[1], ref_grads[1], rtol=2e-2, atol=2e-2)

    # Also verify exact fp32 parity
    g32 = torch.randn(2048, 512, device=DEV, dtype=torch.float32, requires_grad=True)
    u32 = torch.randn(2048, 512, device=DEV, dtype=torch.float32, requires_grad=True)
    p32 = torch.randn(2048, 512, device=DEV, dtype=torch.float32)
    ry32, rg32, _, _ = _measure_fwd_bwd(lambda a, b: softcapped_swiglu_eager(a, b, 4.0, 25.0), [g32, u32], p32, iters=2)
    ty32, tg32, _, _ = _measure_fwd_bwd(lambda a, b: fused_softcapped_swiglu(a, b, 4.0, 25.0), [g32, u32], p32, iters=2)
    torch.testing.assert_close(ty32, ry32, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(tg32[0], rg32[0], rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(tg32[1], rg32[1], rtol=1e-5, atol=1e-5)

    res = {
        "name": "softcapped_swiglu_32768x1024_bf16",
        "eager_ms": round(ref_ms, 3),
        "triton_ms": round(tri_ms, 3),
        "speedup": round(ref_ms / max(tri_ms, 1e-6), 2),
        "eager_peak_mb": round(ref_mb, 1),
        "triton_peak_mb": round(tri_mb, 1),
        "mem_reduction_x": round(ref_mb / max(tri_mb, 1e-6), 2),
        "fp32_max_grad_err": round(float(max((tg32[0] - rg32[0]).abs().max(), (tg32[1] - rg32[1]).abs().max()).item()), 7),
    }
    print("  [SoftcappedSwiGLU]", res, flush=True)
    return res


def test_block_attention_residual() -> dict:
    # Inkling-2-Mini width 2304, 4 blocks, 4096 tokens, 4 queries (MessageAttentionResidual) — fits in 4 GB free!
    tokens, blocks, hidden, num_queries = 4096, 4, 2304, 4
    torch.manual_seed(1)
    bs = torch.randn(1, tokens, blocks, hidden, device=DEV, dtype=torch.bfloat16, requires_grad=True)
    part = torch.randn(1, tokens, hidden, device=DEV, dtype=torch.float32, requires_grad=True)
    q = torch.randn(num_queries, hidden, device=DEV, dtype=torch.float32, requires_grad=True)
    probe = torch.randn(1, tokens, num_queries, hidden, device=DEV, dtype=torch.float32)

    ref_y, ref_grads, ref_ms, ref_mb = _measure_fwd_bwd(
        lambda a, b, c: _eager_block_residual(a, b, c, 1e-6), [bs, part, q], probe, iters=10
    )
    tri_y, tri_grads, tri_ms, tri_mb = _measure_fwd_bwd(
        lambda a, b, c: fused_block_attention_residual(a, b, c, 1e-6), [bs, part, q], probe, iters=10
    )
    torch.testing.assert_close(tri_y, ref_y, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(tri_grads[0].float(), ref_grads[0].float(), rtol=1e-2, atol=2e-2)
    torch.testing.assert_close(tri_grads[1], ref_grads[1], rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(tri_grads[2], ref_grads[2], rtol=1e-3, atol=2e-3)

    res = {
        "name": "block_attn_residual_T4096_B4_H2304_Q4",
        "eager_ms": round(ref_ms, 3),
        "triton_ms": round(tri_ms, 3),
        "speedup": round(ref_ms / max(tri_ms, 1e-6), 2),
        "eager_peak_mb": round(ref_mb, 1),
        "triton_peak_mb": round(tri_mb, 1),
        "mem_reduction_x": round(ref_mb / max(tri_mb, 1e-6), 2),
        "max_out_err": round(float((tri_y - ref_y).abs().max().item()), 7),
        "max_dpartial_err": round(float((tri_grads[1] - ref_grads[1]).abs().max().item()), 7),
        "max_dq_err": round(float((tri_grads[2] - ref_grads[2]).abs().max().item()), 7),
    }
    print("  [BlockAttnResidual]", res, flush=True)
    return res


def test_dynamic_short_conv() -> dict:
    # Packed 2-document row of 4096 tokens, Inkling-2-Mini KV width (8 kv heads x 128 = 1024), kernel_size=4
    seq_len, num_heads, head_dim, k = 4096, 8, 128, 4
    hidden = num_heads * head_dim
    torch.manual_seed(2)
    pos = torch.cat([torch.arange(2048, device=DEV), torch.arange(2048, device=DEV)])
    x = torch.randn(1, seq_len, hidden, device=DEV, dtype=torch.bfloat16, requires_grad=True)
    dw = torch.randn(1, seq_len, num_heads, k, device=DEV, dtype=torch.float32, requires_grad=True)
    sw = torch.randn(hidden, k, device=DEV, dtype=torch.float32, requires_grad=True)
    probe = torch.randn(1, seq_len, hidden, device=DEV, dtype=torch.bfloat16)

    ref_y, ref_grads, ref_ms, ref_mb = _measure_fwd_bwd(
        lambda a, b, c: _eager_dynamic_short_conv(a, b, c, pos, num_heads, k), [x, dw, sw], probe, iters=15
    )
    tri_y, tri_grads, tri_ms, tri_mb = _measure_fwd_bwd(
        lambda a, b, c: fused_dynamic_short_conv(a, b, c, pos, num_heads, k), [x, dw, sw], probe, iters=15
    )
    torch.testing.assert_close(tri_y, ref_y, rtol=1e-2, atol=2e-2)
    torch.testing.assert_close(tri_grads[0].float(), ref_grads[0].float(), rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(tri_grads[1], ref_grads[1], rtol=1e-3, atol=2e-3)
    torch.testing.assert_close(tri_grads[2], ref_grads[2], rtol=1e-3, atol=2e-3)

    res = {
        "name": "dynamic_short_conv_packed_T4096_H1024_K4",
        "eager_ms": round(ref_ms, 3),
        "triton_ms": round(tri_ms, 3),
        "speedup": round(ref_ms / max(tri_ms, 1e-6), 2),
        "eager_peak_mb": round(ref_mb, 1),
        "triton_peak_mb": round(tri_mb, 1),
        "mem_reduction_x": round(ref_mb / max(tri_mb, 1e-6), 2),
        "max_ddw_err": round(float((tri_grads[1] - ref_grads[1]).abs().max().item()), 6),
    }
    print("  [DynamicShortConv]", res, flush=True)
    return res


def main() -> None:
    results = []
    for fn in (test_softcapped_swiglu, test_block_attention_residual, test_dynamic_short_conv):
        gc.collect()
        torch.cuda.empty_cache()
        results.append(fn())
    out = {"gpu": torch.cuda.get_device_name(0), "kernels": results}
    if len(sys.argv) > 1:
        Path(sys.argv[1]).write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("\nALL INKLING-2 FUSED KERNEL FWD+BWD PARITY CHECKS PASSED!")


if __name__ == "__main__":
    main()
