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
    FrozenRMSNorm,
    fused_block_attention_residual,
    fused_dual_rms_norm_cat,
    fused_dynamic_short_conv,
    fused_l2_clip,
    fused_short_conv,
    fused_sigmoid_mul,
    fused_softcapped_swiglu,
    fused_tanh_message_blend,
    packed_softcapped_swiglu,
    softcapped_swiglu_eager,
)
from halo.kernels.inkling2_attention import fused_relative_sink_flash_attention
from halo.kernels.inkling2_lora import InklingLoRA
from halo.models.attention import inkling2_relative_flex as flex_mod
from halo.models.families.inkling2 import _ChunkedSoftcapLinearCE, apply_inkling2_patches
from tests.common.harness import gpu_test_main, record_check
from tests.common.tiny_models import TINY_MOE_FAMILIES, TINY_MOE_VLM_FAMILIES, tiny_family_model

DEV = torch.device("cuda")


def _eager_block_residual(block_states: torch.Tensor, partial: torch.Tensor, queries: torch.Tensor, eps: float = 1e-6):
    stacked = torch.cat([block_states, partial.unsqueeze(-2)], dim=-2).float()
    rstd = torch.rsqrt(stacked.pow(2).mean(dim=-1, keepdim=True) + eps)
    normed = stacked * rstd
    h = normed.shape[-1]
    weights = (normed @ queries.float().T * h**-0.5).softmax(dim=-2)
    return weights.transpose(-1, -2) @ normed


def _eager_short_conv(
    hidden_states: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    positions: torch.Tensor | None,
    kernel_size: int,
) -> torch.Tensor:
    b, t, h = hidden_states.shape
    residual = hidden_states.float()
    context = F.pad(residual.transpose(1, 2), (kernel_size - 1, 0))
    windows = context.unfold(-1, kernel_size, 1).flip(-1).transpose(1, 2)  # [B, T, H, K]
    w_lag = weight.float().flip(-1)  # [H, K], lag 0..K-1
    if positions is not None:
        reach = positions[:, None] >= torch.arange(kernel_size, device=positions.device)
        windows = windows * reach[None, :, None, :]
    out = (windows * w_lag[None, None, :, :]).sum(-1)
    if bias is not None:
        out = out + bias.float()[None, None, :]
    return ((out + residual) / math.sqrt(kernel_size + 1)).to(hidden_states.dtype)


def _eager_dynamic_short_conv(
    hidden_states: torch.Tensor,
    dynamic_weights: torch.Tensor,
    static_weight_t: torch.Tensor,
    positions: torch.Tensor | None,
    num_heads: int,
    kernel_size: int,
) -> torch.Tensor:
    b, t, h = hidden_states.shape
    dw = dynamic_weights.float().view(b, t, num_heads, 1, kernel_size)
    weights = static_weight_t.float().view(num_heads, -1, kernel_size) + dw
    if positions is not None:
        reach = positions[:, None] >= torch.arange(kernel_size, device=positions.device)
        weights = weights * reach[None, :, None, None, :]
    residual = hidden_states.float()
    context = F.pad(residual.transpose(1, 2), (kernel_size - 1, 0))
    windows = context.unfold(-1, kernel_size, 1).flip(-1).transpose(1, 2)
    windows = windows.reshape(b, t, num_heads, -1, kernel_size)
    out = (windows * weights).sum(-1).reshape(b, t, h)
    return ((out + residual) / math.sqrt(2 * kernel_size + 1)).to(hidden_states.dtype)


def _eager_dual_rmsnorm_cat(h: torch.Tensor, m: torch.Tensor, eps: float, out_dtype: torch.dtype) -> torch.Tensor:
    hf, mf = h.float(), m.float()
    nh = hf * torch.rsqrt(hf.square().mean(-1, keepdim=True) + eps)
    nm = mf * torch.rsqrt(mf.square().mean(-1, keepdim=True) + eps)
    return torch.cat([nh, nm], dim=-1).to(out_dtype)


def _measure_fwd_bwd(fn, inputs, probe, iters: int = 20):
    for _ in range(3):
        for x in inputs:
            if x is not None:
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
            if x is not None:
                x.grad = None
        y = fn(*inputs)
        (y * probe).sum().backward()
    e.record()
    torch.cuda.synchronize()
    ms = s.elapsed_time(e) / iters
    peak_mb = (torch.cuda.max_memory_allocated() - base) / 1e6
    return (
        y.detach(),
        [x.grad.detach().clone() if x is not None and x.grad is not None else None for x in inputs],
        ms,
        peak_mb,
    )


def test_lora_update() -> dict:
    torch.manual_seed(960)
    for dtype in (torch.float32, torch.bfloat16):
        for width in (384, 1024, 3072):
            x = torch.randn(2, 512, 2304, device=DEV, dtype=torch.bfloat16, requires_grad=True)
            w = torch.randn(width, 2304, device=DEV, dtype=torch.bfloat16) * 0.02
            a = (torch.randn(16, 2304, device=DEV, dtype=dtype) * 0.01).requires_grad_()
            b = (torch.randn(width, 16, device=DEV, dtype=dtype) * 0.01).requires_grad_()
            ref = (F.linear(x, w) + 2 * F.linear(F.linear(x.to(dtype), a), b)).bfloat16()
            y = InklingLoRA.apply(x, w, a, b, 2.0)
            dy = torch.randn_like(y)
            torch.testing.assert_close(y, ref, atol=0, rtol=0)
            torch.testing.assert_close(
                torch.autograd.grad(y, (x, a, b), dy), torch.autograd.grad(ref, (x, a, b), dy), atol=0, rtol=0
            )
    return {"name": "lora_update"}


def test_frozen_norm() -> dict:
    torch.manual_seed(87)
    w = torch.randn(2304, device=DEV, dtype=torch.bfloat16)
    for dtype in (torch.float32, torch.bfloat16):
        x = torch.randn(2, 127, 2304, device=DEV, dtype=dtype, requires_grad=True)
        y = FrozenRMSNorm.apply(x, w, 1e-6)
        ref = (w * (x.float() * torch.rsqrt(x.float().square().mean(-1, keepdim=True) + 1e-6))).to(dtype)
        dy = torch.randn_like(y)
        tol = 2e-5 if dtype == torch.float32 else 0.01
        torch.testing.assert_close(y, ref, atol=tol, rtol=tol)
        torch.testing.assert_close(torch.autograd.grad(y, x, dy), torch.autograd.grad(ref, x, dy), atol=tol, rtol=tol)
    return {"name": "frozen_norm"}


def test_softcapped_swiglu() -> dict:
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
    packed = torch.cat([g, u], dim=-1).detach().requires_grad_()
    joined = packed_softcapped_swiglu(packed, 4.0, 25.0)
    torch.testing.assert_close(joined, tri_y, rtol=0, atol=0)
    (grad,) = torch.autograd.grad(joined, packed, probe)
    torch.testing.assert_close(grad, torch.cat(tri_grads, dim=-1), rtol=0, atol=0)
    torch.testing.assert_close(tri_y, ref_y, rtol=1e-2, atol=2e-2)
    torch.testing.assert_close(tri_grads[0], ref_grads[0], rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(tri_grads[1], ref_grads[1], rtol=2e-2, atol=2e-2)

    res = {
        "name": "softcapped_swiglu_32768x1024_bf16",
        "eager_ms": round(ref_ms, 3),
        "triton_ms": round(tri_ms, 3),
        "speedup": round(ref_ms / max(tri_ms, 1e-6), 2),
        "eager_peak_mb": round(ref_mb, 1),
        "triton_peak_mb": round(tri_mb, 1),
        "mem_reduction_x": round(ref_mb / max(tri_mb, 1e-6), 2),
    }
    print("  [SoftcappedSwiGLU]", res, flush=True)
    return res


def test_block_attention_residual() -> dict:
    # Verify n_blocks=0, Q=1 single-pass, and Q=4 multi-query
    for n_blocks, num_q in ((0, 1), (4, 1), (4, 4)):
        torch.manual_seed(1 + n_blocks + num_q)
        tokens, hidden = 4096, 2304
        bs = torch.randn(1, tokens, n_blocks, hidden, device=DEV, dtype=torch.bfloat16, requires_grad=True)
        part = torch.randn(1, tokens, hidden, device=DEV, dtype=torch.float32, requires_grad=True)
        q = torch.randn(num_q, hidden, device=DEV, dtype=torch.float32, requires_grad=True)
        probe = torch.randn(1, tokens, num_q, hidden, device=DEV, dtype=torch.float32)

        ref_y, ref_grads, ref_ms, ref_mb = _measure_fwd_bwd(
            lambda a, b, c: _eager_block_residual(a, b, c, 1e-6), [bs, part, q], probe, iters=10
        )
        tri_y, tri_grads, tri_ms, tri_mb = _measure_fwd_bwd(
            lambda a, b, c: fused_block_attention_residual(a, b, c, 1e-6), [bs, part, q], probe, iters=10
        )
        torch.testing.assert_close(tri_y, ref_y, rtol=1e-4, atol=1e-4)
        if n_blocks > 0:
            torch.testing.assert_close(tri_grads[0].float(), ref_grads[0].float(), rtol=1e-2, atol=2e-2)
        torch.testing.assert_close(tri_grads[1], ref_grads[1], rtol=1e-4, atol=1e-4)
        torch.testing.assert_close(tri_grads[2], ref_grads[2], rtol=1e-3, atol=1e-3)
        res = {
            "name": f"block_attn_residual_T4096_B{n_blocks}_H2304_Q{num_q}",
            "eager_ms": round(ref_ms, 3),
            "triton_ms": round(tri_ms, 3),
            "speedup": round(ref_ms / max(tri_ms, 1e-6), 2),
            "eager_peak_mb": round(ref_mb, 1),
            "triton_peak_mb": round(tri_mb, 1),
        }
        print("  [BlockAttnResidual]", res, flush=True)
    return res


def test_short_conv() -> dict:
    # Single-doc (B=2, T=4096, H=2304, K=4) + packed (B=1, T=4096) with & without bias
    for packed, has_bias in ((False, True), (True, False)):
        torch.manual_seed(10 + int(packed))
        b = 1 if packed else 2
        t, h, k = 4096, 2304, 4
        pos = torch.cat([torch.arange(2048, device=DEV), torch.arange(2048, device=DEV)]) if packed else None
        x = torch.randn(b, t, h, device=DEV, dtype=torch.bfloat16, requires_grad=True)
        w = torch.randn(h, k, device=DEV, dtype=torch.bfloat16, requires_grad=True)
        bias = torch.randn(h, device=DEV, dtype=torch.bfloat16, requires_grad=True) if has_bias else None
        probe = torch.randn(b, t, h, device=DEV, dtype=torch.bfloat16)

        ref_y, ref_grads, ref_ms, ref_mb = _measure_fwd_bwd(
            lambda a, b_, c_: _eager_short_conv(a, b_, c_, pos, k), [x, w, bias], probe, iters=15
        )
        tri_y, tri_grads, tri_ms, tri_mb = _measure_fwd_bwd(
            lambda a, b_, c_: fused_short_conv(a, b_, c_, pos, k), [x, w, bias], probe, iters=15
        )
        torch.testing.assert_close(tri_y, ref_y, rtol=2e-2, atol=2e-2)
        torch.testing.assert_close(tri_grads[0].float(), ref_grads[0].float(), rtol=2e-2, atol=3e-2)
        torch.testing.assert_close(tri_grads[1].float(), ref_grads[1].float(), rtol=2e-2, atol=5e-2)
        if has_bias:
            torch.testing.assert_close(tri_grads[2].float(), ref_grads[2].float(), rtol=2e-2, atol=5e-2)
        res = {
            "name": f"short_conv_{'packed' if packed else 'batched'}_H{h}_K{k}",
            "eager_ms": round(ref_ms, 3),
            "triton_ms": round(tri_ms, 3),
            "speedup": round(ref_ms / max(tri_ms, 1e-6), 2),
            "eager_peak_mb": round(ref_mb, 1),
            "triton_peak_mb": round(tri_mb, 1),
        }
        print("  [ShortConv]", res, flush=True)
    return res


def test_dynamic_short_conv() -> dict:
    for packed in (False, True):
        b = 1 if packed else 2
        seq_len, num_heads, head_dim, k = 4096, 8, 128, 4
        hidden = num_heads * head_dim
        torch.manual_seed(2 + int(packed))
        pos = torch.cat([torch.arange(2048, device=DEV), torch.arange(2048, device=DEV)]) if packed else None
        x = torch.randn(b, seq_len, hidden, device=DEV, dtype=torch.bfloat16, requires_grad=True)
        dw = torch.randn(b, seq_len, num_heads, k, device=DEV, dtype=torch.float32, requires_grad=True)
        sw = torch.randn(hidden, k, device=DEV, dtype=torch.float32, requires_grad=True)
        probe = torch.randn(b, seq_len, hidden, device=DEV, dtype=torch.bfloat16)

        ref_y, ref_grads, ref_ms, ref_mb = _measure_fwd_bwd(
            lambda a, b_, c_: _eager_dynamic_short_conv(a, b_, c_, pos, num_heads, k), [x, dw, sw], probe, iters=15
        )
        tri_y, tri_grads, tri_ms, tri_mb = _measure_fwd_bwd(
            lambda a, b_, c_: fused_dynamic_short_conv(a, b_, c_, pos, num_heads, k), [x, dw, sw], probe, iters=15
        )
        torch.testing.assert_close(tri_y, ref_y, rtol=2e-2, atol=2e-2)
        torch.testing.assert_close(tri_grads[0].float(), ref_grads[0].float(), rtol=2e-2, atol=2e-2)
        torch.testing.assert_close(tri_grads[1], ref_grads[1], rtol=1e-3, atol=2e-3)
        torch.testing.assert_close(tri_grads[2], ref_grads[2], rtol=1e-3, atol=5e-3)

        res = {
            "name": f"dynamic_short_conv_{'packed' if packed else 'batched'}_T4096_H1024_K4",
            "eager_ms": round(ref_ms, 3),
            "triton_ms": round(tri_ms, 3),
            "speedup": round(ref_ms / max(tri_ms, 1e-6), 2),
            "eager_peak_mb": round(ref_mb, 1),
            "triton_peak_mb": round(tri_mb, 1),
        }
        print("  [DynamicShortConv]", res, flush=True)
    return res


def test_message_gate() -> dict:
    # Dual RMSNorm-Cat + TanhMessageBlend + SigmoidMul
    t, h = 8192, 2304
    torch.manual_seed(20)
    hidden = torch.randn(1, t, h, device=DEV, dtype=torch.float32, requires_grad=True)
    msg = torch.randn(1, t, 4, h, device=DEV, dtype=torch.float32)[:, :, 2].requires_grad_()
    probe_cat = torch.randn(1, t, 2 * h, device=DEV, dtype=torch.bfloat16)

    ref_c, ref_cg, ref_cms, _ = _measure_fwd_bwd(
        lambda a, b: _eager_dual_rmsnorm_cat(a, b, 1e-6, torch.bfloat16), [hidden, msg], probe_cat, iters=15
    )
    tri_c, tri_cg, tri_cms, _ = _measure_fwd_bwd(
        lambda a, b: fused_dual_rms_norm_cat(a, b, 1e-6, torch.bfloat16), [hidden, msg], probe_cat, iters=15
    )
    torch.testing.assert_close(tri_c, ref_c, rtol=1e-2, atol=2e-2)
    torch.testing.assert_close(tri_cg[0], ref_cg[0], rtol=2e-3, atol=2e-3)
    torch.testing.assert_close(tri_cg[1], ref_cg[1], rtol=2e-3, atol=2e-3)
    print(
        "  [DualRMSNormCat]",
        {
            "eager_ms": round(ref_cms, 3),
            "triton_ms": round(tri_cms, 3),
            "speedup": round(ref_cms / max(tri_cms, 1e-6), 2),
        },
        flush=True,
    )

    fp = torch.randn(1, t, h, device=DEV, dtype=torch.float32, requires_grad=True)
    mp = torch.randn(1, t, h, device=DEV, dtype=torch.float32, requires_grad=True)
    ps = torch.randn(1, t, h, device=DEV, dtype=torch.float32)
    ry_b, rg_b, ref_bms, ref_bmb = _measure_fwd_bwd(
        lambda a, b, c, d: (1 - torch.tanh(a)) * c + torch.tanh(b) * d, [fp, mp, hidden, msg], ps, iters=15
    )
    ty_b, tg_b, tri_bms, tri_bmb = _measure_fwd_bwd(fused_tanh_message_blend, [fp, mp, hidden, msg], ps, iters=15)
    torch.testing.assert_close(ty_b, ry_b, rtol=1e-5, atol=1e-5)
    for got, want in zip(tg_b, rg_b, strict=True):
        torch.testing.assert_close(got, want, rtol=1e-5, atol=1e-5)

    xs = torch.randn(1, t, 3072, device=DEV, dtype=torch.bfloat16, requires_grad=True)
    gs = torch.randn(1, t, 3072, device=DEV, dtype=torch.bfloat16, requires_grad=True)
    px = torch.randn(1, t, 3072, device=DEV, dtype=torch.bfloat16)
    ry_s, rg_s, ref_sms, _ = _measure_fwd_bwd(
        lambda a, b: (a.float() * torch.sigmoid(b.float())).to(a.dtype), [xs, gs], px, iters=15
    )
    ty_s, tg_s, tri_sms, _ = _measure_fwd_bwd(fused_sigmoid_mul, [xs, gs], px, iters=15)
    torch.testing.assert_close(ty_s, ry_s, rtol=1e-2, atol=2e-2)
    torch.testing.assert_close(tg_s[0], rg_s[0], rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(tg_s[1], rg_s[1], rtol=2e-2, atol=2e-2)

    res = {
        "name": "tanh_blend_and_sigmoid_mul_T8192",
        "tanh_blend_eager_ms": round(ref_bms, 3),
        "tanh_blend_triton_ms": round(tri_bms, 3),
        "tanh_blend_speedup": round(ref_bms / max(tri_bms, 1e-6), 2),
        "tanh_blend_eager_mb": round(ref_bmb, 1),
        "tanh_blend_triton_mb": round(tri_bmb, 1),
        "sigmoid_mul_eager_ms": round(ref_sms, 3),
        "sigmoid_mul_triton_ms": round(tri_sms, 3),
        "sigmoid_mul_speedup": round(ref_sms / max(tri_sms, 1e-6), 2),
    }
    print("  [MessageGate+SigmoidMul]", res, flush=True)
    return res


def test_relative_sink_flash_attention() -> dict:
    # Parity against fp64 eager reference on sliding (W=1024), full (W=None), and packed documents!
    def _eager_ref(q, k, v, bias, sinks, first_keys, scale, window):
        b, h, n, d = q.shape
        gqa = h // k.shape[1]
        kf = k.repeat_interleave(gqa, dim=1)
        vf = v.repeat_interleave(gqa, dim=1)
        pos = torch.arange(n, device=q.device)
        dist = pos[:, None] - pos[None, :]
        scores = torch.matmul(q, kf.transpose(-1, -2)) * scale
        idx = dist.clamp(0, bias.shape[-1] - 1)[None, None].expand(b, h, -1, -1)
        rel = bias.gather(-1, idx).masked_fill((dist < 0) | (dist >= bias.shape[-1]), 0.0)
        scores = scores + rel
        if first_keys is not None:
            valid = (pos[None, None, :] <= pos[None, :, None]) & (pos[None, None, :] >= first_keys[:, :, None])
        else:
            valid = pos[None, None, :] <= pos[None, :, None]
            if window is not None:
                valid = valid & (dist[None, :, :] < window)
        scores = scores.masked_fill(~valid[:, None, :, :], float("-inf"))
        lse = torch.logsumexp(scores, dim=-1, keepdim=True)
        probs = torch.softmax(scores, dim=-1)
        probs = probs.nan_to_num(0.0)
        out = torch.matmul(probs, vf)
        sink_share = torch.sigmoid(lse - sinks)
        return out * sink_share

    for label, window, packed in (
        ("sliding_1024", 1024, False),
        ("full", None, False),
        ("packed_sliding", 1024, True),
    ):
        torch.manual_seed(30 + hash(label) % 100)
        b, h, hkv, n, d, ext = (1 if packed else 2), 24, 8, 1536, 128, 1024
        scale = d**-0.5
        fk = None
        if packed:
            pos_ids = torch.cat(
                [torch.arange(600, device=DEV), torch.arange(500, device=DEV), torch.arange(436, device=DEV)]
            )
            idx = torch.arange(n, device=DEV, dtype=torch.int32)
            fk = torch.where(pos_ids == 0, idx, 0).cummax(dim=-1).values
            if window is not None:
                fk = torch.maximum(fk, idx - (window - 1))
            fk = fk.unsqueeze(0)
        q64 = torch.randn(b, h, n, d, device=DEV, dtype=torch.float64) * 0.5
        k64 = torch.randn(b, hkv, n, d, device=DEV, dtype=torch.float64) * 0.5
        v64 = torch.randn(b, hkv, n, d, device=DEV, dtype=torch.float64) * 0.5
        b64 = torch.randn(b, h, n, ext, device=DEV, dtype=torch.float64) * 0.3
        s64 = torch.randn(b, h, n, 1, device=DEV, dtype=torch.float64) * 0.5
        probe64 = torch.randn(b, h, n, d, device=DEV, dtype=torch.float64)

        ref_in = [t.clone().requires_grad_(True) for t in (q64, k64, v64, b64, s64)]
        ref_out = _eager_ref(*ref_in, fk, scale, window)
        (ref_out * probe64).sum().backward()

        tri_in = [t.to(torch.bfloat16).detach().requires_grad_(True) for t in (q64, k64, v64, b64, s64)]
        tri_out = fused_relative_sink_flash_attention(*tri_in, fk, scale, window)
        (tri_out.double() * probe64).sum().backward()

        out_rel = ((tri_out.double() - ref_out).norm() / ref_out.norm()).item()
        grad_rels = {
            name: ((t.grad.double() - r.grad).norm() / r.grad.norm()).item()
            for name, t, r in zip(("dq", "dk", "dv", "dbias", "dsinks"), tri_in, ref_in, strict=True)
        }
        print(
            f"  [RelSinkFlash {label}] out_rel={out_rel:.2e} grads={ {k: round(v, 5) for k, v in grad_rels.items()} }",
            flush=True,
        )
        assert out_rel < 2e-2, f"{label} out_rel={out_rel}"
        for gname, gval in grad_rels.items():
            assert gval < 3e-2, f"{label} {gname}={gval}"

    # Benchmark exact Inkling-2-Mini shapes (24 Q heads, 4 KV heads, D=128) sliding & full fwd+bwd vs FlexAttention.
    bench = {}
    for label, seq, window in (
        ("mini_sliding_1024", 1024, 1024),
        ("mini_sliding_8192", 8192, 1024),
        ("mini_full_8192", 8192, None),
    ):
        q = torch.randn(1, 24, seq, 128, device=DEV, dtype=torch.bfloat16, requires_grad=True)
        k = torch.randn(1, 4, seq, 128, device=DEV, dtype=torch.bfloat16, requires_grad=True)
        v = torch.randn(1, 4, seq, 128, device=DEV, dtype=torch.bfloat16, requires_grad=True)
        rb = torch.randn(1, 24, seq, 1024, device=DEV, dtype=torch.bfloat16, requires_grad=True)
        sk = torch.randn(1, 24, seq, 1, device=DEV, dtype=torch.bfloat16, requires_grad=True)
        pr = torch.randn(1, 24, seq, 128, device=DEV, dtype=torch.bfloat16)
        # Time Triton FlashAttention
        _, _, tri_ms, tri_mb = _measure_fwd_bwd(
            lambda q_, k_, v_, b_, s_: fused_relative_sink_flash_attention(
                q_, k_, v_, b_, s_, None, 128**-0.5, window
            ),
            [q, k, v, rb, sk],
            pr,
            iters=10,
        )
        # Time stock FlexAttention (temporarily disable flash dispatch)
        orig_support = flex_mod.supports_fused_relative_sink_flash
        flex_mod.supports_fused_relative_sink_flash = lambda *a, **kw: False
        try:
            _, _, flex_ms, flex_mb = _measure_fwd_bwd(
                lambda q_, k_, v_, b_, s_: flex_mod.inkling2_relative_flex_attention(
                    None, q_, k_, v_, None, 128**-0.5, sliding_window=window, position_bias=b_, sinks=s_
                )[0].transpose(1, 2),
                [q, k, v, rb, sk],
                pr,
                iters=10,
            )
        finally:
            flex_mod.supports_fused_relative_sink_flash = orig_support
        bench[label] = {
            "flex_ms": round(flex_ms, 3),
            "triton_ms": round(tri_ms, 3),
            "speedup": round(flex_ms / max(tri_ms, 1e-6), 2),
            "flex_mb": round(flex_mb, 1),
            "triton_mb": round(tri_mb, 1),
        }
    print("  [RelSinkFlash Bench]", bench, flush=True)
    return {"name": "relative_sink_flash_attention", **bench}


def test_fused_causal_lm_head(*, frozen: bool = False) -> dict:
    """Verify fused softcapped Liger CE + masked-token filtering matches upstream on CausalLM & ConditionalGeneration."""
    apply_inkling2_patches()
    results = {}
    for label, spec in (
        ("inkling2_loop_text", TINY_MOE_FAMILIES["inkling2_loop_text"]),
        ("inkling2_loop_vlm", TINY_MOE_VLM_FAMILIES["inkling2_loop"]),
    ):
        torch.manual_seed(0)
        model = tiny_family_model(spec).to(device=DEV, dtype=torch.bfloat16).train()
        if frozen:
            model.lm_head.weight.requires_grad_(False)
        text_cfg = getattr(model.config, "text_config", model.config)
        vocab = getattr(text_cfg, "unpadded_vocab_size", text_cfg.vocab_size)
        g = torch.Generator(device=DEV).manual_seed(7)
        input_ids = torch.randint(3, vocab, (2, 32), device=DEV, generator=g)
        labels = input_ids.clone()
        labels[:, :18] = -100  # ~56% prompt tokens ignored (train_on_completions_only=True)
        valid_count = int((labels[:, 1:] != -100).sum().item())

        model.zero_grad(set_to_none=True)
        ref_out = model(input_ids=input_ids, labels=labels, num_items_in_batch=valid_count, skip_logits=False)
        ref_out.loss.backward()
        ref_grads = {n: p.grad.detach().float().clone() for n, p in model.named_parameters() if p.grad is not None}
        shift_logits = ref_out.logits[:, :-1]
        shift_labels = labels[:, 1:]
        mask = shift_labels != -100
        ref_acc = ((shift_logits.argmax(dim=-1) == shift_labels) & mask).sum().float() / mask.sum()

        model.zero_grad(set_to_none=True)
        fused_out = model(input_ids=input_ids, labels=labels)
        assert fused_out.logits is None, f"{label}: fused head did not skip logits"
        fused_out.loss.backward()
        fused_grads = {n: p.grad.detach().float().clone() for n, p in model.named_parameters() if p.grad is not None}

        loss_diff = abs(fused_out.loss.item() - ref_out.loss.item())
        acc_diff = abs(fused_out.token_accuracy.item() - ref_acc.item())
        worst_grad = max(
            ((fused_grads[n] - ref_grads[n]).norm() / ref_grads[n].norm().clamp(min=1e-6)).item() for n in ref_grads
        )
        results[label] = {
            "loss_diff": round(loss_diff, 6),
            "acc_diff": round(acc_diff, 6),
            "worst_grad_rel": round(worst_grad, 6),
        }
        assert loss_diff < 2e-2, f"{label} loss_diff={loss_diff}"
        assert acc_diff < 0.05, f"{label} acc_diff={acc_diff}"
        assert worst_grad < 3e-2, f"{label} worst_grad={worst_grad}"
    print("  [FusedCausalLMHead]", results, flush=True)
    return {"name": "frozen_causal_lm_head" if frozen else "fused_causal_lm_head", **results}


def test_frozen_boundary() -> dict:
    """Exercise compacted chunks, masked gradients, inference and invalid labels."""
    torch.manual_seed(14)
    w = torch.randn(1024, 128, device=DEV, dtype=torch.bfloat16) / 8
    results = {}
    for count, cap in [(0, 30.0), (1, None), (2047, 30.0), (2048, None), (2049, 30.0)]:
        h = torch.randn(4100, 128, device=DEV, dtype=w.dtype, requires_grad=True)
        y = torch.full((4100, 2), -100, device=DEV, dtype=torch.long)[:, 1]
        y[: 2 * count : 2] = torch.randint(1024, (count,), device=DEV)
        logits = F.linear(h, w).float()
        if cap:
            logits = cap * torch.tanh(logits / cap)
        # Ensure the accuracy comparison includes some true positives.
        y[: min(32, 2 * count) : 2] = logits[: min(32, 2 * count) : 2].argmax(-1)
        ref = F.cross_entropy(logits, y, reduction="sum")
        loss, correct = _ChunkedSoftcapLinearCE.apply(h, w, y, cap, 2048)
        dx = torch.autograd.grad(loss, h)[0]
        expected = torch.autograd.grad(ref, h)[0]
        rel = (dx.float() - expected.float()).norm() / expected.float().norm().clamp_min(1e-6)
        torch.testing.assert_close(loss, ref, rtol=1e-4, atol=1e-6)
        assert rel < 0.01 and not dx[y == -100].count_nonzero()
        assert correct == (logits.argmax(-1) == y).sum()
        val, hits = _ChunkedSoftcapLinearCE.apply(h.detach(), w, y, cap, 2048)
        torch.testing.assert_close(val, loss)
        assert hits == correct
        results[str(count)] = float(rel)
    for bad in (-1, len(w)):
        y[1] = bad
        try:
            _ChunkedSoftcapLinearCE.apply(h, w, y, cap, 2048)
        except ValueError:
            continue
        raise AssertionError("out-of-range target accepted")
    return {"name": "frozen_boundary", "dh_rel": results}


def test_chunked_lm_head_boundary() -> dict:
    """Verify _ChunkedSoftcapLinearCE exact loss, d_hidden, and d_weight parity across the 2048-row chunk boundary."""
    torch.manual_seed(23)
    d_model, vocab, softcap = 128, 1024, 30.0
    results = {}
    for n_rows in (2047, 2048, 2049):
        h_ref = torch.randn(n_rows, d_model, device=DEV, dtype=torch.bfloat16, requires_grad=True)
        w_ref = torch.randn(vocab, d_model, device=DEV, dtype=torch.bfloat16, requires_grad=True)
        targets = torch.randint(0, vocab, (n_rows,), device=DEV)
        # Mask ~40% of rows including positions right around the 2048 chunk boundary
        targets[: n_rows // 3] = -100
        if n_rows > 2048:
            targets[2047] = -100

        # Reference unchunked softcapped CE
        logits_ref = F.linear(h_ref, w_ref).float()
        logits_ref = softcap * torch.tanh(logits_ref / softcap)
        loss_ref = F.cross_entropy(logits_ref, targets, ignore_index=-100, reduction="sum")
        correct_ref = ((logits_ref.argmax(dim=-1) == targets) & (targets != -100)).sum()
        loss_ref.backward()

        # Fused 2048-row chunked softcapped CE
        h_fus = h_ref.detach().clone().requires_grad_(True)
        w_fus = w_ref.detach().clone().requires_grad_(True)
        loss_fus, correct_fus = _ChunkedSoftcapLinearCE.apply(h_fus, w_fus, targets, softcap, 2048)
        loss_fus.backward()

        loss_rel = abs(loss_fus.item() - loss_ref.item()) / max(abs(loss_ref.item()), 1e-6)
        dh_rel = ((h_fus.grad.float() - h_ref.grad.float()).norm() / h_ref.grad.float().norm().clamp(min=1e-6)).item()
        dw_rel = ((w_fus.grad.float() - w_ref.grad.float()).norm() / w_ref.grad.float().norm().clamp(min=1e-6)).item()
        acc_eq = int(correct_fus.item()) == int(correct_ref.item())
        results[str(n_rows)] = {
            "loss_rel": round(loss_rel, 6),
            "dh_rel": round(dh_rel, 6),
            "dw_rel": round(dw_rel, 6),
            "correct_count_exact": acc_eq,
        }
        assert loss_rel < 1e-3, f"n_rows={n_rows} loss_rel={loss_rel}"
        assert dh_rel < 1e-2, f"n_rows={n_rows} dh_rel={dh_rel}"
        assert dw_rel < 1e-2, f"n_rows={n_rows} dw_rel={dw_rel}"
        assert acc_eq, f"n_rows={n_rows} correct mismatch: {correct_fus.item()} vs {correct_ref.item()}"
    print("  [ChunkedLMHeadBoundary 2047/2048/2049]", results, flush=True)
    return {"name": "chunked_lm_head_boundary", **results}


def test_l2_clip() -> dict:
    """Verify forward/backward parity and speedup for fused L2Clip & ScaledL2Clip (D=128 and D=16)."""
    torch.manual_seed(19)
    res = {}
    for label, shape, scale_shape, threshold in (
        ("q_scaled_l2_clip_8192_D128", (1, 8192, 24, 128), (24, 1), 16.0),
        ("k_l2_clip_8192_D128", (1, 8192, 8, 128), None, 16.0),
        ("rel_scaled_l2_clip_8192_D16", (1, 8192, 24, 16), (24, 16), 4.0),
    ):
        # Mix clipped and unclipped vectors by using std ~ threshold / sqrt(D)
        x = (torch.randn(shape, device=DEV, dtype=torch.bfloat16) * (threshold / math.sqrt(shape[-1]))).requires_grad_(
            True
        )
        sc = (
            (torch.rand(scale_shape, device=DEV, dtype=torch.bfloat16) * 0.8 + 0.6).requires_grad_(True)
            if scale_shape is not None
            else None
        )
        probe = torch.randn(shape, device=DEV, dtype=torch.bfloat16)

        def eager(x_, sc_=None, th=threshold):
            u = x_.float() if sc_ is None else x_.float() * sc_.float()
            n = torch.linalg.vector_norm(u, dim=-1, keepdim=True)
            return (u * (th / (n + 1e-6)).clamp(max=1.0)).to(x_.dtype)

        inputs = [x, sc] if sc is not None else [x]
        if sc is not None:
            e_out, e_grads, e_ms, e_mb = _measure_fwd_bwd(lambda a, b, fn=eager: fn(a, b), inputs, probe)
            t_out, t_grads, t_ms, t_mb = _measure_fwd_bwd(
                lambda a, b, th=threshold: fused_l2_clip(a, b, th), inputs, probe
            )
        else:
            e_out, e_grads, e_ms, e_mb = _measure_fwd_bwd(lambda a, fn=eager: fn(a, None), inputs, probe)
            t_out, t_grads, t_ms, t_mb = _measure_fwd_bwd(
                lambda a, th=threshold: fused_l2_clip(a, None, th), inputs, probe
            )

        out_rel = ((t_out.float() - e_out.float()).norm() / e_out.float().norm()).item()
        grad_rels = [
            ((tg.float() - eg.float()).norm() / eg.float().norm().clamp(min=1e-6)).item()
            for tg, eg in zip(t_grads, e_grads, strict=True)
        ]
        assert out_rel < 2e-2, f"{label} out_rel={out_rel}"
        assert max(grad_rels) < 2e-2, f"{label} grad_rels={grad_rels}"
        res[label] = {
            "eager_ms": round(e_ms, 3),
            "triton_ms": round(t_ms, 3),
            "speedup": round(e_ms / max(t_ms, 1e-6), 2),
            "eager_mb": round(e_mb, 1),
            "triton_mb": round(t_mb, 1),
        }
    print("  [L2Clip]", res, flush=True)
    return {"name": "l2_clip", **res}


@gpu_test_main(exact_world_size=1, prefix="inkling2_fused_kernels", partial_state=False)
def run(ctx) -> dict:
    checks: dict[str, bool] = {}
    results: list[dict] = []

    def _run_case(name: str, fn) -> None:
        gc.collect()
        torch.cuda.empty_cache()
        record_check(checks, name, lambda: results.append(fn()))

    _run_case("lora_update", test_lora_update)
    _run_case("frozen_norm", test_frozen_norm)
    _run_case("softcapped_swiglu", test_softcapped_swiglu)
    _run_case("block_attention_residual", test_block_attention_residual)
    _run_case("short_conv", test_short_conv)
    _run_case("dynamic_short_conv", test_dynamic_short_conv)
    _run_case("message_gate", test_message_gate)
    _run_case("l2_clip", test_l2_clip)
    _run_case("relative_sink_flash_attention", test_relative_sink_flash_attention)
    _run_case("fused_causal_lm_head", test_fused_causal_lm_head)
    _run_case("chunked_lm_head_boundary", test_chunked_lm_head_boundary)
    _run_case("frozen_causal_lm_head", lambda: test_fused_causal_lm_head(frozen=True))
    _run_case("frozen_boundary", test_frozen_boundary)

    out = {"gpu": torch.cuda.get_device_name(0), "checks": checks, "kernels": results}
    if len(sys.argv) > 1 and not sys.argv[1].startswith("-"):
        Path(sys.argv[1]).write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


if __name__ == "__main__":
    run()
