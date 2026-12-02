"""Fused Triton training and decode kernels for Inkling 2 and Inkling-2-Mini.

Covers four hot paths that stay eager on stock Halo 1.3.0:
  1. Softcapped SwiGLU (forward + backward) for Inkling 2 MoE experts.
  2. Block and message attention residuals (streaming forward + backward, no fp32 stack copy).
  3. Packed dynamic short convolution (4-tap forward + backward, no 5D unfold copy).
  4. Split-KV Flash-Decoding attention with compact relative bias, sliding window and sinks.
"""

from __future__ import annotations

import math

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable
from triton.language.extra.libdevice import tanh

from halo.env import env_flag

_INKLING2_KERNELS_ENABLED = env_flag("HALO_INKLING2_KERNELS", True)
_FUSED_GLU_ENABLED = env_flag("HALO_FUSED_GLU", True)

_BLOCK_H = 256
_MAX_BLOCKS_SUPPORTED = 16
_MAX_QUERIES_SUPPORTED = 8
_DQ_SPLITS = 64


def inkling2_kernels_enabled() -> bool:
    return _INKLING2_KERNELS_ENABLED


# ---------------------------------------------------------------------------
# 1. Fused Softcapped SwiGLU: (c_g * tanh(g / c_g)) * sigmoid(g) * (c_u * tanh(u / c_u))
# ---------------------------------------------------------------------------


def _swiglu_launch(n_rows: int, width: int) -> tuple[tuple[int, int], dict[str, int]]:
    block_m, rows = (1024, 4) if width <= 1024 else (512, 8)
    return (triton.cdiv(n_rows, rows), triton.cdiv(width, block_m)), {"BLOCK_M": block_m, "ROWS": rows}


@triton.jit(do_not_specialize=["n_rows"])
def _softcapped_swiglu_fwd_kernel(
    gate_ptr,
    up_ptr,
    out_ptr,
    n_rows,
    width,
    stride_gate,
    stride_up,
    gate_cap,
    up_cap,
    HAS_GATE_CAP: tl.constexpr,
    HAS_UP_CAP: tl.constexpr,
    BLOCK_M: tl.constexpr,
    ROWS: tl.constexpr,
):
    row0 = tl.program_id(0).to(tl.int64) * ROWS
    cols = tl.program_id(1) * BLOCK_M + tl.arange(0, BLOCK_M)
    col_mask = cols < width
    for r in tl.static_range(ROWS):
        row = row0 + r
        mask = col_mask & (row < n_rows)
        g = tl.load(gate_ptr + row * stride_gate + cols, mask=mask, other=0.0).to(tl.float32)
        u = tl.load(up_ptr + row * stride_up + cols, mask=mask, other=0.0).to(tl.float32)
        s = tl.sigmoid(g)
        g_cap = gate_cap * tanh(g / gate_cap) if HAS_GATE_CAP else g
        u_cap = up_cap * tanh(u / up_cap) if HAS_UP_CAP else u
        out = g_cap * s * u_cap
        tl.store(out_ptr + row * width + cols, out.to(out_ptr.dtype.element_ty), mask=mask)


@triton.jit(do_not_specialize=["n_rows"])
def _softcapped_swiglu_bwd_kernel(
    gate_ptr,
    up_ptr,
    dout_ptr,
    dgate_ptr,
    dup_ptr,
    n_rows,
    width,
    stride_gate,
    stride_up,
    stride_dgate,
    stride_dup,
    gate_cap,
    up_cap,
    HAS_GATE_CAP: tl.constexpr,
    HAS_UP_CAP: tl.constexpr,
    BLOCK_M: tl.constexpr,
    ROWS: tl.constexpr,
):
    row0 = tl.program_id(0).to(tl.int64) * ROWS
    cols = tl.program_id(1) * BLOCK_M + tl.arange(0, BLOCK_M)
    col_mask = cols < width
    for r in tl.static_range(ROWS):
        row = row0 + r
        mask = col_mask & (row < n_rows)
        g = tl.load(gate_ptr + row * stride_gate + cols, mask=mask, other=0.0).to(tl.float32)
        u = tl.load(up_ptr + row * stride_up + cols, mask=mask, other=0.0).to(tl.float32)
        dout = tl.load(dout_ptr + row * width + cols, mask=mask, other=0.0).to(tl.float32)

        s = tl.sigmoid(g)
        if HAS_GATE_CAP:
            tg = tanh(g / gate_cap)
            g_cap = gate_cap * tg
            dg_cap = 1.0 - tg * tg
        else:
            g_cap = g
            dg_cap = 1.0

        if HAS_UP_CAP:
            tu = tanh(u / up_cap)
            u_cap = up_cap * tu
            du_cap = 1.0 - tu * tu
        else:
            u_cap = u
            du_cap = 1.0

        act_g = g_cap * s
        dgate = dout * u_cap * (dg_cap * s + act_g * (1.0 - s))
        dup = dout * act_g * du_cap

        tl.store(dgate_ptr + row * stride_dgate + cols, dgate.to(dgate_ptr.dtype.element_ty), mask=mask)
        tl.store(dup_ptr + row * stride_dup + cols, dup.to(dup_ptr.dtype.element_ty), mask=mask)


def softcapped_swiglu_eager(
    gate: torch.Tensor, up: torch.Tensor, gate_softcap: float | None, up_softcap: float | None
) -> torch.Tensor:
    g = gate.float()
    u = up.float()
    g_cap = gate_softcap * torch.tanh(g / gate_softcap) if gate_softcap else g
    u_cap = up_softcap * torch.tanh(u / up_softcap) if up_softcap else u
    return (g_cap * torch.sigmoid(g) * u_cap).to(gate.dtype)


class _FusedSoftcappedSwiGLU(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx, gate: torch.Tensor, up: torch.Tensor, gate_softcap: float | None, up_softcap: float | None
    ) -> torch.Tensor:
        shape = gate.shape
        g2 = (gate if gate.stride(-1) == 1 else gate.contiguous()).reshape(-1, shape[-1])
        u2 = (up if up.stride(-1) == 1 else up.contiguous()).reshape(-1, shape[-1])
        n_rows, width = g2.shape
        out = torch.empty((n_rows, width), device=g2.device, dtype=g2.dtype)
        g_cap = float(gate_softcap) if gate_softcap else 0.0
        u_cap = float(up_softcap) if up_softcap else 0.0
        grid, tile = _swiglu_launch(n_rows, width)
        _softcapped_swiglu_fwd_kernel[grid](
            g2,
            u2,
            out,
            n_rows,
            width,
            g2.stride(0),
            u2.stride(0),
            g_cap,
            u_cap,
            HAS_GATE_CAP=bool(gate_softcap),
            HAS_UP_CAP=bool(up_softcap),
            **tile,
        )
        ctx.save_for_backward(g2, u2)
        ctx.shape = shape
        ctx.g_cap = g_cap
        ctx.u_cap = u_cap
        ctx.has_g = bool(gate_softcap)
        ctx.has_u = bool(up_softcap)
        return out.view(shape)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        g2, u2 = ctx.saved_tensors
        n_rows, width = g2.shape
        dgate = torch.empty((n_rows, width), device=g2.device, dtype=g2.dtype)
        dup = torch.empty((n_rows, width), device=u2.device, dtype=u2.dtype)
        grid, tile = _swiglu_launch(n_rows, width)
        _softcapped_swiglu_bwd_kernel[grid](
            g2,
            u2,
            grad_out.contiguous().view(n_rows, width),
            dgate,
            dup,
            n_rows,
            width,
            g2.stride(0),
            u2.stride(0),
            dgate.stride(0),
            dup.stride(0),
            ctx.g_cap,
            ctx.u_cap,
            HAS_GATE_CAP=ctx.has_g,
            HAS_UP_CAP=ctx.has_u,
            **tile,
        )
        return dgate.view(ctx.shape), dup.view(ctx.shape), None, None


def fused_softcapped_swiglu(
    gate: torch.Tensor, up: torch.Tensor, gate_softcap: float | None, up_softcap: float | None
) -> torch.Tensor:
    """Fused Inkling 2 softcapped SwiGLU on CUDA; falls back cleanly to eager on CPU or fp64."""
    if (
        gate.is_cuda
        and _FUSED_GLU_ENABLED
        and _INKLING2_KERNELS_ENABLED
        and gate.dtype in (torch.bfloat16, torch.float16, torch.float32)
        and gate.shape == up.shape
    ):
        return _FusedSoftcappedSwiGLU.apply(gate, up, gate_softcap, up_softcap)
    return softcapped_swiglu_eager(gate, up, gate_softcap, up_softcap)


# ---------------------------------------------------------------------------
# 2. Fused Block & Message Attention Residual (zero stacked_states HBM copy)
# ---------------------------------------------------------------------------


@triton.jit(do_not_specialize=["n_rows", "hidden"])
def _attnres_scores_kernel(
    blocks_ptr,
    partial_ptr,
    queries_ptr,
    rstd_ptr,
    logits_ptr,
    n_rows,
    n_blocks,
    hidden,
    stride_bn,
    stride_bb,
    stride_pn,
    stride_qm,
    stride_rn,
    stride_rb,
    stride_ln,
    stride_lb,
    stride_lm,
    eps,
    scale,
    NUM_QUERIES: tl.constexpr,
    Q_PAD: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    """One program per (row, block_idx in [0, n_blocks + 1)): computes RMSNorm rstd and query logits."""
    row = tl.program_id(0).to(tl.int64)
    blk = tl.program_id(1)
    is_partial = blk == n_blocks

    sq_sum = tl.zeros((BLOCK_H,), dtype=tl.float32)
    q_dots = tl.zeros((Q_PAD, BLOCK_H), dtype=tl.float32)
    q_idx = tl.arange(0, Q_PAD)
    q_mask = q_idx < NUM_QUERIES

    for start in range(0, hidden, BLOCK_H):
        cols = start + tl.arange(0, BLOCK_H)
        mask = cols < hidden
        if is_partial:
            x = tl.load(partial_ptr + row * stride_pn + cols, mask=mask, other=0.0).to(tl.float32)
        else:
            x = tl.load(blocks_ptr + row * stride_bn + blk * stride_bb + cols, mask=mask, other=0.0).to(tl.float32)
        sq_sum += x * x
        q = tl.load(
            queries_ptr + q_idx[:, None] * stride_qm + cols[None, :],
            mask=q_mask[:, None] & mask[None, :],
            other=0.0,
        ).to(tl.float32)
        q_dots += q * x[None, :]

    rstd = tl.rsqrt(tl.sum(sq_sum, axis=0) / hidden + eps)
    tl.store(rstd_ptr + row * stride_rn + blk * stride_rb, rstd)

    dots = tl.sum(q_dots, axis=1) * (rstd * scale)
    tl.store(logits_ptr + row * stride_ln + blk * stride_lb + q_idx * stride_lm, dots, mask=q_mask)


@triton.jit(do_not_specialize=["n_rows", "hidden"])
def _attnres_combine_kernel(
    blocks_ptr,
    partial_ptr,
    rstd_ptr,
    weights_ptr,
    out_ptr,
    n_rows,
    n_blocks,
    hidden,
    stride_bn,
    stride_bb,
    stride_pn,
    stride_rn,
    stride_rb,
    stride_wn,
    stride_wb,
    stride_wm,
    stride_on,
    stride_om,
    NUM_QUERIES: tl.constexpr,
    Q_PAD: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    """One program per (row, h_tile): streams over total_blocks and writes fp32 outputs [N, M, H]."""
    row = tl.program_id(0).to(tl.int64)
    cols = tl.program_id(1) * BLOCK_H + tl.arange(0, BLOCK_H)
    mask = cols < hidden
    q_idx = tl.arange(0, Q_PAD)
    q_mask = q_idx < NUM_QUERIES

    acc = tl.zeros((Q_PAD, BLOCK_H), dtype=tl.float32)
    total_blocks = n_blocks + 1
    for blk in range(0, total_blocks):
        rstd = tl.load(rstd_ptr + row * stride_rn + blk * stride_rb)
        if blk == n_blocks:
            x = tl.load(partial_ptr + row * stride_pn + cols, mask=mask, other=0.0).to(tl.float32)
        else:
            x = tl.load(blocks_ptr + row * stride_bn + blk * stride_bb + cols, mask=mask, other=0.0).to(tl.float32)
        y = x * rstd
        w = tl.load(weights_ptr + row * stride_wn + blk * stride_wb + q_idx * stride_wm, mask=q_mask, other=0.0)
        acc += w[:, None] * y[None, :]

    tl.store(
        out_ptr + row * stride_on + q_idx[:, None] * stride_om + cols[None, :],
        acc,
        mask=q_mask[:, None] & mask[None, :],
    )


@triton.jit(do_not_specialize=["n_rows", "hidden"])
def _attnres_bwd_dw_kernel(
    blocks_ptr,
    partial_ptr,
    rstd_ptr,
    dout_ptr,
    dw_ptr,
    n_rows,
    n_blocks,
    hidden,
    stride_bn,
    stride_bb,
    stride_pn,
    stride_rn,
    stride_rb,
    stride_don,
    stride_dom,
    stride_dwn,
    stride_dwb,
    stride_dwm,
    NUM_QUERIES: tl.constexpr,
    Q_PAD: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    """One program per (row, block): computes dw[row, blk, m] = sum_j dO[row, m, j] * (rstd * X[row, blk, j])."""
    row = tl.program_id(0).to(tl.int64)
    blk = tl.program_id(1)
    is_partial = blk == n_blocks
    rstd = tl.load(rstd_ptr + row * stride_rn + blk * stride_rb)
    q_idx = tl.arange(0, Q_PAD)
    q_mask = q_idx < NUM_QUERIES
    acc = tl.zeros((Q_PAD, BLOCK_H), dtype=tl.float32)

    for start in range(0, hidden, BLOCK_H):
        cols = start + tl.arange(0, BLOCK_H)
        mask = cols < hidden
        if is_partial:
            x = tl.load(partial_ptr + row * stride_pn + cols, mask=mask, other=0.0).to(tl.float32)
        else:
            x = tl.load(blocks_ptr + row * stride_bn + blk * stride_bb + cols, mask=mask, other=0.0).to(tl.float32)
        do = tl.load(
            dout_ptr + row * stride_don + q_idx[:, None] * stride_dom + cols[None, :],
            mask=q_mask[:, None] & mask[None, :],
            other=0.0,
        ).to(tl.float32)
        acc += do * x[None, :]

    dw = tl.sum(acc, axis=1) * rstd
    tl.store(dw_ptr + row * stride_dwn + blk * stride_dwb + q_idx * stride_dwm, dw, mask=q_mask)


@triton.jit(do_not_specialize=["n_rows", "hidden"])
def _attnres_bwd_dx_kernel(
    blocks_ptr,
    partial_ptr,
    queries_ptr,
    rstd_ptr,
    weights_ptr,
    dz_ptr,
    dout_ptr,
    dblocks_ptr,
    dpartial_ptr,
    n_rows,
    n_blocks,
    hidden,
    stride_bn,
    stride_bb,
    stride_pn,
    stride_qm,
    stride_rn,
    stride_rb,
    stride_wn,
    stride_wb,
    stride_wm,
    stride_dzn,
    stride_dzb,
    stride_dzm,
    stride_don,
    stride_dom,
    stride_dbn,
    stride_dbb,
    stride_dpn,
    scale,
    NUM_QUERIES: tl.constexpr,
    Q_PAD: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    """One program per (row, block): computes exact RMSNorm backward dx without materializing Y or dY."""
    row = tl.program_id(0).to(tl.int64)
    blk = tl.program_id(1)
    is_partial = blk == n_blocks

    rstd = tl.load(rstd_ptr + row * stride_rn + blk * stride_rb)
    q_idx = tl.arange(0, Q_PAD)
    q_mask = q_idx < NUM_QUERIES
    w = tl.load(weights_ptr + row * stride_wn + blk * stride_wb + q_idx * stride_wm, mask=q_mask, other=0.0)
    dz = tl.load(dz_ptr + row * stride_dzn + blk * stride_dzb + q_idx * stride_dzm, mask=q_mask, other=0.0) * scale

    dot = tl.zeros((BLOCK_H,), dtype=tl.float32)
    for start in range(0, hidden, BLOCK_H):
        cols = start + tl.arange(0, BLOCK_H)
        mask = cols < hidden
        if is_partial:
            x = tl.load(partial_ptr + row * stride_pn + cols, mask=mask, other=0.0).to(tl.float32)
        else:
            x = tl.load(blocks_ptr + row * stride_bn + blk * stride_bb + cols, mask=mask, other=0.0).to(tl.float32)
        do = tl.load(
            dout_ptr + row * stride_don + q_idx[:, None] * stride_dom + cols[None, :],
            mask=q_mask[:, None] & mask[None, :],
            other=0.0,
        ).to(tl.float32)
        q = tl.load(
            queries_ptr + q_idx[:, None] * stride_qm + cols[None, :],
            mask=q_mask[:, None] & mask[None, :],
            other=0.0,
        ).to(tl.float32)
        dy = tl.sum(w[:, None] * do + dz[:, None] * q, axis=0)
        dot += dy * x

    coeff = rstd * rstd * rstd * tl.sum(dot, axis=0) / hidden

    for start in range(0, hidden, BLOCK_H):
        cols = start + tl.arange(0, BLOCK_H)
        mask = cols < hidden
        if is_partial:
            x = tl.load(partial_ptr + row * stride_pn + cols, mask=mask, other=0.0).to(tl.float32)
        else:
            x = tl.load(blocks_ptr + row * stride_bn + blk * stride_bb + cols, mask=mask, other=0.0).to(tl.float32)
        do = tl.load(
            dout_ptr + row * stride_don + q_idx[:, None] * stride_dom + cols[None, :],
            mask=q_mask[:, None] & mask[None, :],
            other=0.0,
        ).to(tl.float32)
        q = tl.load(
            queries_ptr + q_idx[:, None] * stride_qm + cols[None, :],
            mask=q_mask[:, None] & mask[None, :],
            other=0.0,
        ).to(tl.float32)
        dy = tl.sum(w[:, None] * do + dz[:, None] * q, axis=0)
        dx = rstd * dy - coeff * x
        if is_partial:
            tl.store(dpartial_ptr + row * stride_dpn + cols, dx.to(dpartial_ptr.dtype.element_ty), mask=mask)
        else:
            tl.store(
                dblocks_ptr + row * stride_dbn + blk * stride_dbb + cols,
                dx.to(dblocks_ptr.dtype.element_ty),
                mask=mask,
            )


@triton.jit(do_not_specialize=["n_rows", "hidden"])
def _attnres_bwd_dq_kernel(
    blocks_ptr,
    partial_ptr,
    rstd_ptr,
    dz_ptr,
    dq_partial_ptr,
    n_rows,
    n_blocks,
    hidden,
    stride_bn,
    stride_bb,
    stride_pn,
    stride_rn,
    stride_rb,
    stride_dzn,
    stride_dzb,
    stride_dzm,
    stride_dqs,
    stride_dqm,
    scale,
    NUM_SPLITS: tl.constexpr,
    NUM_QUERIES: tl.constexpr,
    Q_PAD: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    """Deterministic atomic-free split-N reduction for dQ[split, m, h] = s * sum_{row, blk} dz * rstd * X."""
    split = tl.program_id(0)
    cols = tl.program_id(1) * BLOCK_H + tl.arange(0, BLOCK_H)
    mask = cols < hidden
    q_idx = tl.arange(0, Q_PAD)
    q_mask = q_idx < NUM_QUERIES

    chunk = (n_rows + NUM_SPLITS - 1) // NUM_SPLITS
    row_start = split * chunk
    row_end = tl.minimum(n_rows, row_start + chunk)
    total_blocks = n_blocks + 1

    acc = tl.zeros((Q_PAD, BLOCK_H), dtype=tl.float32)
    for row in range(row_start, row_end):
        row64 = row.to(tl.int64)
        for blk in range(0, total_blocks):
            rstd = tl.load(rstd_ptr + row64 * stride_rn + blk * stride_rb)
            if blk == n_blocks:
                x = tl.load(partial_ptr + row64 * stride_pn + cols, mask=mask, other=0.0).to(tl.float32)
            else:
                x = tl.load(blocks_ptr + row64 * stride_bn + blk * stride_bb + cols, mask=mask, other=0.0).to(
                    tl.float32
                )
            dz = (
                tl.load(dz_ptr + row64 * stride_dzn + blk * stride_dzb + q_idx * stride_dzm, mask=q_mask, other=0.0)
                * (rstd * scale)
            )
            acc += dz[:, None] * x[None, :]

    tl.store(
        dq_partial_ptr + split * stride_dqs + q_idx[:, None] * stride_dqm + cols[None, :],
        acc,
        mask=q_mask[:, None] & mask[None, :],
    )


class _FusedBlockAttentionResidual(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        block_states: torch.Tensor,
        partial_block_states: torch.Tensor,
        queries: torch.Tensor,
        eps: float,
    ) -> torch.Tensor:
        lead_shape = partial_block_states.shape[:-1]
        hidden = partial_block_states.shape[-1]
        n_blocks = block_states.shape[-2]
        num_queries = queries.shape[0]
        q_pad = triton.next_power_of_2(num_queries)
        n_rows = partial_block_states.numel() // hidden

        blocks_3d = block_states.contiguous().view(n_rows, n_blocks, hidden)
        partial_2d = partial_block_states.contiguous().view(n_rows, hidden)
        queries_2d = queries.float().contiguous().view(num_queries, hidden)
        total_blocks = n_blocks + 1
        scale = hidden**-0.5

        rstd = torch.empty((n_rows, total_blocks), device=partial_2d.device, dtype=torch.float32)
        logits = torch.empty((n_rows, total_blocks, num_queries), device=partial_2d.device, dtype=torch.float32)
        _attnres_scores_kernel[(n_rows, total_blocks)](
            blocks_3d,
            partial_2d,
            queries_2d,
            rstd,
            logits,
            n_rows,
            n_blocks,
            hidden,
            blocks_3d.stride(0),
            blocks_3d.stride(1),
            partial_2d.stride(0),
            queries_2d.stride(0),
            rstd.stride(0),
            rstd.stride(1),
            logits.stride(0),
            logits.stride(1),
            logits.stride(2),
            float(eps),
            float(scale),
            NUM_QUERIES=num_queries,
            Q_PAD=q_pad,
            BLOCK_H=_BLOCK_H,
        )
        weights = torch.softmax(logits, dim=-2)
        out = torch.empty((n_rows, num_queries, hidden), device=partial_2d.device, dtype=torch.float32)
        _attnres_combine_kernel[(n_rows, triton.cdiv(hidden, _BLOCK_H))](
            blocks_3d,
            partial_2d,
            rstd,
            weights,
            out,
            n_rows,
            n_blocks,
            hidden,
            blocks_3d.stride(0),
            blocks_3d.stride(1),
            partial_2d.stride(0),
            rstd.stride(0),
            rstd.stride(1),
            weights.stride(0),
            weights.stride(1),
            weights.stride(2),
            out.stride(0),
            out.stride(1),
            NUM_QUERIES=num_queries,
            Q_PAD=q_pad,
            BLOCK_H=_BLOCK_H,
        )

        ctx.save_for_backward(blocks_3d, partial_2d, queries_2d, rstd, weights)
        ctx.block_shape = block_states.shape
        ctx.partial_shape = partial_block_states.shape
        ctx.query_shape = queries.shape
        ctx.query_dtype = queries.dtype
        ctx.scale = float(scale)
        return out.view(*lead_shape, num_queries, hidden)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        blocks_3d, partial_2d, queries_2d, rstd, weights = ctx.saved_tensors
        n_rows, n_blocks, hidden = blocks_3d.shape
        num_queries = queries_2d.shape[0]
        q_pad = triton.next_power_of_2(num_queries)
        total_blocks = n_blocks + 1
        dout = grad_out.float().contiguous().view(n_rows, num_queries, hidden)

        dw = torch.empty((n_rows, total_blocks, num_queries), device=dout.device, dtype=torch.float32)
        _attnres_bwd_dw_kernel[(n_rows, total_blocks)](
            blocks_3d,
            partial_2d,
            rstd,
            dout,
            dw,
            n_rows,
            n_blocks,
            hidden,
            blocks_3d.stride(0),
            blocks_3d.stride(1),
            partial_2d.stride(0),
            rstd.stride(0),
            rstd.stride(1),
            dout.stride(0),
            dout.stride(1),
            dw.stride(0),
            dw.stride(1),
            dw.stride(2),
            NUM_QUERIES=num_queries,
            Q_PAD=q_pad,
            BLOCK_H=_BLOCK_H,
        )
        dz = weights * (dw - (weights * dw).sum(dim=-2, keepdim=True))

        dblocks = torch.empty_like(blocks_3d)
        dpartial = torch.empty_like(partial_2d)
        _attnres_bwd_dx_kernel[(n_rows, total_blocks)](
            blocks_3d,
            partial_2d,
            queries_2d,
            rstd,
            weights,
            dz,
            dout,
            dblocks,
            dpartial,
            n_rows,
            n_blocks,
            hidden,
            blocks_3d.stride(0),
            blocks_3d.stride(1),
            partial_2d.stride(0),
            queries_2d.stride(0),
            rstd.stride(0),
            rstd.stride(1),
            weights.stride(0),
            weights.stride(1),
            weights.stride(2),
            dz.stride(0),
            dz.stride(1),
            dz.stride(2),
            dout.stride(0),
            dout.stride(1),
            dblocks.stride(0),
            dblocks.stride(1),
            dpartial.stride(0),
            ctx.scale,
            NUM_QUERIES=num_queries,
            Q_PAD=q_pad,
            BLOCK_H=_BLOCK_H,
        )

        dqueries = None
        if ctx.needs_input_grad[2]:
            splits = min(_DQ_SPLITS, n_rows)
            dq_partial = torch.empty((splits, num_queries, hidden), device=dout.device, dtype=torch.float32)
            _attnres_bwd_dq_kernel[(splits, triton.cdiv(hidden, _BLOCK_H))](
                blocks_3d,
                partial_2d,
                rstd,
                dz,
                dq_partial,
                n_rows,
                n_blocks,
                hidden,
                blocks_3d.stride(0),
                blocks_3d.stride(1),
                partial_2d.stride(0),
                rstd.stride(0),
                rstd.stride(1),
                dz.stride(0),
                dz.stride(1),
                dz.stride(2),
                dq_partial.stride(0),
                dq_partial.stride(1),
                ctx.scale,
                NUM_SPLITS=splits,
                NUM_QUERIES=num_queries,
                Q_PAD=q_pad,
                BLOCK_H=_BLOCK_H,
            )
            dqueries = dq_partial.sum(dim=0).to(ctx.query_dtype).view(ctx.query_shape)

        return dblocks.view(ctx.block_shape), dpartial.view(ctx.partial_shape), dqueries, None


def supports_fused_block_attention_residual(
    block_states: torch.Tensor, partial_block_states: torch.Tensor, queries: torch.Tensor, norm: torch.nn.Module
) -> bool:
    """Whether the streaming Triton residual kernel serves this call cleanly."""
    num_queries = queries.shape[0]
    n_blocks = block_states.shape[-2]
    return (
        _INKLING2_KERNELS_ENABLED
        and partial_block_states.is_cuda
        and partial_block_states.numel() > 0
        and block_states.dtype in (torch.bfloat16, torch.float16, torch.float32)
        and partial_block_states.dtype in (torch.bfloat16, torch.float16, torch.float32)
        and getattr(norm, "weight", None) is None
        and 1 <= num_queries <= _MAX_QUERIES_SUPPORTED
        and 0 <= n_blocks <= _MAX_BLOCKS_SUPPORTED
    )


def fused_block_attention_residual(
    block_states: torch.Tensor, partial_block_states: torch.Tensor, queries: torch.Tensor, eps: float = 1e-6
) -> torch.Tensor:
    """Returns `[..., M, H]` fp32 weighted block-residual outputs without materializing stacked fp32 states."""
    return _FusedBlockAttentionResidual.apply(block_states, partial_block_states, queries, eps)


# ---------------------------------------------------------------------------
# 3. Fused Packed Dynamic Short Convolution (eliminates 5D fp32 unfold().flip())
# ---------------------------------------------------------------------------


@triton.jit(do_not_specialize=["seq_len", "hidden"])
def _dyn_sconv_fwd_kernel(
    x_ptr,
    dyn_w_ptr,
    static_w_ptr,
    pos_ptr,
    out_ptr,
    seq_len,
    hidden,
    head_dim,
    scale,
    KERNEL_SIZE: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    """One program per (token t, h_tile) on a packed [1, T, H] row."""
    t = tl.program_id(0)
    cols = tl.program_id(1) * BLOCK_H + tl.arange(0, BLOCK_H)
    mask = cols < hidden
    head_idx = cols // head_dim
    pos_t = tl.load(pos_ptr + t)

    x_cur = tl.load(x_ptr + t.to(tl.int64) * hidden + cols, mask=mask, other=0.0).to(tl.float32)
    acc = x_cur

    for lag in tl.static_range(KERNEL_SIZE):
        valid = mask & (lag <= pos_t) & (t >= lag)
        src_t = tl.where(valid, t - lag, 0).to(tl.int64)
        x_lag = tl.load(x_ptr + src_t * hidden + cols, mask=valid, other=0.0).to(tl.float32)
        # static_w: [H, K], dyn_w: [T, num_heads, K]
        w_s = tl.load(static_w_ptr + cols * KERNEL_SIZE + lag, mask=valid, other=0.0).to(tl.float32)
        w_d = tl.load(
            dyn_w_ptr + (t.to(tl.int64) * (hidden // head_dim) + head_idx) * KERNEL_SIZE + lag,
            mask=valid,
            other=0.0,
        ).to(tl.float32)
        acc += (w_s + w_d) * x_lag

    tl.store(out_ptr + t.to(tl.int64) * hidden + cols, (acc * scale).to(out_ptr.dtype.element_ty), mask=mask)


@triton.jit(do_not_specialize=["seq_len", "hidden"])
def _dyn_sconv_bwd_kernel(
    x_ptr,
    dyn_w_ptr,
    static_w_ptr,
    pos_ptr,
    dout_ptr,
    dx_ptr,
    ddyn_w_ptr,
    dstatic_w_partial_ptr,
    seq_len,
    hidden,
    head_dim,
    scale,
    KERNEL_SIZE: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    """Computes exact dx (gather over future taps t+lag) and per-token head-reduced ddyn_w."""
    t = tl.program_id(0)
    cols = tl.program_id(1) * BLOCK_H + tl.arange(0, BLOCK_H)
    mask = cols < hidden
    head_idx = cols // head_dim
    num_heads = hidden // head_dim

    dout_t = tl.load(dout_ptr + t.to(tl.int64) * hidden + cols, mask=mask, other=0.0).to(tl.float32) * scale
    pos_t = tl.load(pos_ptr + t)

    # dx[t] = dout[t]*scale + sum_{lag=0..K-1} (t+lag < T and lag <= pos[t+lag]) * w[t+lag, lag] * dout[t+lag]*scale
    dx = dout_t
    for lag in tl.static_range(KERNEL_SIZE):
        fut_t = t + lag
        in_seq = fut_t < seq_len
        safe_fut = tl.where(in_seq, fut_t, 0)
        pos_fut = tl.load(pos_ptr + safe_fut)
        valid = mask & in_seq & (lag <= pos_fut)
        dout_fut = tl.load(dout_ptr + safe_fut.to(tl.int64) * hidden + cols, mask=valid, other=0.0).to(tl.float32) * scale
        w_s = tl.load(static_w_ptr + cols * KERNEL_SIZE + lag, mask=valid, other=0.0).to(tl.float32)
        w_d = tl.load(
            dyn_w_ptr + (safe_fut.to(tl.int64) * num_heads + head_idx) * KERNEL_SIZE + lag,
            mask=valid,
            other=0.0,
        ).to(tl.float32)
        dx += (w_s + w_d) * dout_fut
    tl.store(dx_ptr + t.to(tl.int64) * hidden + cols, dx.to(dx_ptr.dtype.element_ty), mask=mask)

    # Accumulate per-(t, h, lag) product = dout_t * x[t - lag] into ddyn_w (atomic-free if head_dim <= BLOCK_H,
    # here write per-channel product to dstatic_w_partial [T, H, K] or reduce in torch when needed).
    for lag in tl.static_range(KERNEL_SIZE):
        valid = mask & (lag <= pos_t) & (t >= lag)
        src_t = tl.where(valid, t - lag, 0).to(tl.int64)
        x_lag = tl.load(x_ptr + src_t * hidden + cols, mask=valid, other=0.0).to(tl.float32)
        prod = tl.where(valid, dout_t * x_lag, 0.0)
        tl.store(
            dstatic_w_partial_ptr + (t.to(tl.int64) * hidden + cols) * KERNEL_SIZE + lag,
            prod,
            mask=mask,
        )


class _FusedDynamicShortConv(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        hidden_states: torch.Tensor,
        dynamic_weights: torch.Tensor,
        static_weight_t: torch.Tensor,
        positions: torch.Tensor,
        num_heads: int,
        kernel_size: int,
    ) -> torch.Tensor:
        # hidden_states: [1, T, H], dynamic_weights: [1, T, num_heads, K] fp32, static_weight_t: [H, K] fp32
        _, seq_len, hidden = hidden_states.shape
        head_dim = hidden // num_heads
        scale = 1.0 / math.sqrt(2 * kernel_size + 1)

        x = hidden_states.contiguous()
        dw = dynamic_weights.float().contiguous()
        sw = static_weight_t.float().contiguous()
        pos = positions.contiguous()
        out = torch.empty_like(x)

        _dyn_sconv_fwd_kernel[(seq_len, triton.cdiv(hidden, _BLOCK_H))](
            x, dw, sw, pos, out, seq_len, hidden, head_dim, float(scale), KERNEL_SIZE=kernel_size, BLOCK_H=_BLOCK_H
        )
        ctx.save_for_backward(x, dw, sw, pos)
        ctx.num_heads = num_heads
        ctx.kernel_size = kernel_size
        ctx.scale = float(scale)
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        x, dw, sw, pos = ctx.saved_tensors
        _, seq_len, hidden = x.shape
        head_dim = hidden // ctx.num_heads
        k = ctx.kernel_size
        dx = torch.empty_like(x)
        # [T, H, K] fp32 reduced across head_dim -> ddyn_w [1, T, num_heads, K] and across T -> dstatic_w [H, K]
        # Processed in chunks of T if needed; for typical K=4, T=8192, H=2304 -> 288 MB transient vs >1.2 GB unfold.
        prod = torch.empty((seq_len, hidden, k), device=x.device, dtype=torch.float32)
        _dyn_sconv_bwd_kernel[(seq_len, triton.cdiv(hidden, _BLOCK_H))](
            x, dw, sw, pos, grad_out.contiguous(), dx, dw, prod,
            seq_len, hidden, head_dim, ctx.scale, KERNEL_SIZE=k, BLOCK_H=_BLOCK_H,
        )
        ddyn_w = prod.view(1, seq_len, ctx.num_heads, head_dim, k).sum(dim=3)
        dstatic_w = prod.sum(dim=0)
        return dx, ddyn_w, dstatic_w, None, None, None


def fused_dynamic_short_conv(
    hidden_states: torch.Tensor,
    dynamic_weights: torch.Tensor,
    static_weight_t: torch.Tensor,
    positions: torch.Tensor,
    num_heads: int,
    kernel_size: int,
) -> torch.Tensor:
    """Packed-row dynamic short convolution on CUDA without 5D unfold materialization."""
    return _FusedDynamicShortConv.apply(hidden_states, dynamic_weights, static_weight_t, positions, num_heads, kernel_size)


# ---------------------------------------------------------------------------
# 4. Split-KV Fused Triton Decode Attention (relative bias + sliding window + sinks)
# ---------------------------------------------------------------------------


@triton.jit
def _relative_sink_decode_split_kernel(
    Q_ptr,
    K_ptr,
    V_ptr,
    Bias_ptr,
    PartialOut_ptr,
    PartialLse_ptr,
    stride_qb,
    stride_qh,
    stride_qd,
    stride_kb,
    stride_kh,
    stride_kn,
    stride_kd,
    stride_vb,
    stride_vh,
    stride_vn,
    stride_vd,
    stride_bb,
    stride_bh,
    stride_be,
    stride_pob,
    stride_poh,
    stride_pos,
    stride_pod,
    stride_plb,
    stride_plh,
    stride_pls,
    gqa_group_size: tl.constexpr,
    kv_len,
    q_pos_offset,
    rel_extent: tl.constexpr,
    sliding_window: tl.constexpr,
    has_window: tl.constexpr,
    scale,
    NUM_SPLITS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    b = tl.program_id(0)
    h = tl.program_id(1)
    s = tl.program_id(2)
    kv_h = h // gqa_group_size

    q_pos = q_pos_offset
    end_n = tl.minimum(kv_len, q_pos + 1)
    start_n = tl.maximum(0, q_pos - sliding_window + 1) if has_window else 0
    total_active = tl.maximum(0, end_n - start_n)

    chunk = (total_active + NUM_SPLITS - 1) // NUM_SPLITS
    chunk = ((chunk + BLOCK_N - 1) // BLOCK_N) * BLOCK_N
    split_start = start_n + s * chunk
    split_end = tl.minimum(end_n, split_start + chunk)

    offs_d = tl.arange(0, HEAD_DIM)
    po_off = b * stride_pob + h * stride_poh + s * stride_pos + offs_d * stride_pod
    pl_off = b * stride_plb + h * stride_plh + s * stride_pls

    if split_start >= split_end:
        tl.store(PartialOut_ptr + po_off, tl.zeros([HEAD_DIM], dtype=tl.float32))
        tl.store(PartialLse_ptr + pl_off, -float("inf"))
        return

    q = tl.load(Q_ptr + b * stride_qb + h * stride_qh + offs_d * stride_qd).to(tl.float32) * scale
    m_i = -float("inf")
    l_i = 0.0
    acc = tl.zeros([HEAD_DIM], dtype=tl.float32)

    k_base = K_ptr + b * stride_kb + kv_h * stride_kh
    v_base = V_ptr + b * stride_vb + kv_h * stride_vh
    b_base = Bias_ptr + b * stride_bb + h * stride_bh

    for block_start in range(split_start, split_end, BLOCK_N):
        offs_n = block_start + tl.arange(0, BLOCK_N)
        valid = offs_n < split_end
        k = tl.load(
            k_base + offs_n[:, None] * stride_kn + offs_d[None, :] * stride_kd, mask=valid[:, None], other=0.0
        ).to(tl.float32)
        qk = tl.sum(k * q[None, :], axis=1)
        dist = q_pos - offs_n
        in_rel = valid & (dist >= 0) & (dist < rel_extent)
        safe_dist = tl.where(in_rel, dist, 0)
        rel_bias = tl.load(b_base + safe_dist * stride_be, mask=in_rel, other=0.0).to(tl.float32)
        qk = tl.where(valid, qk + rel_bias, -float("inf"))

        m_ij = tl.max(qk, axis=0)
        m_new = tl.maximum(m_i, m_ij)
        alpha = tl.exp(m_i - m_new)
        p = tl.where(valid, tl.exp(qk - m_new), 0.0)
        v = tl.load(
            v_base + offs_n[:, None] * stride_vn + offs_d[None, :] * stride_vd, mask=valid[:, None], other=0.0
        ).to(tl.float32)
        acc = acc * alpha + tl.sum(p[:, None] * v, axis=0)
        l_i = l_i * alpha + tl.sum(p, axis=0)
        m_i = m_new

    lse = m_i + tl.log(tl.maximum(l_i, 1e-38))
    inv_l = tl.where(l_i > 0.0, 1.0 / l_i, 0.0)
    tl.store(PartialOut_ptr + po_off, acc * inv_l)
    tl.store(PartialLse_ptr + pl_off, lse)


@triton.jit
def _relative_sink_combine_kernel(
    PartialOut_ptr,
    PartialLse_ptr,
    Sinks_ptr,
    Out_ptr,
    stride_pob,
    stride_poh,
    stride_pos,
    stride_pod,
    stride_plb,
    stride_plh,
    stride_pls,
    stride_sb,
    stride_sh,
    stride_ob,
    stride_oh,
    stride_od,
    NUM_SPLITS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
):
    b = tl.program_id(0)
    h = tl.program_id(1)
    offs_s = tl.arange(0, NUM_SPLITS)
    offs_d = tl.arange(0, HEAD_DIM)

    lses = tl.load(PartialLse_ptr + b * stride_plb + h * stride_plh + offs_s * stride_pls)
    m_max = tl.max(lses, axis=0)
    w = tl.where(lses > -1e30, tl.exp(lses - m_max), 0.0)
    l_tot = tl.sum(w, axis=0)
    global_lse = tl.where(l_tot > 0.0, m_max + tl.log(tl.maximum(l_tot, 1e-38)), -float("inf"))

    sink_val = tl.load(Sinks_ptr + b * stride_sb + h * stride_sh).to(tl.float32)
    sink_scale = tl.sigmoid(global_lse - sink_val)
    norm_w = tl.where(l_tot > 0.0, (w / l_tot) * sink_scale, 0.0)

    po = tl.load(
        PartialOut_ptr + b * stride_pob + h * stride_poh + offs_s[:, None] * stride_pos + offs_d[None, :] * stride_pod
    )
    out = tl.sum(norm_w[:, None] * po, axis=0)
    tl.store(Out_ptr + b * stride_ob + h * stride_oh + offs_d * stride_od, out.to(Out_ptr.dtype.element_ty))


def _choose_decode_splits(batch: int, num_heads: int, active_kv: int) -> int:
    base_ctas = batch * num_heads
    if active_kv <= 256:
        return 1
    if base_ctas <= 32:
        return 16 if active_kv >= 2048 else 8
    if base_ctas <= 128:
        return 4 if active_kv >= 2048 else 2
    return 2 if active_kv >= 4096 else 1


def fused_relative_sink_decode(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    position_bias: torch.Tensor,
    sinks: torch.Tensor,
    scaling: float,
    sliding_window: int | None = None,
    q_pos: int | None = None,
) -> torch.Tensor:
    """Fused Split-KV decode attention for Inkling 2 (`[B, H, 1, D]`)."""
    batch, num_heads, _, head_dim = query.shape
    _, kv_heads, kv_len, _ = key.shape
    pos = (kv_len - 1) if q_pos is None else int(q_pos)
    active_kv = min(pos + 1, sliding_window) if sliding_window is not None else (pos + 1)
    splits = _choose_decode_splits(batch, num_heads, active_kv)
    rel_extent = position_bias.shape[-1]

    q_2d = query.squeeze(2).contiguous()
    b_2d = position_bias.squeeze(2).contiguous()
    s_2d = sinks.squeeze(2).squeeze(-1).contiguous()
    out_2d = torch.empty((batch, num_heads, head_dim), device=query.device, dtype=query.dtype)
    partial_out = torch.empty((batch, num_heads, splits, head_dim), device=query.device, dtype=torch.float32)
    partial_lse = torch.empty((batch, num_heads, splits), device=query.device, dtype=torch.float32)

    _relative_sink_decode_split_kernel[(batch, num_heads, splits)](
        q_2d,
        key,
        value,
        b_2d,
        partial_out,
        partial_lse,
        q_2d.stride(0),
        q_2d.stride(1),
        q_2d.stride(2),
        key.stride(0),
        key.stride(1),
        key.stride(2),
        key.stride(3),
        value.stride(0),
        value.stride(1),
        value.stride(2),
        value.stride(3),
        b_2d.stride(0),
        b_2d.stride(1),
        b_2d.stride(2),
        partial_out.stride(0),
        partial_out.stride(1),
        partial_out.stride(2),
        partial_out.stride(3),
        partial_lse.stride(0),
        partial_lse.stride(1),
        partial_lse.stride(2),
        gqa_group_size=num_heads // kv_heads,
        kv_len=kv_len,
        q_pos_offset=pos,
        rel_extent=rel_extent,
        sliding_window=sliding_window if sliding_window is not None else 0,
        has_window=sliding_window is not None,
        scale=float(scaling),
        NUM_SPLITS=splits,
        HEAD_DIM=head_dim,
        BLOCK_N=64,
        num_warps=4,
    )
    _relative_sink_combine_kernel[(batch, num_heads)](
        partial_out,
        partial_lse,
        s_2d,
        out_2d,
        partial_out.stride(0),
        partial_out.stride(1),
        partial_out.stride(2),
        partial_out.stride(3),
        partial_lse.stride(0),
        partial_lse.stride(1),
        partial_lse.stride(2),
        s_2d.stride(0),
        s_2d.stride(1),
        out_2d.stride(0),
        out_2d.stride(1),
        out_2d.stride(2),
        NUM_SPLITS=splits,
        HEAD_DIM=head_dim,
        num_warps=2,
    )
    return out_2d.unsqueeze(2)
