"""Fused Triton training and decode kernels for Inkling 2 and Inkling-2-Mini: softcapped SwiGLU, streaming block and
message attention residuals, short and dynamic short convolutions, message gates, and split-KV relative-sink decode."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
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
def _attnres_bwd_dx_1q_single_kernel(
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
    stride_rn,
    stride_rb,
    stride_wn,
    stride_wb,
    stride_dzn,
    stride_dzb,
    stride_don,
    stride_dbn,
    stride_dbb,
    stride_dpn,
    scale,
    BLOCK_H: tl.constexpr,
):
    """Single-pass RMSNorm backward for 1-query attention residuals (keeps x and dy in registers)."""
    row = tl.program_id(0).to(tl.int64)
    blk = tl.program_id(1)
    is_partial = blk == n_blocks

    rstd = tl.load(rstd_ptr + row * stride_rn + blk * stride_rb)
    w = tl.load(weights_ptr + row * stride_wn + blk * stride_wb)
    dz = tl.load(dz_ptr + row * stride_dzn + blk * stride_dzb) * scale

    cols = tl.arange(0, BLOCK_H)
    mask = cols < hidden
    if is_partial:
        x = tl.load(partial_ptr + row * stride_pn + cols, mask=mask, other=0.0).to(tl.float32)
    else:
        x = tl.load(blocks_ptr + row * stride_bn + blk * stride_bb + cols, mask=mask, other=0.0).to(tl.float32)
    do = tl.load(dout_ptr + row * stride_don + cols, mask=mask, other=0.0).to(tl.float32)
    q = tl.load(queries_ptr + cols, mask=mask, other=0.0).to(tl.float32)

    dy = w * do + dz * q
    coeff = rstd * rstd * rstd * tl.sum(dy * x, axis=0) / hidden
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

        block_h = 256 if hidden <= 256 else _BLOCK_H
        warps = 8 if block_h >= 512 else 4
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
            BLOCK_H=block_h,
            num_warps=warps,
        )
        weights = torch.softmax(logits, dim=-2)
        out = torch.empty((n_rows, num_queries, hidden), device=partial_2d.device, dtype=torch.float32)
        _attnres_combine_kernel[(n_rows, triton.cdiv(hidden, block_h))](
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
            BLOCK_H=block_h,
            num_warps=warps,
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
        block_h = 256 if hidden <= 256 else _BLOCK_H
        warps = 8 if block_h >= 512 else 4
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
            BLOCK_H=block_h,
            num_warps=warps,
        )
        dz = weights * (dw - (weights * dw).sum(dim=-2, keepdim=True))

        dblocks = torch.empty_like(blocks_3d)
        dpartial = torch.empty_like(partial_2d)
        if num_queries == 1 and hidden <= 4096:
            single_block = max(64, triton.next_power_of_2(hidden))
            _attnres_bwd_dx_1q_single_kernel[(n_rows, total_blocks)](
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
                rstd.stride(0),
                rstd.stride(1),
                weights.stride(0),
                weights.stride(1),
                dz.stride(0),
                dz.stride(1),
                dout.stride(0),
                dblocks.stride(0),
                dblocks.stride(1),
                dpartial.stride(0),
                ctx.scale,
                BLOCK_H=single_block,
                num_warps=8 if single_block >= 1024 else 4,
            )
        else:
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
                BLOCK_H=block_h,
                num_warps=warps,
            )

        dqueries = None
        if ctx.needs_input_grad[2]:
            splits = min(_DQ_SPLITS, n_rows)
            dq_partial = torch.empty((splits, num_queries, hidden), device=dout.device, dtype=torch.float32)
            _attnres_bwd_dq_kernel[(splits, triton.cdiv(hidden, block_h))](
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
                BLOCK_H=block_h,
                num_warps=warps,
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
    if block_states.shape[-2] == 0:
        hidden = partial_block_states.shape[-1]
        y = F.rms_norm(partial_block_states.float(), (hidden,), None, float(eps))
        if queries.requires_grad:
            y = y + 0.0 * queries.float().sum()
        if block_states.requires_grad:
            y = y + 0.0 * block_states.float().sum()
        return y.unsqueeze(-2).expand(*partial_block_states.shape[:-1], queries.shape[0], hidden)
    return _FusedBlockAttentionResidual.apply(block_states, partial_block_states, queries, eps)


# ---------------------------------------------------------------------------
# 3. Fused Short Convolution & Dynamic Short Convolution (single-doc + packed)
# ---------------------------------------------------------------------------


@triton.jit(do_not_specialize=["batch_size", "seq_len", "hidden"])
def _short_conv_fwd_kernel(
    x_ptr,
    w_ptr,
    bias_ptr,
    pos_ptr,
    out_ptr,
    batch_size,
    seq_len,
    hidden,
    scale,
    HAS_BIAS: tl.constexpr,
    HAS_POS: tl.constexpr,
    KERNEL_SIZE: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    """Fused depthwise causal short conv + residual + 1/sqrt(K+1) on [B, T, H] without fp32 transposes."""
    pid_0 = tl.program_id(0)
    t_blocks = (seq_len + BLOCK_T - 1) // BLOCK_T
    b = (pid_0 // t_blocks).to(tl.int64)
    t0 = (pid_0 % t_blocks) * BLOCK_T

    t_offs = t0 + tl.arange(0, BLOCK_T)
    t_in = t_offs < seq_len
    cols = tl.program_id(1) * BLOCK_H + tl.arange(0, BLOCK_H)
    col_mask = cols < hidden
    rc_mask = t_in[:, None] & col_mask[None, :]

    pos_t = tl.load(pos_ptr + t_offs, mask=t_in, other=0) if HAS_POS else t_offs
    base_b = b * seq_len

    acc = tl.load(
        x_ptr + (base_b + t_offs[:, None]) * hidden + cols[None, :],
        mask=rc_mask,
        other=0.0,
    ).to(tl.float32)
    if HAS_BIAS:
        bias_v = tl.load(bias_ptr + cols, mask=col_mask, other=0.0).to(tl.float32)
        acc += bias_v[None, :]

    for lag in tl.static_range(KERNEL_SIZE):
        w_lag = tl.load(w_ptr + cols * KERNEL_SIZE + (KERNEL_SIZE - 1 - lag), mask=col_mask, other=0.0).to(tl.float32)
        valid_t = t_in & (t_offs >= lag) & (lag <= pos_t)
        src_t = tl.where(valid_t, t_offs - lag, 0)
        x_lag = tl.load(
            x_ptr + (base_b + src_t[:, None]) * hidden + cols[None, :],
            mask=valid_t[:, None] & col_mask[None, :],
            other=0.0,
        ).to(tl.float32)
        acc += x_lag * w_lag[None, :]

    tl.store(
        out_ptr + (base_b + t_offs[:, None]) * hidden + cols[None, :],
        (acc * scale).to(out_ptr.dtype.element_ty),
        mask=rc_mask,
    )


@triton.jit(do_not_specialize=["batch_size", "seq_len", "hidden"])
def _short_conv_bwd_dx_kernel(
    w_ptr,
    pos_ptr,
    dout_ptr,
    dx_ptr,
    batch_size,
    seq_len,
    hidden,
    scale,
    HAS_POS: tl.constexpr,
    KERNEL_SIZE: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    """Exact input gradient dx for fused short convolution."""
    pid_0 = tl.program_id(0)
    t_blocks = (seq_len + BLOCK_T - 1) // BLOCK_T
    b = (pid_0 // t_blocks).to(tl.int64)
    t0 = (pid_0 % t_blocks) * BLOCK_T

    t_offs = t0 + tl.arange(0, BLOCK_T)
    t_in = t_offs < seq_len
    cols = tl.program_id(1) * BLOCK_H + tl.arange(0, BLOCK_H)
    col_mask = cols < hidden
    rc_mask = t_in[:, None] & col_mask[None, :]
    base_b = b * seq_len

    dx = (
        tl.load(dout_ptr + (base_b + t_offs[:, None]) * hidden + cols[None, :], mask=rc_mask, other=0.0).to(tl.float32)
        * scale
    )
    for lag in tl.static_range(KERNEL_SIZE):
        w_lag = tl.load(w_ptr + cols * KERNEL_SIZE + (KERNEL_SIZE - 1 - lag), mask=col_mask, other=0.0).to(tl.float32)
        fut_t = t_offs + lag
        in_seq = t_in & (fut_t < seq_len)
        safe_fut = tl.where(in_seq, fut_t, 0)
        pos_fut = tl.load(pos_ptr + safe_fut, mask=in_seq, other=0) if HAS_POS else safe_fut
        valid_f = in_seq & (lag <= pos_fut)
        dout_fut = (
            tl.load(
                dout_ptr + (base_b + safe_fut[:, None]) * hidden + cols[None, :],
                mask=valid_f[:, None] & col_mask[None, :],
                other=0.0,
            ).to(tl.float32)
            * scale
        )
        dx += dout_fut * w_lag[None, :]

    tl.store(
        dx_ptr + (base_b + t_offs[:, None]) * hidden + cols[None, :],
        dx.to(dx_ptr.dtype.element_ty),
        mask=rc_mask,
    )


@triton.jit(do_not_specialize=["total_bt", "seq_len", "hidden"])
def _short_conv_bwd_dw_kernel(
    x_ptr,
    pos_ptr,
    dout_ptr,
    dw_partial_ptr,
    db_partial_ptr,
    total_bt,
    seq_len,
    hidden,
    scale,
    HAS_POS: tl.constexpr,
    COMPUTE_DB: tl.constexpr,
    KERNEL_SIZE: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    """Atomic-free split-reduction for conv1d weight [H, K] and optional bias [H] gradients."""
    split = tl.program_id(0)
    cols = tl.program_id(1) * BLOCK_H + tl.arange(0, BLOCK_H)
    lag = tl.program_id(2)
    col_mask = cols < hidden

    chunk = (total_bt + NUM_SPLITS - 1) // NUM_SPLITS
    bt_start = split * chunk
    bt_end = tl.minimum(total_bt, bt_start + chunk)

    acc_w = tl.zeros((BLOCK_H,), dtype=tl.float32)
    acc_b = tl.zeros((BLOCK_H,), dtype=tl.float32)
    for bt in range(bt_start, bt_end):
        bt64 = bt.to(tl.int64)
        b = bt64 // seq_len
        t = bt64 - b * seq_len
        pos_t = tl.load(pos_ptr + t) if HAS_POS else t
        dout_t = tl.load(dout_ptr + bt64 * hidden + cols, mask=col_mask, other=0.0).to(tl.float32) * scale
        if COMPUTE_DB and lag == 0:
            acc_b += dout_t
        valid_t = (t >= lag) & (lag <= pos_t)
        src_bt = b * seq_len + tl.where(valid_t, t - lag, 0)
        x_lag = tl.load(x_ptr + src_bt * hidden + cols, mask=col_mask & valid_t, other=0.0).to(tl.float32)
        acc_w += tl.where(valid_t, dout_t * x_lag, 0.0)

    w_col = KERNEL_SIZE - 1 - lag
    tl.store(
        dw_partial_ptr + (split.to(tl.int64) * hidden + cols) * KERNEL_SIZE + w_col,
        acc_w,
        mask=col_mask,
    )
    if COMPUTE_DB and lag == 0:
        tl.store(db_partial_ptr + split.to(tl.int64) * hidden + cols, acc_b, mask=col_mask)


class _FusedShortConv(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        hidden_states: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor | None,
        positions: torch.Tensor | None,
        kernel_size: int,
    ) -> torch.Tensor:
        batch_size, seq_len, hidden = hidden_states.shape
        scale = 1.0 / math.sqrt(kernel_size + 1)
        x = hidden_states.contiguous()
        w = weight.contiguous()
        b_t = bias.contiguous() if bias is not None else w
        has_pos = positions is not None
        pos = positions.contiguous() if has_pos else x
        out = torch.empty_like(x)

        block_t, block_h = 16, 128
        grid = (batch_size * triton.cdiv(seq_len, block_t), triton.cdiv(hidden, block_h))
        _short_conv_fwd_kernel[grid](
            x,
            w,
            b_t,
            pos,
            out,
            batch_size,
            seq_len,
            hidden,
            float(scale),
            HAS_BIAS=bias is not None,
            HAS_POS=has_pos,
            KERNEL_SIZE=kernel_size,
            BLOCK_T=block_t,
            BLOCK_H=block_h,
            num_warps=4,
        )
        ctx.save_for_backward(x, w, positions if has_pos else torch.empty(0, device=x.device, dtype=torch.long))
        ctx.has_pos = has_pos
        ctx.has_bias = bias is not None
        ctx.bias_dtype = bias.dtype if bias is not None else x.dtype
        ctx.kernel_size = kernel_size
        ctx.scale = float(scale)
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        x, w, pos = ctx.saved_tensors
        batch_size, seq_len, hidden = x.shape
        k = ctx.kernel_size
        dout = grad_out.contiguous()

        dx = None
        if ctx.needs_input_grad[0]:
            dx = torch.empty_like(x)
            block_t, block_h = 16, 128
            grid = (batch_size * triton.cdiv(seq_len, block_t), triton.cdiv(hidden, block_h))
            _short_conv_bwd_dx_kernel[grid](
                w,
                pos,
                dout,
                dx,
                batch_size,
                seq_len,
                hidden,
                ctx.scale,
                HAS_POS=ctx.has_pos,
                KERNEL_SIZE=k,
                BLOCK_T=block_t,
                BLOCK_H=block_h,
                num_warps=4,
            )

        dw = None
        db = None
        need_dw = ctx.needs_input_grad[1]
        need_db = ctx.has_bias and ctx.needs_input_grad[2]
        if need_dw or need_db:
            total_bt = batch_size * seq_len
            splits = min(64, total_bt)
            block_h = 256
            dw_partial = torch.empty((splits, hidden, k), device=x.device, dtype=torch.float32)
            db_partial = (
                torch.empty((splits, hidden), device=x.device, dtype=torch.float32)
                if need_db
                else torch.empty(1, device=x.device, dtype=torch.float32)
            )
            _short_conv_bwd_dw_kernel[(splits, triton.cdiv(hidden, block_h), k)](
                x,
                pos,
                dout,
                dw_partial,
                db_partial,
                total_bt,
                seq_len,
                hidden,
                ctx.scale,
                HAS_POS=ctx.has_pos,
                COMPUTE_DB=need_db,
                KERNEL_SIZE=k,
                NUM_SPLITS=splits,
                BLOCK_H=block_h,
                num_warps=4,
            )
            if need_dw:
                dw = dw_partial.sum(dim=0).to(w.dtype)
            if need_db:
                db = db_partial.sum(dim=0).to(ctx.bias_dtype)

        return dx, dw, db, None, None


def fused_short_conv(
    hidden_states: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    positions: torch.Tensor | None,
    kernel_size: int,
) -> torch.Tensor:
    """Fused causal short convolution + residual + 1/sqrt(K+1) on CUDA (single-doc or packed)."""
    return _FusedShortConv.apply(hidden_states, weight, bias, positions, kernel_size)


@triton.jit(do_not_specialize=["seq_len", "hidden"])
def _dyn_sconv_fwd_kernel(
    x_ptr,
    dyn_w_ptr,
    static_w_ptr,
    pos_ptr,
    out_ptr,
    seq_len,
    hidden,
    num_heads,
    head_dim,
    scale,
    HAS_POS: tl.constexpr,
    KERNEL_SIZE: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    """One program per (batch*seq_len token, head): avoids 5D unfold and uses scalar dynamic weights."""
    bt = tl.program_id(0).to(tl.int64)
    h_idx = tl.program_id(1)
    b = bt // seq_len
    t = bt - b * seq_len
    base_b = b * seq_len

    d = tl.arange(0, BLOCK_D)
    mask = d < head_dim
    cols = h_idx * head_dim + d
    pos_t = tl.load(pos_ptr + t) if HAS_POS else t

    x_cur = tl.load(x_ptr + bt * hidden + cols, mask=mask, other=0.0).to(tl.float32)
    acc = x_cur

    for lag in tl.static_range(KERNEL_SIZE):
        valid_t = (lag <= pos_t) & (t >= lag)
        valid = mask & valid_t
        src_bt = base_b + tl.where(valid_t, t - lag, 0)
        x_lag = tl.load(x_ptr + src_bt * hidden + cols, mask=valid, other=0.0).to(tl.float32)
        w_s = tl.load(static_w_ptr + cols * KERNEL_SIZE + lag, mask=valid, other=0.0).to(tl.float32)
        w_d = tl.load(dyn_w_ptr + (bt * num_heads + h_idx) * KERNEL_SIZE + lag).to(tl.float32)
        acc += tl.where(valid, (w_s + w_d) * x_lag, 0.0)

    tl.store(out_ptr + bt * hidden + cols, (acc * scale).to(out_ptr.dtype.element_ty), mask=mask)


@triton.jit(do_not_specialize=["seq_len", "hidden"])
def _dyn_sconv_bwd_dx_ddw_kernel(
    x_ptr,
    dyn_w_ptr,
    static_w_ptr,
    pos_ptr,
    dout_ptr,
    dx_ptr,
    ddyn_w_ptr,
    seq_len,
    hidden,
    num_heads,
    head_dim,
    scale,
    HAS_POS: tl.constexpr,
    COMPUTE_DDW: tl.constexpr,
    KERNEL_SIZE: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    """Computes exact dx and head-reduced ddyn_w in registers with zero intermediate buffers."""
    bt = tl.program_id(0).to(tl.int64)
    h_idx = tl.program_id(1)
    b = bt // seq_len
    t = bt - b * seq_len
    base_b = b * seq_len

    d = tl.arange(0, BLOCK_D)
    mask = d < head_dim
    cols = h_idx * head_dim + d

    dout_t = tl.load(dout_ptr + bt * hidden + cols, mask=mask, other=0.0).to(tl.float32) * scale
    dx = dout_t
    for lag in tl.static_range(KERNEL_SIZE):
        fut_t = t + lag
        in_seq = fut_t < seq_len
        safe_fut = tl.where(in_seq, fut_t, 0)
        pos_fut = tl.load(pos_ptr + safe_fut) if HAS_POS else safe_fut
        valid_f = in_seq & (lag <= pos_fut)
        valid = mask & valid_f
        fut_bt = base_b + safe_fut
        dout_fut = tl.load(dout_ptr + fut_bt * hidden + cols, mask=valid, other=0.0).to(tl.float32) * scale
        w_s = tl.load(static_w_ptr + cols * KERNEL_SIZE + lag, mask=valid, other=0.0).to(tl.float32)
        w_d = tl.load(dyn_w_ptr + (fut_bt * num_heads + h_idx) * KERNEL_SIZE + lag).to(tl.float32)
        dx += tl.where(valid, (w_s + w_d) * dout_fut, 0.0)
    tl.store(dx_ptr + bt * hidden + cols, dx.to(dx_ptr.dtype.element_ty), mask=mask)

    if COMPUTE_DDW:
        pos_t = tl.load(pos_ptr + t) if HAS_POS else t
        for lag in tl.static_range(KERNEL_SIZE):
            valid_t = (lag <= pos_t) & (t >= lag)
            valid = mask & valid_t
            src_bt = base_b + tl.where(valid_t, t - lag, 0)
            x_lag = tl.load(x_ptr + src_bt * hidden + cols, mask=valid, other=0.0).to(tl.float32)
            ddw_val = tl.sum(tl.where(valid, dout_t * x_lag, 0.0), axis=0)
            tl.store(ddyn_w_ptr + (bt * num_heads + h_idx) * KERNEL_SIZE + lag, ddw_val)


@triton.jit(do_not_specialize=["total_bt", "seq_len", "hidden"])
def _dyn_sconv_bwd_dsw_kernel(
    x_ptr,
    pos_ptr,
    dout_ptr,
    dsw_partial_ptr,
    total_bt,
    seq_len,
    hidden,
    scale,
    HAS_POS: tl.constexpr,
    KERNEL_SIZE: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    """Atomic-free split-reduction for static_weight gradient [H, K] (skipped when static_weight is frozen)."""
    split = tl.program_id(0)
    cols = tl.program_id(1) * BLOCK_H + tl.arange(0, BLOCK_H)
    lag = tl.program_id(2)
    col_mask = cols < hidden

    chunk = (total_bt + NUM_SPLITS - 1) // NUM_SPLITS
    bt_start = split * chunk
    bt_end = tl.minimum(total_bt, bt_start + chunk)

    acc = tl.zeros((BLOCK_H,), dtype=tl.float32)
    for bt in range(bt_start, bt_end):
        bt64 = bt.to(tl.int64)
        b = bt64 // seq_len
        t = bt64 - b * seq_len
        pos_t = tl.load(pos_ptr + t) if HAS_POS else t
        valid_t = (t >= lag) & (lag <= pos_t)
        src_bt = b * seq_len + tl.where(valid_t, t - lag, 0)
        dout_t = tl.load(dout_ptr + bt64 * hidden + cols, mask=col_mask & valid_t, other=0.0).to(tl.float32) * scale
        x_lag = tl.load(x_ptr + src_bt * hidden + cols, mask=col_mask & valid_t, other=0.0).to(tl.float32)
        acc += tl.where(valid_t, dout_t * x_lag, 0.0)

    tl.store(
        dsw_partial_ptr + (split.to(tl.int64) * hidden + cols) * KERNEL_SIZE + lag,
        acc,
        mask=col_mask,
    )


class _FusedDynamicShortConv(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        hidden_states: torch.Tensor,
        dynamic_weights: torch.Tensor,
        static_weight_t: torch.Tensor,
        positions: torch.Tensor | None,
        num_heads: int,
        kernel_size: int,
    ) -> torch.Tensor:
        batch_size, seq_len, hidden = hidden_states.shape
        head_dim = hidden // num_heads
        block_d = max(16, triton.next_power_of_2(head_dim))
        scale = 1.0 / math.sqrt(2 * kernel_size + 1)

        x = hidden_states.contiguous()
        dw = dynamic_weights.float().contiguous()
        sw = static_weight_t.float().contiguous()
        has_pos = positions is not None
        pos = positions.contiguous() if has_pos else torch.empty(0, device=x.device, dtype=torch.long)
        out = torch.empty_like(x)

        _dyn_sconv_fwd_kernel[(batch_size * seq_len, num_heads)](
            x,
            dw,
            sw,
            pos,
            out,
            seq_len,
            hidden,
            num_heads,
            head_dim,
            float(scale),
            HAS_POS=has_pos,
            KERNEL_SIZE=kernel_size,
            BLOCK_D=block_d,
            num_warps=4,
        )
        ctx.save_for_backward(x, dw, sw, pos)
        ctx.has_pos = has_pos
        ctx.num_heads = num_heads
        ctx.kernel_size = kernel_size
        ctx.scale = float(scale)
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        x, dw, sw, pos = ctx.saved_tensors
        batch_size, seq_len, hidden = x.shape
        head_dim = hidden // ctx.num_heads
        block_d = max(16, triton.next_power_of_2(head_dim))
        k = ctx.kernel_size
        dout = grad_out.contiguous()

        need_ddw = ctx.needs_input_grad[1]
        dx = torch.empty_like(x)
        ddyn_w = (
            torch.empty((batch_size, seq_len, ctx.num_heads, k), device=x.device, dtype=torch.float32)
            if need_ddw
            else torch.empty(1, device=x.device, dtype=torch.float32)
        )
        _dyn_sconv_bwd_dx_ddw_kernel[(batch_size * seq_len, ctx.num_heads)](
            x,
            dw,
            sw,
            pos,
            dout,
            dx,
            ddyn_w,
            seq_len,
            hidden,
            ctx.num_heads,
            head_dim,
            ctx.scale,
            HAS_POS=ctx.has_pos,
            COMPUTE_DDW=need_ddw,
            KERNEL_SIZE=k,
            BLOCK_D=block_d,
            num_warps=4,
        )

        dstatic_w = None
        if ctx.needs_input_grad[2]:
            total_bt = batch_size * seq_len
            splits = min(64, total_bt)
            block_h = 256
            dsw_partial = torch.empty((splits, hidden, k), device=x.device, dtype=torch.float32)
            _dyn_sconv_bwd_dsw_kernel[(splits, triton.cdiv(hidden, block_h), k)](
                x,
                pos,
                dout,
                dsw_partial,
                total_bt,
                seq_len,
                hidden,
                ctx.scale,
                HAS_POS=ctx.has_pos,
                KERNEL_SIZE=k,
                NUM_SPLITS=splits,
                BLOCK_H=block_h,
                num_warps=4,
            )
            dstatic_w = dsw_partial.sum(dim=0)

        return dx, ddyn_w if need_ddw else None, dstatic_w, None, None, None


def fused_dynamic_short_conv(
    hidden_states: torch.Tensor,
    dynamic_weights: torch.Tensor,
    static_weight_t: torch.Tensor,
    positions: torch.Tensor | None,
    num_heads: int,
    kernel_size: int,
) -> torch.Tensor:
    """Dynamic short convolution on CUDA (single-doc or packed) without 5D unfold materialization."""
    return _FusedDynamicShortConv.apply(
        hidden_states, dynamic_weights, static_weight_t, positions, num_heads, kernel_size
    )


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


# ---------------------------------------------------------------------------
# 5. Fused Inkling-2-Mini Message Gate (Dual RMSNorm-Cat + Gate-Proj-Tanh-Blend)
# ---------------------------------------------------------------------------


@triton.jit(do_not_specialize=["n_rows", "hidden"])
def _dual_rmsnorm_cat_fwd_kernel(
    h_ptr,
    m_ptr,
    out_ptr,
    rstd_h_ptr,
    rstd_m_ptr,
    n_rows,
    hidden,
    eps,
    BLOCK_H: tl.constexpr,
):
    """Single-pass fused [RMSNorm(h) || RMSNorm(m)] written directly in out_dtype."""
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK_H)
    mask = cols < hidden

    h = tl.load(h_ptr + row * hidden + cols, mask=mask, other=0.0).to(tl.float32)
    m = tl.load(m_ptr + row * hidden + cols, mask=mask, other=0.0).to(tl.float32)
    rstd_h = tl.rsqrt(tl.sum(h * h, axis=0) / hidden + eps)
    rstd_m = tl.rsqrt(tl.sum(m * m, axis=0) / hidden + eps)
    tl.store(rstd_h_ptr + row, rstd_h)
    tl.store(rstd_m_ptr + row, rstd_m)

    out_base = row * (2 * hidden)
    tl.store(out_ptr + out_base + cols, (h * rstd_h).to(out_ptr.dtype.element_ty), mask=mask)
    tl.store(out_ptr + out_base + hidden + cols, (m * rstd_m).to(out_ptr.dtype.element_ty), mask=mask)


@triton.jit(do_not_specialize=["n_rows", "hidden"])
def _dual_rmsnorm_cat_bwd_kernel(
    h_ptr,
    m_ptr,
    rstd_h_ptr,
    rstd_m_ptr,
    dout_ptr,
    dh_ptr,
    dm_ptr,
    n_rows,
    hidden,
    BLOCK_H: tl.constexpr,
):
    """Single-pass fused backward for [RMSNorm(h) || RMSNorm(m)]."""
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK_H)
    mask = cols < hidden

    h = tl.load(h_ptr + row * hidden + cols, mask=mask, other=0.0).to(tl.float32)
    m = tl.load(m_ptr + row * hidden + cols, mask=mask, other=0.0).to(tl.float32)
    rstd_h = tl.load(rstd_h_ptr + row)
    rstd_m = tl.load(rstd_m_ptr + row)

    dout_base = row * (2 * hidden)
    dho = tl.load(dout_ptr + dout_base + cols, mask=mask, other=0.0).to(tl.float32)
    dmo = tl.load(dout_ptr + dout_base + hidden + cols, mask=mask, other=0.0).to(tl.float32)

    ch = rstd_h * rstd_h * rstd_h * tl.sum(dho * h, axis=0) / hidden
    cm = rstd_m * rstd_m * rstd_m * tl.sum(dmo * m, axis=0) / hidden
    dh = rstd_h * dho - ch * h
    dm = rstd_m * dmo - cm * m

    tl.store(dh_ptr + row * hidden + cols, dh.to(dh_ptr.dtype.element_ty), mask=mask)
    tl.store(dm_ptr + row * hidden + cols, dm.to(dm_ptr.dtype.element_ty), mask=mask)


class _FusedDualRMSNormCat(torch.autograd.Function):
    @staticmethod
    def forward(ctx, hidden: torch.Tensor, message: torch.Tensor, eps: float, out_dtype: torch.dtype) -> torch.Tensor:
        shape = hidden.shape
        h_dim = shape[-1]
        n_rows = hidden.numel() // h_dim
        h2 = hidden.contiguous().view(n_rows, h_dim)
        m2 = message.contiguous().view(n_rows, h_dim)
        out = torch.empty((n_rows, 2 * h_dim), device=h2.device, dtype=out_dtype)
        rstd_h = torch.empty((n_rows,), device=h2.device, dtype=torch.float32)
        rstd_m = torch.empty((n_rows,), device=h2.device, dtype=torch.float32)

        block_h = max(64, triton.next_power_of_2(h_dim))
        _dual_rmsnorm_cat_fwd_kernel[(n_rows,)](
            h2,
            m2,
            out,
            rstd_h,
            rstd_m,
            n_rows,
            h_dim,
            float(eps),
            BLOCK_H=block_h,
            num_warps=8 if block_h >= 1024 else 4,
        )
        ctx.save_for_backward(h2, m2, rstd_h, rstd_m)
        ctx.shape = shape
        return out.view(*shape[:-1], 2 * h_dim)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        h2, m2, rstd_h, rstd_m = ctx.saved_tensors
        n_rows, h_dim = h2.shape
        dout = grad_out.contiguous().view(n_rows, 2 * h_dim)
        dh = torch.empty_like(h2)
        dm = torch.empty_like(m2)
        block_h = max(64, triton.next_power_of_2(h_dim))
        _dual_rmsnorm_cat_bwd_kernel[(n_rows,)](
            h2,
            m2,
            rstd_h,
            rstd_m,
            dout,
            dh,
            dm,
            n_rows,
            h_dim,
            BLOCK_H=block_h,
            num_warps=8 if block_h >= 1024 else 4,
        )
        return dh.view(ctx.shape), dm.view(ctx.shape), None, None


def fused_dual_rms_norm_cat(
    hidden: torch.Tensor, message: torch.Tensor, eps: float, out_dtype: torch.dtype
) -> torch.Tensor:
    """Computes `cat([RMSNorm(hidden), RMSNorm(message)], dim=-1).to(out_dtype)` in one pass."""
    h_dim = hidden.shape[-1]
    if _INKLING2_KERNELS_ENABLED and hidden.is_cuda and hidden.numel() > 0 and h_dim <= 4096:
        return _FusedDualRMSNormCat.apply(hidden, message, eps, out_dtype)
    nh = F.rms_norm(hidden.float(), (h_dim,), None, eps)
    nm = F.rms_norm(message.float(), (h_dim,), None, eps)
    return torch.cat([nh, nm], dim=-1).to(out_dtype)


@triton.jit(do_not_specialize=["n_elements"])
def _tanh_blend_fwd_kernel(f_ptr, m_ptr, h_ptr, msg_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
    idx = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = idx < n_elements
    f = tanh(tl.load(f_ptr + idx, mask=mask, other=0.0).to(tl.float32))
    m = tanh(tl.load(m_ptr + idx, mask=mask, other=0.0).to(tl.float32))
    h = tl.load(h_ptr + idx, mask=mask, other=0.0).to(tl.float32)
    msg = tl.load(msg_ptr + idx, mask=mask, other=0.0).to(tl.float32)
    tl.store(out_ptr + idx, (1.0 - f) * h + m * msg, mask=mask)


@triton.jit(do_not_specialize=["n_elements"])
def _tanh_blend_bwd_kernel(
    f_ptr, m_ptr, h_ptr, msg_ptr, dout_ptr, df_ptr, dm_ptr, dh_ptr, dmsg_ptr, n_elements, BLOCK: tl.constexpr
):
    idx = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = idx < n_elements
    f = tanh(tl.load(f_ptr + idx, mask=mask, other=0.0).to(tl.float32))
    m = tanh(tl.load(m_ptr + idx, mask=mask, other=0.0).to(tl.float32))
    h = tl.load(h_ptr + idx, mask=mask, other=0.0).to(tl.float32)
    msg = tl.load(msg_ptr + idx, mask=mask, other=0.0).to(tl.float32)
    dout = tl.load(dout_ptr + idx, mask=mask, other=0.0).to(tl.float32)
    tl.store(df_ptr + idx, (-dout * h * (1.0 - f * f)).to(df_ptr.dtype.element_ty), mask=mask)
    tl.store(dm_ptr + idx, (dout * msg * (1.0 - m * m)).to(dm_ptr.dtype.element_ty), mask=mask)
    tl.store(dh_ptr + idx, (dout * (1.0 - f)).to(dh_ptr.dtype.element_ty), mask=mask)
    tl.store(dmsg_ptr + idx, (dout * m).to(dmsg_ptr.dtype.element_ty), mask=mask)


class _FusedTanhMessageBlend(torch.autograd.Function):
    @staticmethod
    def forward(ctx, f_pre: torch.Tensor, m_pre: torch.Tensor, hidden: torch.Tensor, message: torch.Tensor):
        shape = hidden.shape
        n = hidden.numel()
        fp, mp, h, msg = f_pre.contiguous(), m_pre.contiguous(), hidden.contiguous(), message.contiguous()
        out = torch.empty(shape, device=h.device, dtype=torch.float32)
        _tanh_blend_fwd_kernel[(triton.cdiv(n, 1024),)](fp, mp, h, msg, out, n, BLOCK=1024)
        ctx.save_for_backward(fp, mp, h, msg)
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        fp, mp, h, msg = ctx.saved_tensors
        n = h.numel()
        dout = grad_out.contiguous()
        df, dm, dh, dmsg = torch.empty_like(fp), torch.empty_like(mp), torch.empty_like(h), torch.empty_like(msg)
        _tanh_blend_bwd_kernel[(triton.cdiv(n, 1024),)](fp, mp, h, msg, dout, df, dm, dh, dmsg, n, BLOCK=1024)
        return df, dm, dh, dmsg


def fused_tanh_message_blend(
    f_pre: torch.Tensor, m_pre: torch.Tensor, hidden: torch.Tensor, message: torch.Tensor
) -> torch.Tensor:
    """Fused `(1 - tanh(f_pre)) * hidden + tanh(m_pre) * message` on CUDA (used when gate linears are PEFT-wrapped)."""
    if _INKLING2_KERNELS_ENABLED and hidden.is_cuda and hidden.numel() > 0:
        return _FusedTanhMessageBlend.apply(f_pre, m_pre, hidden, message)
    return (1 - torch.tanh(f_pre.float())) * hidden.float() + torch.tanh(m_pre.float()) * message.float()


# ---------------------------------------------------------------------------
# 6. Fused Sigmoid-Gated Output Projection Epilogue
# ---------------------------------------------------------------------------


@triton.jit(do_not_specialize=["n_elements"])
def _sigmoid_mul_fwd_kernel(x_ptr, g_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
    idx = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = idx < n_elements
    x = tl.load(x_ptr + idx, mask=mask, other=0.0).to(tl.float32)
    g = tl.load(g_ptr + idx, mask=mask, other=0.0).to(tl.float32)
    tl.store(out_ptr + idx, (x * tl.sigmoid(g)).to(out_ptr.dtype.element_ty), mask=mask)


@triton.jit(do_not_specialize=["n_elements"])
def _sigmoid_mul_bwd_kernel(x_ptr, g_ptr, dout_ptr, dx_ptr, dg_ptr, n_elements, BLOCK: tl.constexpr):
    idx = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = idx < n_elements
    x = tl.load(x_ptr + idx, mask=mask, other=0.0).to(tl.float32)
    g = tl.load(g_ptr + idx, mask=mask, other=0.0).to(tl.float32)
    dout = tl.load(dout_ptr + idx, mask=mask, other=0.0).to(tl.float32)
    s = tl.sigmoid(g)
    tl.store(dx_ptr + idx, (dout * s).to(dx_ptr.dtype.element_ty), mask=mask)
    tl.store(dg_ptr + idx, (dout * x * s * (1.0 - s)).to(dg_ptr.dtype.element_ty), mask=mask)


class _FusedSigmoidMul(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, gate_logits: torch.Tensor) -> torch.Tensor:
        xc, gc = x.contiguous(), gate_logits.contiguous()
        out = torch.empty_like(xc)
        n = xc.numel()
        _sigmoid_mul_fwd_kernel[(triton.cdiv(n, 1024),)](xc, gc, out, n, BLOCK=1024)
        ctx.save_for_backward(xc, gc)
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        xc, gc = ctx.saved_tensors
        dout = grad_out.contiguous()
        dx, dg = torch.empty_like(xc), torch.empty_like(gc)
        n = xc.numel()
        _sigmoid_mul_bwd_kernel[(triton.cdiv(n, 1024),)](xc, gc, dout, dx, dg, n, BLOCK=1024)
        return dx, dg


def fused_sigmoid_mul(x: torch.Tensor, gate_logits: torch.Tensor) -> torch.Tensor:
    """Computes `(x.float() * sigmoid(gate_logits.float())).to(x.dtype)` in one Triton kernel."""
    if _INKLING2_KERNELS_ENABLED and x.is_cuda and x.numel() > 0:
        return _FusedSigmoidMul.apply(x, gate_logits)
    return (x.float() * torch.sigmoid(gate_logits.float())).to(x.dtype)


# ---------------------------------------------------------------------------
# 7. Fused L2-Clip & Scaled L2-Clip (Q / K / Relative-Bias Norms)
# ---------------------------------------------------------------------------


@triton.jit(do_not_specialize=["n_tokens", "num_heads", "dim"])
def _l2_clip_fwd_kernel(
    x_ptr,
    scale_ptr,
    out_ptr,
    n_tokens,
    num_heads,
    dim,
    stride_sh,
    stride_sd,
    threshold,
    eps,
    HAS_SCALE: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    t_offs = tl.program_id(0) * BLOCK_T + tl.arange(0, BLOCK_T)
    h = tl.program_id(1)
    t_mask = t_offs < n_tokens
    cols = tl.arange(0, BLOCK_D)
    col_mask = cols < dim
    mask = t_mask[:, None] & col_mask[None, :]

    row_offsets = (t_offs.to(tl.int64) * num_heads + h) * dim
    x = tl.load(x_ptr + row_offsets[:, None] + cols[None, :], mask=mask, other=0.0).to(tl.float32)
    if HAS_SCALE:
        s = tl.load(scale_ptr + h.to(tl.int64) * stride_sh + cols.to(tl.int64) * stride_sd, mask=col_mask, other=1.0).to(
            tl.float32
        )
        u = x * s[None, :]
    else:
        u = x

    norm = tl.sqrt(tl.sum(u * u, axis=1))
    factor = tl.minimum(threshold / (norm + eps), 1.0)
    y = u * factor[:, None]
    tl.store(out_ptr + row_offsets[:, None] + cols[None, :], y.to(out_ptr.dtype.element_ty), mask=mask)


@triton.jit(do_not_specialize=["n_tokens", "num_heads", "dim"])
def _l2_clip_bwd_kernel(
    x_ptr,
    scale_ptr,
    dout_ptr,
    dx_ptr,
    dscale_ptr,
    n_tokens,
    num_heads,
    dim,
    stride_sh,
    stride_sd,
    threshold,
    eps,
    HAS_SCALE: tl.constexpr,
    COMPUTE_DSCALE: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    t_offs = tl.program_id(0) * BLOCK_T + tl.arange(0, BLOCK_T)
    h = tl.program_id(1)
    t_mask = t_offs < n_tokens
    cols = tl.arange(0, BLOCK_D)
    col_mask = cols < dim
    mask = t_mask[:, None] & col_mask[None, :]

    row_offsets = (t_offs.to(tl.int64) * num_heads + h) * dim
    x = tl.load(x_ptr + row_offsets[:, None] + cols[None, :], mask=mask, other=0.0).to(tl.float32)
    dout = tl.load(dout_ptr + row_offsets[:, None] + cols[None, :], mask=mask, other=0.0).to(tl.float32)
    if HAS_SCALE:
        s = tl.load(scale_ptr + h.to(tl.int64) * stride_sh + cols.to(tl.int64) * stride_sd, mask=col_mask, other=1.0).to(
            tl.float32
        )
        u = x * s[None, :]
    else:
        s = tl.full([BLOCK_D], 1.0, dtype=tl.float32)
        u = x

    norm = tl.sqrt(tl.sum(u * u, axis=1))
    denom = norm + eps
    raw = threshold / denom
    clipped = raw < 1.0
    dot = tl.sum(dout * u, axis=1)
    safe_norm = tl.maximum(norm, 1e-12)
    coeff = raw / (safe_norm * denom)
    du_clipped = raw[:, None] * dout - (coeff * dot)[:, None] * u
    du = tl.where(clipped[:, None], du_clipped, dout)

    dx = du * s[None, :]
    tl.store(dx_ptr + row_offsets[:, None] + cols[None, :], dx.to(dx_ptr.dtype.element_ty), mask=mask)

    if COMPUTE_DSCALE:
        ds_head = tl.sum(tl.where(mask, du * x, 0.0), axis=0)
        tl.atomic_add(dscale_ptr + h.to(tl.int64) * dim + cols, ds_head, mask=col_mask)


def _broadcast_scale_2d(scale: torch.Tensor, num_heads: int, dim: int) -> torch.Tensor:
    """View a trailing-dim scale (e.g. `()`, `(D,)`, `(H, 1)`, `(H, D)`, `(1, 1, H, 1)`) as `[H, D]` without copying."""
    s = scale
    while s.ndim > 2 and s.shape[0] == 1:
        s = s.squeeze(0)
    return torch.broadcast_to(s, (num_heads, dim))


def _reduce_scale_grad(dscale_hd: torch.Tensor, orig_shape: tuple[int, ...], orig_dtype: torch.dtype) -> torch.Tensor:
    g = dscale_hd
    if len(orig_shape) == 0:
        return g.sum().to(orig_dtype)
    if len(orig_shape) == 1:
        if orig_shape[0] == 1:
            return g.sum().view(1).to(orig_dtype)
        return g.sum(dim=0).to(orig_dtype)
    target_h, target_d = orig_shape[-2], orig_shape[-1]
    if target_h == 1 and g.shape[0] != 1:
        g = g.sum(dim=0, keepdim=True)
    if target_d == 1 and g.shape[1] != 1:
        g = g.sum(dim=1, keepdim=True)
    return g.view(orig_shape).to(orig_dtype)


class _FusedL2Clip(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, scale: torch.Tensor | None, threshold: float, eps: float) -> torch.Tensor:
        xc = x.contiguous()
        shape = xc.shape
        dim = shape[-1]
        num_heads = shape[-2] if xc.ndim >= 2 else 1
        n_tokens = xc.numel() // (num_heads * dim)
        out = torch.empty_like(xc)
        block_d = triton.next_power_of_2(dim)
        block_t = 64 if block_d <= 32 else 32
        has_scale = scale is not None
        if has_scale:
            sc_2d = _broadcast_scale_2d(scale, num_heads, dim)
            s_ptr, s_sh, s_sd = sc_2d, sc_2d.stride(0), sc_2d.stride(1)
        else:
            s_ptr = torch.empty((1,), device=xc.device, dtype=torch.float32)
            s_sh = s_sd = 0
        _l2_clip_fwd_kernel[(triton.cdiv(n_tokens, block_t), num_heads)](
            xc,
            s_ptr,
            out,
            n_tokens,
            num_heads,
            dim,
            s_sh,
            s_sd,
            float(threshold),
            float(eps),
            HAS_SCALE=has_scale,
            BLOCK_T=block_t,
            BLOCK_D=block_d,
            num_warps=4,
        )
        ctx.save_for_backward(xc, scale if has_scale else torch.empty((0,), device=xc.device))
        ctx.has_scale = has_scale
        ctx.threshold = float(threshold)
        ctx.eps = float(eps)
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        xc, saved_scale = ctx.saved_tensors
        dout = grad_out.contiguous()
        shape = xc.shape
        dim = shape[-1]
        num_heads = shape[-2] if xc.ndim >= 2 else 1
        n_tokens = xc.numel() // (num_heads * dim)
        dx = torch.empty_like(xc)
        block_d = triton.next_power_of_2(dim)
        block_t = 64 if block_d <= 32 else 32
        need_dscale = ctx.has_scale and ctx.needs_input_grad[1]
        if ctx.has_scale:
            sc_2d = _broadcast_scale_2d(saved_scale, num_heads, dim)
            s_ptr, s_sh, s_sd = sc_2d, sc_2d.stride(0), sc_2d.stride(1)
        else:
            s_ptr = torch.empty((1,), device=xc.device, dtype=torch.float32)
            s_sh = s_sd = 0
        dscale_hd = (
            torch.zeros((num_heads, dim), device=xc.device, dtype=torch.float32)
            if need_dscale
            else torch.empty((1,), device=xc.device, dtype=torch.float32)
        )
        _l2_clip_bwd_kernel[(triton.cdiv(n_tokens, block_t), num_heads)](
            xc,
            s_ptr,
            dout,
            dx,
            dscale_hd,
            n_tokens,
            num_heads,
            dim,
            s_sh,
            s_sd,
            ctx.threshold,
            ctx.eps,
            HAS_SCALE=ctx.has_scale,
            COMPUTE_DSCALE=need_dscale,
            BLOCK_T=block_t,
            BLOCK_D=block_d,
            num_warps=4,
        )
        dscale = _reduce_scale_grad(dscale_hd, tuple(saved_scale.shape), saved_scale.dtype) if need_dscale else None
        return dx, dscale, None, None


def fused_l2_clip(
    x: torch.Tensor, scale: torch.Tensor | None, threshold: float, eps: float = 1e-6
) -> torch.Tensor:
    """Computes `((x * scale) * clamp(threshold / (||x * scale||_2 + eps), max=1)).to(x.dtype)` in one Triton pass."""
    dim = x.shape[-1]
    scale_ok = scale is None or (scale.ndim <= 2 or all(d == 1 for d in scale.shape[:-2]))
    if _INKLING2_KERNELS_ENABLED and x.is_cuda and x.numel() > 0 and 1 <= dim <= 256 and scale_ok:
        return _FusedL2Clip.apply(x, scale, threshold, eps)
    input_dtype = x.dtype
    u = x.float() if scale is None else x.float() * scale.float()
    norm = torch.linalg.vector_norm(u, dim=-1, keepdim=True)
    return (u * (threshold / (norm + eps)).clamp(max=1.0)).to(input_dtype)
