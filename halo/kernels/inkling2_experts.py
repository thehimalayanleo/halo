"""Differentiate frozen Inkling expert outputs on the narrow side of the down projection."""

from __future__ import annotations

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable
from triton.language.extra.libdevice import tanh

from halo.kernels.inkling2 import packed_softcapped_swiglu
from halo.kernels.inkling2_grouped import expert_mm
from halo.kernels.moe_permute import gather_reduce_rows


@triton.jit
def _route_backward(GU, DY, W, DGU, DW, gate_cap, up_cap, WIDTH: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    col = tl.arange(0, BLOCK)
    mask = col < WIDTH
    idx = row * (2 * WIDTH) + col
    g = tl.load(GU + idx, mask, 0.0).to(tl.float32)
    u = tl.load(GU + idx + WIDTH, mask, 0.0).to(tl.float32)
    dy = tl.load(DY + row * WIDTH + col, mask, 0.0).to(tl.float32)
    s = tl.sigmoid(g)
    tg, tu = tanh(g / gate_cap), tanh(u / up_cap)
    act, up = gate_cap * tg * s, up_cap * tu
    value = (act * up).to(tl.bfloat16).to(tl.float32)
    tl.store(DW + row, tl.sum(value * dy, 0))
    scaled = dy * tl.load(W + row).to(tl.float32)
    tl.store(DGU + idx, scaled * up * ((1.0 - tg * tg) * s + act * (1.0 - s)), mask)
    tl.store(DGU + idx + WIDTH, scaled * act * (1.0 - tu * tu), mask)


class FrozenExpertDown(torch.autograd.Function):
    """Use <h D, dy> = <h, dy Dᵀ> for the routing derivative. BF16 rounds at different points."""

    @staticmethod
    def forward(ctx, gu, down, ends, weights, token_ids, inverse, caps, replay, plan):
        ctx.save_for_backward(gu, down, ends, weights, token_ids)
        ctx.caps = caps
        ctx.plan = plan
        if replay is not None:
            return replay.detach()
        hidden = packed_softcapped_swiglu(gu, *caps)
        out = F.grouped_mm(hidden, down, offs=ends) if plan is None else expert_mm(hidden, down, ends, plan)
        return gather_reduce_rows(out, inverse, weights)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        gu, down, ends, weights, token_ids = ctx.saved_tensors
        if ctx.plan is None:
            dy = F.grouped_mm(grad.index_select(0, token_ids), down.transpose(1, 2), offs=ends)
        else:
            dy = expert_mm(grad.contiguous(), down.transpose(1, 2), ends, ctx.plan, token_ids)
        dgu = torch.empty_like(gu)
        dw = torch.empty_like(weights)
        rows, width = dy.shape
        _route_backward[(rows,)](
            gu, dy, weights, dgu, dw, *ctx.caps, width, triton.next_power_of_2(width), num_warps=4
        )
        return dgu, None, None, dw, None, None, None, None, None
