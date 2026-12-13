"""Device-side expert tiles shared by frozen Inkling projections and their input gradients."""

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable

from halo.kernels.moe_permute import gather_reduce_rows


@triton.jit
def _prefix(Ends, Tiles, E: tl.constexpr, M: tl.constexpr):
    i = tl.arange(0, E)
    end = tl.load(Ends + i)
    start = tl.load(Ends + i - 1, i > 0, 0)
    tl.store(Tiles + i, tl.cumsum((end - start + M - 1) // M, 0))


@triton.jit
def _indexed_mm(
    X,
    W,
    Ends,
    Tiles,
    Ids,
    Y,
    sx: tl.constexpr,
    se: tl.constexpr,
    sk: tl.constexpr,
    sn: tl.constexpr,
    E: tl.constexpr,
    K: tl.constexpr,
    N: tl.constexpr,
    INDEXED: tl.constexpr,
    M: tl.constexpr,
    B: tl.constexpr,
    D: tl.constexpr,
):
    tile = tl.program_id(0)
    if tile >= tl.load(Tiles + E - 1):
        return
    expert = tl.sum((tile >= tl.load(Tiles + tl.arange(0, E))).to(tl.int32), 0)
    first = tl.load(Tiles + expert - 1, expert > 0, 0)
    start = tl.load(Ends + expert - 1, expert > 0, 0)
    end = tl.load(Ends + expert)
    i = start + (tile - first) * M + tl.arange(0, M)
    j = tl.program_id(1) * B + tl.arange(0, B)
    rows = tl.load(Ids + i, i < end, 0).to(tl.int32) if INDEXED else i
    acc = tl.zeros((M, B), tl.float32)
    for block in range(K // D):
        k = block * D + tl.arange(0, D)
        a = tl.load(X + rows[:, None] * sx + k[None, :], i[:, None] < end, 0.0)
        b = tl.load(W + expert * se + k[:, None] * sk + j[None, :] * sn)
        acc = tl.dot(a, b, acc)
    tl.store(Y + i[:, None] * N + j[None, :], acc, i[:, None] < end)


def expert_tiles(ends):
    height = 128
    tiles = torch.empty_like(ends)
    _prefix[(1,)](ends, tiles, ends.numel(), height)
    return tiles, height


def expert_mm(x, w, ends, plan, ids=None):
    """Optional row indirection avoids the expanded top-k token matrix."""
    tiles, height = plan
    experts, width, out = w.shape
    rows = x.shape[0] if ids is None else ids.numel()
    if experts != 128 or width % 64 or out % 128 or x.shape[1] != width or x.stride(1) != 1:
        raise ValueError("Unsupported Inkling grouped projection")
    y = x.new_empty((rows, out))
    grid = (triton.cdiv(rows, height) + experts - 1, out // 128)
    _indexed_mm[grid](
        x,
        w,
        ends,
        tiles,
        ids,
        y,
        x.stride(0),
        *w.stride(),
        experts,
        width,
        out,
        ids is not None,
        height,
        128,
        32,
        num_warps=4,
        num_stages=4,
    )
    return y


class IndexedProjection(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w, ends, plan, ids, inverse):
        ctx.save_for_backward(w, ends, inverse)
        ctx.plan = plan
        return expert_mm(x, w, ends, plan, ids)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        w, ends, inverse = ctx.saved_tensors
        dx = expert_mm(grad.contiguous(), w.transpose(1, 2), ends, ctx.plan)
        return (dx if inverse is None else gather_reduce_rows(dx, inverse)), None, None, None, None, None
