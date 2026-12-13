"""A frozen BF16 linear map with a vanilla, rank-16 LoRA update."""

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable

from halo.kernels.inkling2_scaled import project


@triton.jit
def _add_low_rank(
    Base,
    Low,
    W,
    Out,
    N: tl.constexpr,
    R: tl.constexpr,
    scale: tl.constexpr,
    BACK: tl.constexpr,
    M: tl.constexpr,
    B: tl.constexpr,
):
    i = tl.program_id(0) * M + tl.arange(0, M)
    j = tl.program_id(1) * B + tl.arange(0, B)
    k = tl.arange(0, R)
    offsets = i[:, None] * N + j[None, :]
    z = tl.load(Low + i[:, None] * R + k[None, :])
    w = tl.load(W + k[:, None] * N + j[None, :]) if BACK else tl.load(W + j[None, :] * R + k[:, None])
    base = tl.load(Base + offsets)
    v = tl.dot(z, w, input_precision="ieee") * scale
    if BACK or Low.dtype.element_ty == tl.bfloat16:
        v = v.to(Base.dtype.element_ty)
    tl.store(Out + offsets, base + v)


def _add(base, z, w, scale, back=False):
    out = torch.empty_like(base)
    m, n = base.shape
    if m % 64 or n % 128 or z.shape != (m, 16) or not w.is_contiguous():
        raise ValueError("Unsupported Inkling projection shape or stride")
    _add_low_rank[(m // 64, n // 128)](base, z, w, out, n, z.shape[1], scale, back, 64, 128, num_warps=4)
    return out


class InklingLoRA(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w, a, b, scale):
        ctx.shape = x.shape
        x = x.view(-1, w.shape[1])
        base = project(x, w, backward=False)
        z = F.linear(x.to(a.dtype), a)
        ctx.save_for_backward(x, z, w, a, b)
        ctx.scale = scale
        return _add(base, z, b, scale).view(*ctx.shape[:-1], w.shape[0])

    @staticmethod
    @once_differentiable
    def backward(ctx, d):
        x, z, w, a, b = ctx.saved_tensors
        d = d.reshape(-1, w.shape[0])
        v = d.to(b.dtype) * ctx.scale
        db = v.T @ z
        dz = v @ b
        da = dz.T @ x.to(a.dtype)
        dx = project(d, w, backward=True)
        # The original autograd path casts each input gradient to BF16 before the sum.
        dx = _add(dx, dz, a, 1, True)
        return dx.view(ctx.shape), None, da, db, None
