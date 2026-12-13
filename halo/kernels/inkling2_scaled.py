"""Row scaling for the constant part of an Inkling attention projection."""

import torch
import triton
import triton.language as tl

from halo.env import env_flag

_BACK = env_flag("HALO_INKLING2_SCALED_VJP", False)
_FORWARD = env_flag("HALO_INKLING2_SCALED_FORWARD", False)


@triton.jit
def _encode(X, Q, S, width: tl.constexpr, stride, B: tl.constexpr):
    row = tl.program_id(0)
    j = tl.arange(0, B)
    v = tl.load(X + row * stride + j, j < width, 0.0).to(tl.float32)
    peak = tl.maximum(tl.max(tl.abs(v), 0), 1.0e-20)
    tl.store(S + row, peak / 448.0)
    tl.store(Q + row * width + j, v * (448.0 / peak), j < width)


def encode(x):
    m, n = x.shape
    if x.stride(1) != 1:
        x = x.contiguous()
    q = torch.empty((m, n), dtype=torch.float8_e4m3fn, device=x.device)
    scale = torch.empty((m, 1), dtype=torch.float32, device=x.device)
    _encode[(m,)](x, q, scale, n, x.stride(0), triton.next_power_of_2(n))
    return q, scale


def project(x, weight, *, backward):
    """Cache orientations independently. The parameter owns the cache across both loop passes."""
    if (
        (_BACK if backward else _FORWARD)
        and x.is_cuda
        and x.dtype == weight.dtype == torch.bfloat16
        and not weight.requires_grad
        and torch.cuda.get_device_capability(x.device) == (9, 0)
        and x.shape[0] % 16 == 0
        and min(weight.shape) >= 1024
        and max(weight.shape) <= 8192
        and all(d % 128 == 0 for d in weight.shape)
    ):
        key = (weight._version, weight.data_ptr(), weight.shape, weight.stride(), weight.device)
        name = "_inkling_input_map" if backward else "_inkling_output_map"
        entry = getattr(weight, name, None)
        if entry is None or entry[0] != key:
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError("Warm up the frozen Inkling projection before graph capture")
            q, scales = encode(weight.T if backward else weight)
            entry = (key, q.T, scales.T)
            setattr(weight, name, entry)
        a, s = encode(x)
        return torch._scaled_mm(a, entry[1], scale_a=s, scale_b=entry[2], out_dtype=x.dtype)
    return x @ weight if backward else torch.nn.functional.linear(x, weight)
