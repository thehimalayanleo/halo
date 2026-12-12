"""Decode the original NVFP4 and MXFP8 expert weights into a reusable pair of BF16 buffers."""

import torch
import triton
import triton.language as tl
from transformers.core_model_loading import Inkling2LoopDequantizeExperts, Interleave


@triton.jit
def decode(
    P,
    S,
    F,
    L,
    Y,
    ROWS: tl.constexpr,
    COLS: tl.constexpr,
    PAIR: tl.constexpr,
    B: tl.constexpr,
):
    i = tl.program_id(0) * B + tl.arange(0, B)
    row = i // COLS
    if PAIR:
        row = (row // ROWS) * ROWS + (row % ROWS) % (ROWS // 2) * 2 + (row % ROWS) // (ROWS // 2)
    j = row * COLS + i % COLS
    if F is None:
        scale = tl.load(S + j // 32).to(tl.float32)
        tl.store(Y + i, tl.load(P + j).to(tl.float32) * tl.exp2(scale - 127.0))
    else:
        byte = tl.load(P + j // 2).to(tl.int32)
        code = (byte >> ((j % 2) * 4)) & 15
        scale = tl.load(S + j // 16).to(tl.float32)
        value = tl.load(L + code) * scale
        tl.store(Y + i, value * tl.load(F + row // ROWS))


buffers = {}


def read_weights(src, i):
    data = []
    for name in ("w13", "w2"):
        root = f"model.llm.layers.{i}.mlp.experts.{name}_weight"
        p, s = [src.get_tensor(root + k).cuda() for k in ("", "_scale")]
        nv = p.dtype == torch.uint8
        if nv:
            a, d = [src.get_tensor(root + k).cuda() for k in ("_amax", "_outer_scale_denominator")]
            assert s.dtype == torch.float8_e4m3fn
        else:
            assert p.dtype == torch.float8_e4m3fn and s.dtype == torch.uint8
        shape = (*p.shape[:2], p.shape[2] * (2 if nv else 1))
        assert p.numel() % 1024 == 0
        if name not in buffers:
            buffers[name] = torch.empty(shape, dtype=torch.bfloat16, device="cuda")
        y = buffers[name]
        assert y.shape == shape
        lut = torch.tensor(
            Inkling2LoopDequantizeExperts.E2M1_VALUES,
            device="cuda",
            dtype=torch.float32,
        )
        data.append((p, s, a.float() / d.float() if nv else None, lut, y, name == "w13"))
        if i in (0, 11, 23):
            unpack(data[-1])
            # Check the reference converter, including deinterleaving of gate/up rows.
            for start in (0, 126):
                sl = slice(start, start + 2)
                ref = Inkling2LoopDequantizeExperts().convert(
                    {"w": p[sl], "s": s[sl], "a": a[sl], "d": d} if nv else {"w": p[sl], "s": s[sl]},
                    list("wsad"),
                    ["out"],
                )["out"]
                if name == "w13":
                    ref = Interleave(dim=1).convert({"x": ref}, ["x"], ["out"])["out"]
                assert torch.equal(y[sl], ref), (
                    name,
                    i,
                    start,
                    (y[sl] != ref).sum().item(),
                )
    return data


def unpack(part):
    p, s, f, lut, y, pair = part
    decode[(y.numel() // 1024,)](p, s, f, lut, y, y.shape[1], y.shape[2], pair, 1024)
