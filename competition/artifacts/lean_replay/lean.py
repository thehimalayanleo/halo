"""Replay a frozen Inkling block with the previous and lean grouped GEMM, one change only."""

import gc
import importlib
import json
import statistics
import time
from pathlib import Path
from unittest.mock import patch

import torch
from control import grouped_mm as original
from profile_moe import build
from torch.utils.checkpoint import checkpoint

from halo.distributed.expert_parallel.moe_layer import frozen_replay
from halo.kernels.grouped_mm import grouped_mm as lean
from halo.models.gradient_checkpointing import scoped_checkpoint_func

dispatch = importlib.import_module("halo.kernels.expert_gemm")


def main():
    layer = build()
    check = scoped_checkpoint_func(checkpoint)

    def measure(op, x, dy, depth):
        gc.collect()
        h = x.detach().requires_grad_(True)
        with (
            patch.object(dispatch, "grouped_mm", op),
            patch.object(frozen_replay, "_has_headroom", new=lambda *_: True),
        ):
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            base = torch.cuda.memory_allocated()
            start = time.perf_counter()
            y = h
            for _ in range(depth):
                out = check(layer, y, use_reentrant=True)
                y = out if depth == 1 else y + out
            live = torch.cuda.memory_allocated() - base
            y.backward(dy)
            torch.cuda.synchronize()
            ms = 1000 * (time.perf_counter() - start)
            peak = torch.cuda.max_memory_allocated() - base
        return (
            {"ms": ms, "live_MiB": live / 2**20, "peak_MiB": peak / 2**20},
            y.detach(),
            h.grad,
        )

    results = {}
    for n, depth in [
        (1024, 1),
        (2048, 1),
        (4096, 1),
        (8192, 1),
        (16384, 1),
        (20480, 1),
        (32768, 1),
        (8192, 8),
    ]:
        key = f"{n}x{depth}"
        rows = []
        for i in range(-2, 10):
            x = torch.randn(1, n, 2304, device="cuda", dtype=torch.bfloat16)
            dy = torch.randn_like(x)
            pair = {j: measure((original, lean)[j], x, dy, depth) for j in (i % 2, 1 - i % 2)}
            a, b = pair[0], pair[1]
            assert all(torch.equal(a[t], b[t]) and torch.isfinite(a[t]).all() and a[t].count_nonzero() for t in (1, 2))
            saved = a[0]["live_MiB"] - b[0]["live_MiB"]
            if i >= 0:
                assert abs(saved - 54 * n * depth / 1024) < 0.1, (
                    key,
                    i,
                    saved,
                    a[0],
                    b[0],
                )
            if i >= 0:
                rows.append({"control": a[0], "lean": b[0], "exact_y": True, "exact_dx": True})
            del pair, a, b
        results[key] = rows
        print(  # noqa: T201
            key,
            [statistics.median(r[k]["ms"] for r in rows) for k in ["control", "lean"]],
            rows[-1],
            flush=True,
        )
        Path("lean.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
