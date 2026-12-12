"""Compare one checkpointed frozen Inkling expert block on matched inputs."""

import json
import statistics
import time
from pathlib import Path

import torch
from replay import wrap
from torch.utils.checkpoint import checkpoint
from transformers.models.inkling2_loop.modeling_inkling2_loop import (
    Inkling2LoopSparseMoeBlock,
    Inkling2LoopTextConfig,
)

from halo.distributed.expert_parallel.families.inkling2 import EPInkling2LoopMoELayer
from halo.models.families.inkling2 import apply_inkling2_patches
from halo.models.gradient_checkpointing import scoped_checkpoint_func
from tests.common.inkling2 import TINY_INKLING2_LOOP_TEXT
from tests.common.parallelism import single_process_ep_config


def build():
    torch.manual_seed(42)
    apply_inkling2_patches()
    cfg = Inkling2LoopTextConfig(
        **{
            **TINY_INKLING2_LOOP_TEXT,
            "hidden_size": 2304,
            "n_routed_experts": 128,
            "num_experts_per_tok": 8,
            "moe_intermediate_size": 1152,
        }
    )
    with torch.device("cuda"):
        source = Inkling2LoopSparseMoeBlock(cfg)
    layer = EPInkling2LoopMoELayer(
        source,
        single_process_ep_config(128, use_grouped_gemm=True, experts_fsdp_managed=False),
    )
    layer.to(dtype=torch.bfloat16).to(device="cuda").train().requires_grad_(False)
    for p in layer.parameters():
        if p.ndim > 1:
            p.normal_(std=0.02)
        else:
            p.zero_()
    for b in layer.buffers():
        b.zero_()
    print(  # noqa: T201
        "layer",
        layer._use_grouped_mm,
        layer.top_k,
        [(k, list(v.shape)) for k, v in layer.named_parameters()],
    )
    assert layer._use_grouped_mm
    return layer


def main():
    layer = build()
    cnt = [0, 0]
    check = scoped_checkpoint_func(checkpoint)
    run = [layer.forward, wrap(layer, layer.forward, lambda x, m: True, cnt)]

    def measure(f, x, dy):
        x = x.detach().requires_grad_(True)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        base = torch.cuda.memory_allocated()
        start = time.perf_counter()
        y = check(f, x, use_reentrant=True)
        live = torch.cuda.memory_allocated() - base
        y.backward(dy)
        torch.cuda.synchronize()
        ms = (time.perf_counter() - start) * 1000
        return (
            [ms, live / 1e6, (torch.cuda.max_memory_allocated() - base) / 1e6],
            y.detach(),
            x.grad,
        )

    result = {}
    for n in [1024, 2048, 4096, 8192, 16384, 20480, 32768]:
        rows = []
        for i in range(-2, 6):
            x = torch.randn(1, n, 2304, device="cuda", dtype=torch.bfloat16)
            dy = torch.randn_like(x)
            both = {j: measure(run[j], x, dy) for j in (i % 2, 1 - i % 2)}
            a, b = both[0], both[1]
            assert (
                torch.equal(a[1], b[1])
                and torch.equal(a[2], b[2])
                and torch.isfinite(b[2]).all()
                and b[2].count_nonzero()
            ), (n, i, (a[1] - b[1]).abs().max(), (a[2] - b[2]).abs().max())
            if i >= 0:
                rows.append([a[0], b[0]])
        old, new = [statistics.median(r[j][0] for r in rows) for j in (0, 1)]
        print(n, old, new, old / new, rows[-1], cnt, flush=True)  # noqa: T201
        assert cnt[0] == cnt[1] == 8 * (len(result) + 1)
        result[n] = {"rows": rows, "factor": old / new}
        Path("block.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
