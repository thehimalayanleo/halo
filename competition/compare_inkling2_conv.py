"""One or 24 training calls per position buffer. Compare current dispatch to the previous private version."""

import importlib.util
import json
import statistics
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import torch

from halo.models.families import inkling2 as new

spec = importlib.util.spec_from_file_location("old", "baseline_copy/models/families/inkling2.py")
old = importlib.util.module_from_spec(spec)
spec.loader.exec_module(old)


def check():
    calls = 24 if "--shared" in sys.argv else 1
    torch.manual_seed(62)
    obj = SimpleNamespace(
        conv_kernel_size=4,
        conv1d=torch.nn.Conv1d(2304, 2304, 4, groups=2304, device="cuda", dtype=torch.bfloat16),
    )

    def upstream(*args, **kwargs):
        raise AssertionError("Unexpected fallback")

    fns = [m._short_convolution_forward(upstream) for m in (old, new)]
    result = {}
    for n in (1024, 4096, 8192):
        for packed in [False, True]:

            def sample(n=n, packed=packed):
                x = torch.randn(1, n, 2304, device="cuda", dtype=torch.bfloat16, requires_grad=True)
                dy = torch.randn_like(x)
                pos = torch.arange(n, device="cuda").unsqueeze(0)
                if packed:
                    pos[:, n // 2 :] -= n // 2
                return x, dy, pos

            def call(fn, data):
                x, dy, pos = data
                obj.document_positions = pos
                y = fn(obj, x)
                return (
                    y.detach(),
                    *torch.autograd.grad(y, (x, obj.conv1d.weight, obj.conv1d.bias), dy),
                )

            times = [[], []]
            for step in range(-2, 12):
                x, dy, pos = sample()
                args = [(x, dy, pos.clone()) for _ in range(2)]
                outs = {}
                for k in [0, 1] if step % 2 == 0 else [1, 0]:
                    torch.cuda.synchronize()
                    start = time.perf_counter()
                    for _ in range(calls):
                        outs[k] = call(fns[k], args[k])
                    torch.cuda.synchronize()
                    if step >= 0:
                        times[k].append((time.perf_counter() - start) * 1e6)
                assert all(torch.equal(a, b) for a, b in zip(outs[0], outs[1], strict=True))
            med = list(map(statistics.median, times))
            result[f"{n}-{'packed' if packed else 'plain'}"] = {
                "old_us": times[0],
                "new_us": times[1],
                "old_median": med[0],
                "new_median": med[1],
                "ratio": med[0] / med[1],
            }
    Path("shared.json" if calls > 1 else "bench.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    check()
