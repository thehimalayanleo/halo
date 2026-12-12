"""Matched output-head timings. Only labels, never transformer inputs, are masked."""

import importlib
import json
import statistics
import sys
import time
from pathlib import Path

import torch
from safetensors import safe_open


def compare(checkpoint=None):
    label = "frozen"
    methods = [importlib.import_module(m)._ChunkedSoftcapLinearCE.apply for m in ["old", label]]
    torch.manual_seed(114)
    dev = "cuda"
    dtype = torch.bfloat16
    h, v = 2304, 200058
    if checkpoint:
        with safe_open(checkpoint, framework="pt", device="cpu") as f:
            weight = f.get_slice("model.llm.unembed.weight")[:v].to(dev)
        data = torch.tensor(json.loads(Path("sample.json").read_text()), device=dev)
    else:
        weight = torch.randn(v, h, device=dev, dtype=dtype).mul_(h**-0.5)
    results = {}

    def one(fn, x, t):
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        before = torch.cuda.memory_allocated()
        start = time.perf_counter()
        loss, correct = fn(x, weight, t, 30.0, 2048)
        grad = torch.autograd.grad(loss / max(len(t), 1), x)[0]
        torch.cuda.synchronize()
        elapsed = 1000 * (time.perf_counter() - start)
        return (
            elapsed,
            torch.cuda.max_memory_allocated() - before,
            loss.detach(),
            correct,
            grad,
        )

    cases = [
        (2048, 1),
        (2049, 0),
        (2049, 1 / 2049),
        (2047, 0.51),
        (2049, 0.77),
        (1024, 0.5),
        (4096, 0.5),
        (8192, 0.5),
        (16384, 0.5),
        (8192, 0.75),
        (8192, 0.9),
        (8192, 1),
        (32768, 0.5),
    ]
    if checkpoint:
        cases = [(n, 0.0) for n in (2048, 8192, 32768)]
    for n, portion in cases:
        if checkpoint:
            ids, mask = data[: n // 512].unbind(1)
            labels = ids.masked_fill(~mask.bool(), -100)
            t = torch.nn.functional.pad(labels, (0, 1), value=-100)[:, 1:].reshape(-1)
            portion = float((t != -100).sum()) / n
        key = f"{n}/{round(portion * n)}"
        record = {
            "rows": n,
            "valid": round(n * portion),
            "old": [],
            "new": [],
            "loss_error": [],
            "grad_error": [],
            "old_MB": [],
            "new_MB": [],
        }
        for i in range(-2, 6):
            x = torch.randn(n, h, device=dev, dtype=dtype, requires_grad=True)
            if not checkpoint:
                t = torch.randint(v, (n,), device=dev)
                t[torch.randperm(n, device=dev)[round(n * portion) :]] = -100
            both = {}
            for j in [0, 1] if i % 2 == 0 else [1, 0]:
                both[j] = one(methods[j], x, t)
            a, b = both[0], both[1]
            loss_rel = float((a[2] - b[2]).abs() / a[2].abs().clamp_min(1e-6))
            grad_rel = float((a[4].float() - b[4].float()).norm() / a[4].float().norm().clamp_min(1e-6))
            assert torch.equal(a[3], b[3]) and loss_rel < 1e-4 and grad_rel < 0.01, (
                key,
                loss_rel,
                grad_rel,
                a[3],
                b[3],
            )
            assert not b[4][t == -100].count_nonzero().item()
            if i >= 0:
                for name, r in zip(["old", "new"], [a, b], strict=True):
                    record[name].append(r[0])
                    record[name + "_MB"].append(r[1] / 1e6)
                record["loss_error"].append(loss_rel)
                record["grad_error"].append(grad_rel)
        record["factor"] = statistics.median(record["old"]) / statistics.median(record["new"])
        results[key] = record
        Path("unembed.json" if checkpoint else "frozen.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    compare(*sys.argv[1:])
