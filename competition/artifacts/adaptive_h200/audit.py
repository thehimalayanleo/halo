"""Check the complete paired evidence on CPU, with no model dependencies."""

import json
import math
from pathlib import Path
from statistics import geometric_mean, median


def read(name):
    return json.loads(Path(name + ".json").read_text())


def audit():
    checks = read("kernels")["checks"]
    assert len(checks) == 11 and all(v is True for v in checks.values())
    guards = read("guards")
    assert set(guards) == {"inkling2_loop_text", "qwen3_moe"}
    for cases in guards.values():
        assert set(cases) == {"retained", "no_space", "non_reentrant", "trainable", "eval", "world2"}
        for mode, item in cases.items():
            assert item["max_error"] == 0 and item["bridges"] == (2 if mode == "retained" else 0)
    transfer = read("transfer")
    assert [r["tokens"] for r in transfer] == [63, 128, 511]
    assert all(r["bridges"] == 8 and r["exact_logits"] and r["exact_attention_grads"] for r in transfer)
    grid = read("resident")
    assert set(grid) == {
        "1024x1",
        "2048x1",
        "4096x1",
        "8192x1",
        "16384x1",
        "32768x1",
        "1024x16",
        "2048x8",
        "4096x5",
        "8192x2",
    }
    ratios = []
    print("| Sequence × batch | Retained / 48 | Control ms | Replay ms | Ratio | Peak GiB, control / replay |")  # noqa: T201
    print("|---|---:|---:|---:|---:|---:|")  # noqa: T201
    for key, rows in grid.items():
        assert len(rows) == 4
        for row in rows:
            assert row["supervised"] >= 128
            assert row["exact_grad"] and row["exact_update"] and row["grad_rel"] == row["adapter_max"] == 0
            a, b = row["old"], row["new"]
            assert all(a[k] == b[k] and math.isfinite(a[k]) for k in ["loss", "acc", "norm"])
            assert a["retained"] == 0 and 0 <= b["retained"] <= 48
            assert min(a["ms"], b["ms"], b["norm"]) > 0
        t, u = [median(r[s]["ms"] for r in rows) for s in ("old", "new")]
        x, y = [max(r[s]["peak"] for r in rows) for s in ("old", "new")]
        count = ",".join(map(str, sorted({r["new"]["retained"] for r in rows})))
        print(f"| {key} | {count} | {t:.1f} | {u:.1f} | {t / u:.4f}× | {x:.2f} / {y:.2f} |")  # noqa: T201
        ratios.append(t / u)
    print(  # noqa: T201
        "Geometric mean",
        geometric_mean(ratios),
        "sum ratio",
        sum(r["old"]["ms"] for rows in grid.values() for r in rows)
        / sum(r["new"]["ms"] for rows in grid.values() for r in rows),
    )
    for mode in ("packed", "resident"):
        folder = f"fit-{mode}/"
        layout = read(folder + "layout")
        assert layout["mode"] == mode
        steps = read(folder + "train")
        assert len(steps) == 26 and all(0 < r["norm"] < math.inf for r in steps)
        peak = max(r["peak_GiB"] for r in steps)
        if mode == "packed":
            assert layout["cap_GiB"] == 32 and peak <= 32
        rr = read(folder + "roundtrip")
        assert (
            rr["learning_steps"] == 26 and len(rr["before"]) == len(rr["after"]) == 8 and rr["after"] == rr["restored"]
        )
        print(mode, peak, median(r["ms"] for r in steps[1:]))  # noqa: T201
        for label in ("before", "after"):
            data = rr[label]
            total = sum(r[2] for r in data)
            assert total == 6781
            print(label, *[sum(r[col] * r[2] for r in data) / total for col in (0, 1)])  # noqa: T201


if __name__ == "__main__":
    audit()
