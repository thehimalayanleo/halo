"""CPU-only audit of the saved RTX 5090 grouped GEMM comparisons."""

import json
from pathlib import Path
from statistics import median

data = json.loads(Path("lean.json").read_text())
checks = json.loads(Path("empty.json").read_text())["checks"]
assert len(checks) == 7 and all(checks.values())
assert set(data) == {f"{n}x1" for n in [1024, 2048, 4096, 8192, 16384, 20480, 32768]} | {"8192x8"}
for name, rows in data.items():
    n, depth = map(int, name.split("x"))
    assert len(rows) == 10
    expected = n * depth * 8 * (2304 + 1152) * 2 / 2**20
    for r in rows:
        assert r["exact_y"] and r["exact_dx"]
        diff = r["control"]["live_MiB"] - r["lean"]["live_MiB"]
        assert abs(diff - expected) < 0.1
        for side in ("control", "lean"):
            assert 0 < r[side]["ms"] < float("inf")
            assert r[side]["peak_MiB"] >= r[side]["live_MiB"] > 0
    print(name, expected, *[median(r[side]["ms"] for r in rows) for side in ("control", "lean")])  # noqa: T201
