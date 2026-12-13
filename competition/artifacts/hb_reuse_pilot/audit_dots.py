"""Verify the six-shape incremental result. Never infer the Halo score from it."""

import json
import math
from pathlib import Path
from statistics import geometric_mean, median


def read(p):
    return json.loads(Path(p).read_text())


import sys

root = Path(sys.argv[1] if len(sys.argv) > 1 else "dots")
assert root.name in ("dots", "stock3")
incremental = root.name == "dots"
r = read(root / "result.json")
assert r["base_commit"] == (
    "365638019af66e183f91b0e28899173e4e1330aa"
    if incremental
    else "db5cca3f2f529557a50dc9c76d116469dfbbdb32"
)
assert r["head_commit"] == "b61b128caff0ac9b2200c319ffd903252f6d9953"
assert not r["points_complete"] and not r["kit_modified"]
assert all(v["base"] == v["head"] for v in r["kit"].values())
assert not r["head_changed_during_run"] and not r["head"]["modified"]
assert (
    r["seed"] == 42 and r["steps"] == 25 and r["repeats"] == 3 and r["world_size"] == 1
)
assert r["gpu_name"] == "NVIDIA H200"
assert {p["key"] for p in r["points"]} == (
    {
        "1024x1",
        "2048x1",
        "4096x1",
        "8192x1",
        "4096x5",
        "16384x1",
    }
    if incremental
    else {"1024x1", "2048x1", "4096x1"}
)
values = {}
for p in r["points"]:
    key = p["key"]
    assert p["base_fits"] and p["head_fits"] and not p["fit_problems"], key
    batches = []
    for side in ("base", "head"):
        speeds = []
        for i in (1, 2, 3):
            path = root / key / f"{side}-{i}"
            assert read(path / "launch.json")["outcome"] == "fits"
            d = read(path / "recording.json")
            assert d["halo_commit"] == r[side + "_commit"] or (
                side == "base" and d["halo_commit"] is None
            )
            assert d["num_steps"] == 25 and d["measured_from_step"] == 6
            assert d["data_verification"]["result"] == "exact match"
            assert d["stepped_parameters"] == {"0": [240] * 25} and d[
                "parameter_steps"
            ] == {"0": [1] * 25}
            assert all(math.isfinite(x) for x in d["losses"] + d["grad_norms"])
            assert len(d["batch_digests"]["0"]) == 25
            batches.append((d["batch_digests"], d["order_verification"]))
            speeds.append(d["steady_tokens"] / d["steady_wall_s"])
        assert math.isclose(median(speeds), p[side + "_rate"])
    assert all(x == batches[0] for x in batches)
    failed = [k for k, c in p["checks"].items() if not c["pass"]]
    assert len(p["checks"]) == 7
    ratio = p["head_rate"] / p["base_rate"]
    assert math.isclose(1 if p["within_noise"] else ratio, p["speedup"])
    values[key] = {
        "raw": ratio,
        "adjusted": p["speedup"],
        "floor": min(p["head_repeats"]) / max(p["base_repeats"]),
        "failed": failed,
    }
    print(key, values[key])
print(root.name, "diagnostics only")
for k in ["raw", "adjusted", "floor"]:
    print(k, geometric_mean(x[k] for x in values.values()))
failures = {k: x["failed"] for k, x in values.items() if x["failed"]}
assert bool(r["verdict"]["pass"]) == (not failures)
print("Reported verdict", r["verdict"])
if failures:
    raise SystemExit("Reference check failed: " + str(failures))
