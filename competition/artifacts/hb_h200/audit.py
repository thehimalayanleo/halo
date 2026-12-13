"""Cross-check the complete unmodified Halo result, including capacity-only points."""

import json
import math
import statistics
from pathlib import Path

BASE = "db5cca3f2f529557a50dc9c76d116469dfbbdb32"
CANDIDATE = "444d1b625cd669d49041e44d35c7d090936c63cc"
LENGTHS = [1024, 2048, 4096, 8192, 16384, 32768]


def read(path):
    return json.loads(path.read_text())


def verify(report, expected=CANDIDATE, recordings=None):
    r = report
    assert r["row"] == "inkling2-mini-sft-lora-1gpu"
    assert r["head_commit"] == expected and r["base_commit"] == BASE
    assert (
        r["points_complete"] and not r["points_missing"] and not r["points_outside_row"]
    )
    assert not (
        r["head_changed_during_run"] or r["head"]["modified"] or r["kit_modified"]
    )
    assert all(x["base"] == x["head"] for x in r["kit"].values())
    assert (r["gpu_name"], r["world_size"], r["steps"], r["repeats"], r["seed"]) == (
        "NVIDIA H200",
        1,
        25,
        3,
        42,
    )
    assert {int(x) for x in r["data_sha256"]} == set(LENGTHS)
    batches = {m["seq"]: m["found"] for m in r["max_batch"]}
    assert set(batches) == set(LENGTHS)
    rows = {item["key"]: item["measured"] for item in r["row_points"]}
    assert len(rows) == 12
    for n in LENGTHS:
        assert rows[f"{n}x1"] == f"{n}x1"
        assert rows[f"{n}xmax"] == f"{n}x{max(1, batches[n])}"
    assert set(rows.values()) == {p["key"] for p in r["points"]}
    assert len(r["points"]) == len(set(rows.values()))
    assert r["verdict"]["pass"] and not r["verdict"]["failed"]
    ratios = []
    for p in r["points"]:
        assert p["head_fits"] and not p["fit_problems"]
        digests = []
        for side in ["base", "head"]:
            if not p[side + "_fits"]:
                continue
            values = p[side + "_repeats"]
            assert len(values) == 3 and statistics.median(values) == p[side + "_rate"]
            assert all(0 < v < math.inf for v in values)
            if recordings is not None:
                actual = []
                for i in range(1, 4):
                    rec = read(recordings / p["key"] / f"{side}-{i}" / "recording.json")
                    assert rec["num_steps"] == 25 and rec["measured_from_step"] == 6
                    assert all(math.isfinite(v) for v in rec["losses"])
                    assert len(rec["batch_digests"]["0"]) == 25
                    actual.append(rec["tokens_per_second_per_gpu"])
                    digests.append(rec["batch_digests"])
                assert sorted(values) == sorted(actual)
        assert all(d == digests[0] for d in digests)
        if p["base_fits"]:
            assert set(p["checks"]) == {
                "finite_loss",
                "batch_digests",
                "order",
                "data",
                "step1_loss",
                "loss_band",
                "loss_mean",
            }
            assert all(c["pass"] for c in p["checks"].values())
            raw = p["head_rate"] / p["base_rate"]
            assert math.isclose(p["speedup"], 1 if p["within_noise"] else raw)
            ratios.append(p["speedup"])
    assert len(ratios) == r["verdict"]["points_measured"]
    gain = statistics.geometric_mean(ratios)
    assert math.isclose(gain, r["verdict"]["gain"])
    return gain


if __name__ == "__main__":
    root = Path("full")
    print("Validated gain", verify(read(root / "result.json"), recordings=root))
