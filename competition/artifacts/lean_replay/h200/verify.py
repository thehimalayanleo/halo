"""Review the paired H200 comparison with only the Python standard library."""
import json
import math
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parent
BASE = "ee0425c64da16a6669e86d4d690881bc2da1b6da"
HEAD = "ac4fe7a914cecb94523eeb049176aafe7d571438"
DATA = {
    "8192": "c944a161205eac5636459ddc0fd0836842a9ae3e833f654f21e6e13164956f18",
    "16384": "f49262c433774406d387e94bd44a4cd41ff782625d76371f9bd4f9fe070fbbc2",
}


def read(path):
    return json.loads(path.read_text())


def audit():
    report = read(ROOT / "result.json")
    assert report["row"] == "inkling2-mini-sft-lora-1gpu"
    assert (report["base_commit"], report["head_commit"]) == (BASE, HEAD)
    assert not (report["kit_modified"] or report["head_changed_during_run"] or report["head"]["modified"])
    assert all(v["base"] == v["head"] for v in report["kit"].values())
    assert report["gpu_name"] == "NVIDIA H200" and report["world_size"] == 1
    assert (report["repeats"], report["steps"], report["seed"]) == (3, 25, 42)
    assert all(report["data_sha256"][k] == v for k, v in DATA.items())
    assert len(report["points"]) == 2 and not report["points_complete"]
    assert {p["key"] for p in report["points"]} == {k + "x1" for k in DATA}
    assert len(list(ROOT.glob("*/*/recording.json"))) == report["launches"] == 14
    for path in ROOT.glob("*/*/recording.json"):
        assert read(path.with_name("launch.json"))["outcome"] == "fits"
    for p in report["points"]:
        assert p["head_fits"] and p["base_fits"] and not p["fit_problems"]
        assert len(p["checks"]) == 7 and all(c["pass"] for c in p["checks"].values())
        assert p["printed"]["update"]["pass"]
        records = []
        for side in ("base", "head"):
            runs = [read(ROOT / p["key"] / f"{side}-{i}" / "recording.json") for i in range(1, 4)]
            rates = [r["tokens_per_second_per_gpu"] for r in runs]
            assert sorted(rates) == sorted(p[side + "_repeats"])
            assert 0 < median(rates) == p[side + "_rate"] < math.inf
            assert max(r["peak_mem_allocated_gib"] for r in runs) == p[side + "_peak_allocated_gib"]
            for r in runs:
                assert r["halo_commit"] in ((None, BASE) if side == "base" else (HEAD,))
                assert (r["num_steps"], r["measured_from_step"]) == (25, 6)
                assert r["stepped_parameters"] == {"0": [240] * 25}
                assert r["parameter_steps"] == {"0": [1] * 25}
                assert r["data_verification"]["result"] == "exact match"
                assert len(r["batch_digests"]["0"]) == 25
                assert all(math.isfinite(v) for v in r["losses"] + r["grad_norms"])
            records.extend(runs)
        for key in ("batch_digests", "losses", "grad_norms"):
            assert all(r[key] == records[0][key] for r in records)
        saved = p["base_peak_allocated_gib"] - p["head_peak_allocated_gib"]
        change = p["head_rate"] / p["base_rate"] - 1
        print(p["key"], f"{saved:.3f} GiB saved, {change:+.3%} throughput, matching losses and norms")  # noqa: T201


if __name__ == "__main__":
    audit()
