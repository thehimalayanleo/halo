"""Audit Halo's partial 8K reference result and all six measured recordings."""

import json
from pathlib import Path
from statistics import median

root = Path("ref-8k")
report = json.loads((root / "result.json").read_text())
assert report["base_commit"] == "db5cca3f2f529557a50dc9c76d116469dfbbdb32"
assert report["head_commit"] == "ee0425c64da16a6669e86d4d690881bc2da1b6da"
assert not any(
    [report["head_changed_during_run"], report["head"]["modified"], report["kit_modified"], report["points_complete"]]
)
assert report["repeats"] == 3 and report["steps"] == 25 and report["seed"] == 42
assert report["world_size"] == 1 and report["gpu_name"] == "NVIDIA H200"
(p,) = report["points"]
assert p["key"] == "8192x1" and p["base_fits"] and p["head_fits"]
assert len(p["checks"]) == 7 and all(c["pass"] for c in p["checks"].values())
assert not p["within_noise"] and not p["fit_problems"]
digests = []
for side in ["base", "head"]:
    values = []
    for i in range(1, 4):
        d = json.loads((root / "8192x1" / f"{side}-{i}" / "recording.json").read_text())
        assert d["num_steps"] == 25 and d["measured_from_step"] == 6 and d["steady_tokens"] == 163840
        values.append(d["tokens_per_second_per_gpu"])
        digests.append(d["batch_digests"])
    assert median(values) == p[side + "_rate"] and sorted(values) == sorted(p[side + "_repeats"])
    print(side, values, median(values), p[side + "_peak_allocated_gib"])  # noqa: T201
assert all(r == digests[0] for r in digests)
print("8K ratio", p["speedup"], p["head_rate"] / p["base_rate"], "noise", p["noise_margin"])  # noqa: T201
print("loss", p["checks"]["loss_mean"])  # noqa: T201

release, candidate = [
    json.loads((Path(name + "-check") / "measure.json").read_text()) for name in ("release", "candidate")
]
for prop in ("point", "batch_digests_sha256", "data_sha256", "kit", "last_step", "gpu_name"):
    assert release[prop] == candidate[prop], prop
for name, commit in (("release", "d1860ea85077236e2cfd1d2e504e583befacbe47"), ("candidate", report["head_commit"])):
    record = json.loads((Path(name + "-check") / "recording.json").read_text())
    assert record["halo_commit"] == commit and record["batch_digests"] == digests[0] and record["num_steps"] == 25
    assert record["tokens_per_second_per_gpu"] == (release if name == "release" else candidate)["rate"]
print("Single-launch ratio", candidate["rate"] / release["rate"])  # noqa: T201
