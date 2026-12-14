"""Cross-check individual launch metadata and render a per-repeat ledger."""

from pathlib import Path
import csv, math, statistics
from audit import read, verify

root = Path("full")
r = read(root / "result.json")
gain = verify(r, recordings=root)
rows = []
for p in r["points"]:
    order = None
    for side in ("base", "head"):
        for i in range(1, 4):
            d = root / p["key"] / f"{side}-{i}"
            run = read(d / "launch.json")
            rec = d / "recording.json"
            if not rec.exists():
                assert not p[side + "_fits"] and run["outcome"] == "does not fit"
                assert side == "base" and p["key"] == "32768x1"
                rows.append((p["key"], side, i, "OOM", "", "", "", "", "", ""))
                continue
            a = read(rec)
            assert (
                len(a["losses"]) == len(a["grad_norms"]) == len(a["step_times_s"]) == 25
            )
            assert a["num_steps"] == 25 and a["measured_from_step"] == 6
            assert all(math.isfinite(v) for v in a["losses"] + a["grad_norms"])
            assert a["data_verification"]["result"] == "exact match"
            assert (
                a["data_verification"]["rows_missing"]
                == a["data_verification"]["label_mismatches"]
                == 0
            )
            assert run["outcome"] == "fits"
            assert a["stepped_parameters"] == {"0": [240] * 25}
            assert a["parameter_steps"] == {"0": [1] * 25}
            assert a["steady_tokens"] == sum(a["tokens_per_step_list"][5:])
            assert math.isclose(a["steady_tokens"] / a["steady_wall_s"], a["tokens_per_second_per_gpu"])
            ids = a["order_verification"]["canonical_rows_by_rank"]["0"]
            assert min(ids) >= 0
            if order is None:
                order = ids
            assert order == ids
            # The stock tree is a git archive without a .git directory.
            assert a["halo_commit"] == r[side + "_commit"] or (
                side == "base" and a["halo_commit"] is None
            )
            rows.append(
                (
                    p["key"],
                    side,
                    i,
                    "OK",
                    a["tokens_per_second_per_gpu"],
                    a["peak_mem_allocated_gib"],
                    a["losses"][0],
                    statistics.mean(a["losses"]),
                    a["grad_norms"][0],
                    statistics.median(a["grad_norms"]),
                )
            )
with open("repeats.csv", "w", newline="") as f:
    w = csv.writer(f, lineterminator="\n")
    w.writerow(
        (
            "shape",
            "side",
            "repeat",
            "status",
            "tokens_per_second",
            "peak_gib",
            "loss_first",
            "loss_mean",
            "grad_first",
            "grad_median",
        )
    )
    w.writerows(rows)
print("Geometric speedup", gain, "timed launches", len(rows))
