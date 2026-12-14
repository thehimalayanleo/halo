"""Recompute paired diagnostics with prompt and parameter checks."""

from pathlib import Path
from statistics import median, fmean
import json
import math
import sys


def dist(values):
    return {"median": median(values), "max": max(values)}


pilot = json.loads(Path("precision.json").read_text())
summary = {}
for arm in ["dots", "back", "both"]:
    measurements = [row for value in pilot.values() for row in value[arm]]
    assert len(measurements) == 40
    summary[arm] = dist([math.degrees(math.acos(min(1, x["cos"]))) for x in measurements])
print("fixed weights vs compact", summary)
Path("pilot_angles.json").write_text(json.dumps(summary, indent=2) + "\n")
if not Path("stock.json").exists():
    sys.exit(0)
base = json.loads(Path("stock.json").read_text())
stats = {}
for arm in ["stock", "compact", "residual", "candidate"]:
    r = json.loads(Path(arm + ".json").read_text())
    assert r["arm"] == arm and r["metadata"] == base["metadata"]
    assert len(r["updates"]) == 16 and len(r["metadata"]["held"]) == 32
    assert all(math.isfinite(x["norm"]) and x["norm"] > 0 for x in r["updates"])
    meta = r["metadata"]["held"]
    assert len(set(x["digest"] for x in meta + r["metadata"]["train"])) == 48
    stats[arm] = {}
    for stage in ["before", "after"]:
        rows = r[stage]["rows"]
        assert [x["row"] for x in rows] == [x["row"] for x in meta]
        loss = sum(x["loss"] * m["n"] for x, m in zip(rows, meta, strict=True)) / sum(x["n"] for x in meta)
        assert math.isclose(loss, r[stage]["weighted_loss"])
        d = dict(loss=loss, delta_pct=100 * (loss / base[stage]["weighted_loss"] - 1))
        if arm != "stock":
            for x in [*rows, r[stage]["aggregate"], r["delta"]]:
                assert math.isclose(math.degrees(math.acos(min(1, x["cos"]))), x["degrees"], abs_tol=1e-5)
            d.update(
                degrees=dist([x["degrees"] for x in rows]),
                worst_row=max(rows, key=lambda x: x["degrees"])["row"],
                aggregate=r[stage]["aggregate"],
            )
        stats[arm][stage] = d
    stats[arm]["update"] = r["delta"]
    print(
        arm,
        "before",
        round(stats[arm]["before"]["loss"], 6),
        "after",
        round(stats[arm]["after"]["loss"], 6),
        "gap%",
        round(stats[arm]["after"]["delta_pct"], 5),
        "initial angles",
        stats[arm]["before"].get("degrees"),
        "update angle",
        r["delta"].get("degrees"),
    )
Path("angles.json").write_text(json.dumps(stats, indent=2, allow_nan=False) + "\n")
