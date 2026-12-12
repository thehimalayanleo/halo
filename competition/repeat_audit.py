"""Stress-test timing and quantify the gradient diagnostic without modifying Halo's reference score."""

import json
from pathlib import Path
from statistics import geometric_mean, median


def audit(report):
    rows = {}
    if report["kit_modified"] or not report["verdict"]["pass"] or not report["points_complete"]:
        raise ValueError("Expected a passing sweep on the original kit")
    for point in report["points"]:
        if not (point["base_fits"] and point["head_fits"]):
            continue
        base, head = point["base_repeats"], point["head_repeats"]
        if len(base) != len(head) or len(head) != report["repeats"] or len(head) < 3:
            raise ValueError("Incomplete repeats")
        if len(point["checks"]) != 7 or not all(c["pass"] for c in point["checks"].values()):
            raise ValueError("Failed reference check")

        def change(field, point=point):
            a, b = (median(r[field] for r in point[k]) for k in ("base_launches", "head_launches"))
            return 100 * (b / a - 1)

        rows[point["key"]] = {
            "slowest_head_over_fastest_base": min(head) / max(base),
            "median_over_median": median(head) / median(base),
            "step1_grad_pct": change("step1_grad_norm"),
            "median_grad_pct": change("grad_norm_median"),
            "step1_loss_pct": change("step1_loss"),
            "mean_loss_pct": change("loss_mean"),
        }
    return {
        "measured_commit": report["head_commit"],
        "matched_shapes": len(rows),
        "slowest_over_fastest_geomean": geometric_mean(x["slowest_head_over_fastest_base"] for x in rows.values()),
        "rows": rows,
    }


if __name__ == "__main__":
    folder = Path(__file__).parent / "artifacts/h200"
    result = audit(json.loads((folder / "result.json").read_text()))
    (folder / "repeat_audit.json").write_text(json.dumps(result, indent=2) + "\n")
