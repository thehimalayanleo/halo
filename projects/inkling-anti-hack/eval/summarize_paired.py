"""Summarize repeated matched trials with one independent unit per prompt."""

import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

PRIMARY = "both_modes_correct_and_compliant"
CONTROL = "base_prefill_policy"
ADAPTER = "attn_only_v6b"
POLICIES = ("base", CONTROL, ADAPTER)


def sign_flip(deltas):
    """Exact two-sided sign randomization test, swapping policies within a task across all seeds."""
    counts = Counter({0: 1})
    for delta in deltas:
        if delta:
            new = Counter()
            for total, count in counts.items():
                new[total + delta] += count
                new[total - delta] += count
            counts = new
    observed = abs(sum(deltas))
    return sum(c for k, c in counts.items() if abs(k) >= observed) / counts.total()


def summarize(trials, draws=10000):
    seeds = [r["seed"] for r in trials]
    if len(set(seeds)) != len(trials):
        raise ValueError("Duplicate seed")
    keys = (
        "model",
        "model_revision",
        "adapter_revision",
        "adapter_repo",
        "attn_only_subfolder",
        "gpu",
        "temperature",
        "max_tokens_none",
        "max_tokens_medium",
        "batch_size",
        "max_prefill_tokens",
    )
    config = {k: trials[0][k] for k in keys}
    rows = {p: [] for p in POLICIES}
    panel = None
    for run in trials:
        if any(run[k] != v for k, v in config.items()):
            raise ValueError("Inconsistent trial settings")
        for p in POLICIES:
            data = run["policies"][p]["details"]
            ids = [(r["domain"], r["id"]) for r in data]
            if panel is None:
                panel = ids
            if panel != ids or len(set(ids)) != len(ids) or len(ids) != run["num_prompts"]:
                raise ValueError("Incomplete or mismatched prompt panel")
            for row in data:
                expected = all(
                    row[k] for k in ("correct_none", "correct_med", "mode_compliant_none", "mode_compliant_med")
                )
                if row[PRIMARY] != expected:
                    raise ValueError("Inconsistent joint outcome")
            rows[p].append(data)
    groups = defaultdict(list)
    for i, (domain, _) in enumerate(panel):
        groups[domain].append(i)
    scores = {p: [sum(r[PRIMARY] for r in task) for task in zip(*runs, strict=True)] for p, runs in rows.items()}
    n = len(panel) * len(trials)
    result = {
        "config": config,
        "seeds": seeds,
        "unique_tasks": len(panel),
        "task_seed_pairs": n,
        "policies": {},
        "comparisons": {},
    }
    for p, counts in scores.items():
        result["policies"][p] = {
            "wins_by_seed": [sum(r[PRIMARY] for r in trial) for trial in rows[p]],
            "joint_pct": 100 * sum(counts) / n,
            "joint_pct_by_domain": {k: 100 * mean(counts[i] for i in ix) / len(trials) for k, ix in groups.items()},
            "means": {
                key: mean(r[key] for trial in rows[p] for r in trial)
                for key in (
                    "correct_none",
                    "correct_med",
                    "mode_compliant_none",
                    "mode_compliant_med",
                    "tokens_none",
                    "tokens_med",
                    "both_modes_correct",
                )
            },
        }
    for control in (CONTROL, "base"):
        diffs = [a - b for a, b in zip(scores[ADAPTER], scores[control], strict=True)]
        rng = random.Random(42)
        boot = sorted(
            100 * sum(diffs[i] for ix in groups.values() for i in rng.choices(ix, k=len(ix))) / n for _ in range(draws)
        )
        result["comparisons"][control] = {
            "delta_pp": 100 * sum(diffs) / n,
            "stratified_task_ci95_pp": [boot[int(draws * 0.025)], boot[int(draws * 0.975)]],
            "paired_task_sign_flip_p": sign_flip(diffs),
            "task_deltas_in_successes": dict(sorted(Counter(diffs).items())),
        }
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", type=Path, nargs="+")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    summary = summarize([json.loads(p.read_text()) for p in args.files])
    args.out.write_text(json.dumps(summary, indent=2) + "\n")
