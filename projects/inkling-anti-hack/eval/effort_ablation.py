"""Replay each fixed assignment of recorded direct and reasoning requests, without choosing by outcome."""

import argparse
import json
from collections import Counter
from pathlib import Path

from summarize_paired import ADAPTER, CONTROL, PRIMARY, summarize


def replay(trials):
    summary = summarize(trials, draws=100)
    n = summary["unique_tasks"]
    runs = [run["policies"] for run in trials]
    for run in runs:
        for prefix, base in zip(run[CONTROL]["details"], run["base"]["details"], strict=True):
            if any(prefix[key] != base[key] for key in base if key.endswith("_med")):
                raise ValueError("Prefix did not reuse the base reasoning answers")
        for policy in (ADAPTER, CONTROL):
            for row in run[policy]["details"]:
                for mode, cap in (("none", "max_tokens_none"), ("med", "max_tokens_medium")):
                    length = row["tokens_" + mode]
                    if not 0 <= length <= summary["config"][cap]:
                        raise ValueError("Generated length outside the declared budget")

    def score(direct, reasoning):
        by_seed = []
        by_domain = Counter()
        by_task = [0] * n
        tokens = 0
        off_diagonal = 0
        for i, run in enumerate(runs):
            wins = 0
            for t, row in enumerate(run[direct]["details"]):
                ok = row["correct_none"] and row["mode_compliant_none"]
                for j, other in enumerate(runs):
                    med = other[reasoning]["details"][t]
                    success = ok and med["correct_med"] and med["mode_compliant_med"]
                    if i != j:
                        off_diagonal += success
                        continue
                    if direct == reasoning and success != row[PRIMARY]:
                        raise ValueError("Replay failed to reconstruct the original policy")
                    tokens += row["tokens_none"] + med["tokens_med"]
                    wins += success
                    by_task[t] += success
                    by_domain[row["domain"]] += success
            by_seed.append(wins)
        return {
            "direct": direct,
            "reasoning": reasoning,
            "joint_by_seed": by_seed,
            "joint_by_domain": dict(by_domain),
            "successes_per_task_histogram": [by_task.count(i) for i in range(len(runs) + 1)],
            "joint_different_seeds": off_diagonal,
            "generated_tokens": tokens,
        }

    return {
        "seeds": summary["seeds"],
        "unique_tasks": n,
        "matched_pairs": n * len(runs),
        "different_seed_pairs": n * len(runs) * (len(runs) - 1),
        "policies": [score(d, r) for d in (CONTROL, ADAPTER) for r in (CONTROL, ADAPTER)],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", nargs="+", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    result = replay([json.loads(f.read_text()) for f in args.files])
    args.out.write_text(json.dumps(result, indent=2) + "\n")
