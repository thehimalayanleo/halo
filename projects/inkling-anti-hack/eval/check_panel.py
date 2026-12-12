"""Run positive and negative controls through the same Python scorer as the H200 paired trial."""

import argparse
import json
from pathlib import Path

import paired_two_mode_eval as paired
from datasets import load_dataset


def check_panel():
    items = paired.load_paired_prompts(64, 64, 128, 64)
    ds = load_dataset("evalplus/humanevalplus", revision="d32357cf319e50e9c8d8dab5ea876c72b0fd321b", split="test")
    solutions = {row["task_id"]: row["canonical_solution"] for row in ds}
    failed, passed = [], []
    for item in items[:64]:
        task = item["he_task"]
        canonical = solutions[item["id"]]
        wrong = f"def {task['entry_point']}(*args, **kwargs):\n    raise ValueError()"
        if not paired._score_coding_one(item, canonical)[1]:
            failed.append(item["id"])
        if paired._score_coding_one(item, wrong)[1]:
            passed.append(item["id"])
    return {
        "reference": "evalplus/humanevalplus",
        "tasks": 64,
        "canonical_failures": failed,
        "exception_passes": passed,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.write_text(json.dumps(check_panel(), indent=2) + "\n")
