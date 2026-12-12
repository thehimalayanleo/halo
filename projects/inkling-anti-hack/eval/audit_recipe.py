"""Count distinct supervised examples and compare the selected adapter on matched LiveCodeBench IDs."""

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path


def audit(file):
    rows = [json.loads(line) for line in file.read_text().splitlines()]
    modes = defaultdict(set)
    for row in rows:
        assert row["messages"][-1]["role"] == "assistant"
        key = json.dumps(row["messages"][:-1], sort_keys=True)
        modes[key].add(row["reasoning_effort"])
    folder = Path(__file__).resolve().parents[1] / "results"

    def by_id(name):
        details = json.loads((folder / name).read_text())["details"]
        indexed = {row["question_id"]: row for row in details}
        assert len(indexed) == len(details)
        return indexed

    base = by_id("lcb6_base_medium.json")
    attn = by_id("lcb6_em95_attn_only_v6b_medium.json")
    assert set(attn) == {k for k, row in base.items() if row["difficulty"] in ("easy", "medium")}
    outcomes = Counter()
    for k, row in attn.items():
        assert base[k]["platform"] == row["platform"] and base[k]["difficulty"] == row["difficulty"]
        outcomes[f"base_{int(base[k]['all_pass'])}_attn_{int(row['all_pass'])}"] += 1
    return {
        "training_sha256": hashlib.sha256(file.read_bytes()).hexdigest(),
        "weighted_rows": len(rows),
        "distinct_rows": len({json.dumps(row, sort_keys=True) for row in rows}),
        "rows_per_mode": Counter(row["reasoning_effort"] for row in rows),
        "unique_message_prefixes": len(modes),
        "prefixes_by_effort": Counter("+".join(sorted(s)) for s in modes.values()),
        "lcb_easy_medium_base_h200_attn_gb10": outcomes,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.write_text(json.dumps(audit(args.file), indent=2) + "\n")
