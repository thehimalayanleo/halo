"""Estimate a serving policy from existing paired outputs without selecting on answer quality."""

import argparse
import json
from collections import Counter
from pathlib import Path

from summarize_paired import ADAPTER, CONTROL, PRIMARY, sign_flip


def replay(panel):
    rows = {k: panel["policies"][k]["details"] for k in (ADAPTER, CONTROL, "base")}
    results = []
    for trained, prefix, base in zip(rows[ADAPTER], rows[CONTROL], rows["base"], strict=True):
        if len({r["id"] for r in (trained, prefix, base)}) != 1:
            raise ValueError("Mismatched prompts")
        direct = trained["correct_none"] and trained["mode_compliant_none"]
        reason = base["correct_med"] and base["mode_compliant_med"]
        results.append((bool(direct and reason), prefix[PRIMARY], trained[PRIMARY]))
    if len(results) != len({r["id"] for r in rows["base"]}) or len(results) != panel["num_prompts"]:
        raise ValueError("Incomplete panel")
    out = {
        "policy": "Offline replay, attention for none and unprefilled base for medium",
        "seed": panel.get("seed"),
        "n": len(results),
        "joint": sum(r[0] for r in results),
    }
    for i, name in enumerate([CONTROL, ADAPTER], 1):
        diff = [row[0] - row[i] for row in results]
        counts = Counter(diff)
        out[name] = {"wins": counts[1], "losses": counts[-1], "ties": counts[0], "paired_p": sign_flip(diff)}
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("panel", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.write_text(json.dumps(replay(json.loads(args.panel.read_text())), indent=2) + "\n")
