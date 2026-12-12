"""Compare prompt conditions and replay an effort-dependent adapter switch on recorded routes."""

import argparse
import json
from collections import Counter
from pathlib import Path


def audit(folder):
    panels = {}
    for condition in ("transfer", "neutral", "benchmark"):
        run = json.loads((folder / f"{condition}.json").read_text())
        ids, base, attn = zip(*run["rows"], strict=True)
        if ids != tuple(range(700, 1212)) or Counter(base) != run["base"] or Counter(attn) != run["attention"]:
            raise ValueError("Expected 512 aligned rows and matching route counts")
        # A serving policy can bypass the adapter for medium requests. This is an offline replay.
        switch = [a.split("/")[0] + "/" + b.split("/")[1] for a, b in zip(attn, base, strict=True)]
        panels[condition] = {
            "system": run["metric"].split("none/medium, ")[1],
            "n": len(ids),
            "base": base.count("text/think"),
            "attention": attn.count("text/think"),
            "replay_adapter_only_for_none": switch.count("text/think"),
        }
    return panels


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    (args.folder / "routes.json").write_text(json.dumps(audit(args.folder), indent=2) + "\n")
