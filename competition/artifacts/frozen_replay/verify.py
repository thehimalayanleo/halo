"""Audit saved paired updates and the independent run on CPU."""

import hashlib
import json
from pathlib import Path
from statistics import median


def read(name):
    return json.loads(Path(name + ".json").read_text())


def verify():
    cases = read("full")
    cases["long"] = read("long_steps")["1"]
    for name, rows in cases.items():
        assert len(rows) == (25 if name == "long" else 6)
        for r in rows:
            assert r["exact_update"] and r["exact_grad"] and r["adapter_max"] == 0 and r["grad_rel"] == 0
            assert all(r["old"][k] == r["new"][k] for k in ("loss", "acc", "norm"))
        base, new = [median(r[k]["ms"] for r in rows) for k in ("old", "new")]
        print(name, len(rows), base, new, base / new)  # noqa: T201
    q = read("roundtrip")
    assert len(q["after"]) == 8 and q["after"] == q["restored"]
    assert len(set(read("long_meta")["ids"][:34])) == 34
    if Path("train.json").exists():
        train = read("train")
        assert len(train) == 26
        for x, r in zip(train[1:], cases["long"], strict=True):
            assert all(x[k] == r["new"][k] for k in ("loss", "acc", "norm"))
    if Path("adapter_model.safetensors").exists():
        digest = hashlib.sha256(Path("adapter_model.safetensors").read_bytes()).hexdigest()
        assert digest == "4db10a020360dc9c8ca82548f3ec510e705634fdd7dee66750b133d1cafd737a"


if __name__ == "__main__":
    verify()
