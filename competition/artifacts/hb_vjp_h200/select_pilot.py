"""Select on fixed-weight pilots with the same ten batches at each shape."""

import json, statistics as st
from pathlib import Path

data = json.loads(Path("precision.json").read_text())
out = {}
for name in ("dots", "back", "both"):
    points = []
    for key, row in data.items():
        series = row[name]
        ref = row["protected"]
        assert len(ref) == 10
        if series == "OOM":
            points.append(dict(shape=key, passed=False))
            continue
        assert len(series) == 10 and all(x["step"] == i for i, x in enumerate(series))
        speed = lambda s: st.median(x["ms"] for x in s[4:])
        ratio = speed(ref) / speed(series)
        drift = max(abs(y["loss_delta"]) / max(x["loss"], 1e-8) for x, y in zip(ref, series, strict=True))
        cosine = min(y["cos"] for y in series)
        ok = drift <= 0.004 and cosine >= 0.995
        points.append(dict(shape=key, gain=ratio, max_relative_loss_delta=drift, min_cosine=cosine, passed=ok))
    score = st.geometric_mean(p["gain"] for p in points) if all(p["passed"] for p in points) else 0
    out[name] = dict(score=score, points=points)
    print(
        name,
        round(score, 4),
        [
            (
                p["shape"],
                round(p.get("gain", 0), 3),
                round(p.get("max_relative_loss_delta", 1) * 100, 4),
                round(p.get("min_cosine", 0), 6),
            )
            for p in points
        ],
    )
Path("selection.json").write_text(json.dumps(out, indent=2) + "\n")
