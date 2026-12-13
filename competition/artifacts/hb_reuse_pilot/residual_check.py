"""Independent scalar identity for the saved reduction, including zero scale and nonzero eps."""

import math
import random
import json

rng = random.Random(42)
rows = []
for h in (7, 2304):
    for q in (1, 3, 4, 8):
        for s in (0.0, h**-0.5):

            def vec():
                return [rng.uniform(-1.0, 1.0) for _ in range(h)]

            def dot(x, y):
                return math.fsum(a * b for a, b in zip(x, y, strict=True))

            x = vec()
            u = [vec() for _ in range(q)]
            d = [vec() for _ in range(q)]
            w = [rng.random() for _ in range(q)]
            dz = [rng.uniform(-1.0, 1.0) for _ in range(q)]
            r = (dot(x, x) / h + 1.0e-6) ** -0.5
            dy = [
                math.fsum(w[j] * d[j][i] + s * dz[j] * u[j][i] for j in range(q))
                for i in range(h)
            ]
            dw = [r * dot(v, x) for v in d]
            logits = [s * r * dot(v, x) for v in u]
            base = r**3 * dot(dy, x) / h
            candidate = r * r * (dot(w, dw) + dot(dz, logits)) / h
            assert math.isclose(candidate, base, abs_tol=1.0e-14, rel_tol=1.0e-13)
            rows.append(dict(h=h, q=q, s=s, error=abs(base - candidate)))
print(len(rows), max(row["error"] for row in rows))
open("residual_check.json", "w").write(json.dumps(rows, indent=2) + "\n")
