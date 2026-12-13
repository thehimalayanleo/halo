"""Workload diagnostics only. No model pruning, timing changes or claimed performance."""

from pathlib import Path
import json
import numpy as np


def group(k):
    if (
        "_rel_sink_flash" in k
        or "flash_attn" in k
        or "flash_fwd" in k
        or "flash_bwd" in k
    ):
        return "Attention"
    if "enable_3x_kernel_for_sm9" in k:
        return "Grouped GEMM"
    if "_attnres_" in k:
        return "Block residual"
    if "_add_low_rank" in k:
        return "LoRA add"
    if any(
        s in k
        for s in (
            "_route_backward",
            "_gather_reduce",
            "_place_kernel",
            "_swiglu",
            "gather_kernel",
        )
    ):
        return "Expert routing and gates"
    if "conv_" in k:
        return "Convolution"
    if "gemm" in k.lower() or "cutlass" in k.lower() or "nvjet" in k:
        return "Other matrix products"
    if "copy" in k.lower() or "CUDAFunctor_add" in k:
        return "Copies and adds"
    if "norm" in k or "_l2_clip" in k or "tanh_blend" in k or "sigmoid_mul" in k:
        return "Norms and gates"
    return "Other"


def solve(a, b):
    u, s, vt = np.linalg.svd(a, full_matrices=False)
    return vt.T @ (
        (u.T @ b) * np.where(s > max(s) * 1e-10, 1 / np.maximum(s, 1.0e-20), 0.0)
    )


def positive_lars(a, y, steps):
    # Nonnegative least-angle path, stopping before any negative coefficient.
    active = []
    mu = np.zeros_like(y)
    for _ in range(steps):
        c = a.T @ (y - mu)
        left = [i for i in range(a.shape[1]) if i not in active]
        j = max(left, key=lambda i: c[i])
        if c[j] <= 1e-9:
            break
        active.append(j)
        x = a[:, active]
        w = solve(x.T @ x, np.ones(len(active)))
        if min(w) < -1.0e-9:
            active.pop()
            break
        d = x @ w
        g = a.T @ d
        eta = min(
            [
                c[j],
                *[
                    (c[j] - c[i]) / (1 - g[i])
                    for i in left
                    if i != j and 1 - g[i] > 1.0e-10
                ],
            ]
        )
        mu += eta * d
    return active


def pursuit(a, y, n):
    active = []
    res = y.copy()
    for _ in range(n):
        j = max(
            (i for i in range(a.shape[1]) if i not in active),
            key=lambda k: abs(a[:, k] @ res),
        )
        active.append(j)
        res = y - a[:, active] @ solve(a[:, active], y)
    return active


data = json.loads(Path("frontier.json").read_text())
result_path = Path("full/result.json")
if not result_path.exists():
    result_path = Path("../hb_compact_h200/full/result.json")
r = json.loads(result_path.read_text())
rows = [p for p in r["points"] if p["base_fits"] and p["key"] in data]
assert len(rows) >= 2
groups = sorted(set(group(k) for s in data.values() for k in s["kernel_ms"]))
a = np.zeros((len(rows), len(groups)))
schedule = []
for i, p in enumerate(rows):
    s = data[p["key"]]
    assert len(s["ms"]) == 48 and sum(s["bytes"][j] for j in s["chosen"]) <= s["budget"]
    schedule.append(
        [
            s["shape"],
            len(s["chosen"]),
            s["graph"],
            s["wall_ms"],
            s["fractional_bound"] - s["benefit"],
            s["remaining_ms"],
        ]
    )
    total = sum(s["kernel_ms"].values())
    assert total > 0
    for k, t in s["kernel_ms"].items():
        a[i, groups.index(group(k))] += t / total
assert np.allclose(a.sum(1), 1.0)
score = np.array([p["speedup"] for p in rows])
g = np.exp(np.log(score).mean())
y = np.full(len(rows), 1 - g / 5.0)
cols = [
    j
    for j, name in enumerate(groups)
    if name != "Other" and np.linalg.norm(a[:, j]) > 1.0e-6
]
x = a[:, cols]
x = x / np.linalg.norm(x, axis=0)
singular = np.linalg.svd(a, compute_uv=False)


def names(ids):
    return [groups[cols[j]] for j in ids]


def forecast(active, cut):
    return float(
        np.exp(
            np.mean(
                np.log(score / (1 - cut * a[:, [cols[j] for j in active]].sum(axis=1)))
            )
        )
    )


start = pursuit(x, y, 3)
selected = start[:]
while True:
    options = [selected] + [
        [j for j in selected if j != old] + [new]
        for old in selected
        for new in range(len(cols))
        if new not in selected
    ]
    best = max(options, key=lambda t: forecast(t, 0.5))
    if forecast(best, 0.5) <= forecast(selected, 0.5) + 1.0e-12:
        break
    selected = best
shares = {
    k: round(float(v) * 100, 3) for k, v in zip(groups, a.mean(axis=0), strict=True)
}
result = dict(
    shapes=len(rows),
    coverage=sorted(data),
    schedule=schedule,
    shares=shares,
    per_shape_shares=a.tolist(),
    groups=groups,
    svd_energy=(singular**2 / sum(singular**2)).tolist(),
    omp=names(start),
    lars=names(positive_lars(x, y, 3)),
    swaps=names(selected),
    hypothetical_halved=forecast(selected, 0.5),
    geomean=float(g),
    target_cut=float(y[0]),
)
Path("frontier_summary.json").write_text(json.dumps(result, indent=2))
print(
    {
        k: v
        for k, v in result.items()
        if k not in ("per_shape_shares", "groups", "coverage")
    }
)
lo, hi = 0.0, 1.0
for _ in range(48):
    mid = (lo + hi) / 2
    if forecast(selected, mid) < 5:
        lo = mid
    else:
        hi = mid
result["three_family_cut_for_five"] = hi
result["max_plan_gap_pct"] = max(s[4] / s[3] * 100 for s in schedule)
result["low_rank_add_only"] = forecast([cols.index(groups.index("LoRA add"))], 1.0)
print(
    "Target cut",
    hi,
    "max plan gap",
    result["max_plan_gap_pct"],
    "LoRA add bound",
    result["low_rank_add_only"],
)
Path("frontier_summary.json").write_text(json.dumps(result, indent=2))
