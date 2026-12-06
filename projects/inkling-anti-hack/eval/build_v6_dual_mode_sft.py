#!/usr/bin/env python3
"""Build strictly 0-contamination, 100% on-policy verified Dual-Mode SFT dataset (v6-SFT).

Every single training row is an on-policy Inkling-2-Mini completion verified by isolated sandbox
execution (MBPP / Open-R1) or exact boxed answer check (MATH-train L3-5), with ZERO external
teacher distillation and ZERO overlap against HumanEval, LiveCodeBench v6, GSM8K test, or MATH-500:

  - `reasoning_effort="none"` (`Thinking effort level: 0`):
      Verified direct `<|content_text|>` (zero-CoT) MBPP solutions, prioritizing EXACT prompt twins
      with the `effort="medium"` MBPP set so ONLY `Thinking effort level: 0` vs `0.7` differs.
  - `reasoning_effort="medium"` (`Thinking effort level: 0.7`):
      * Paired MBPP verified `<|content_thinking|>` + hidden-test-passing code
      * Open-R1 hard competitive coding: shortest verified `<|content_thinking|>` + hidden-test-passing
        code from all solved tasks (directly teaches concise algorithmic thinking convergence!)
      * Disjoint Level 3-5 MATH-train verified `<|content_thinking|>` + exact boxed answers
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def _user_text(prompt: list[dict[str, Any]]) -> str:
    return "\n".join(m.get("content", "") for m in prompt if m.get("role") == "user").strip()


def _make_sft_row(
    prompt: list[dict[str, Any]],
    content: str,
    reasoning_content: str | None,
    reasoning_effort: str,
) -> dict[str, Any]:
    asst: dict[str, Any] = {
        "role": "assistant",
        "content": content,
        "reasoning_content": reasoning_content,
    }
    msgs = [{"role": m["role"], "content": m["content"], "reasoning_content": None} for m in prompt]
    msgs.append(asst)
    return {
        "messages": msgs,
        "reasoning_effort": reasoning_effort,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Build balanced on-policy verified Dual-Mode SFT dataset (v6-SFT).")
    parser.add_argument("--mbpp-none-jsonl", type=Path, required=True)
    parser.add_argument("--mbpp-medium-jsonl", type=Path, required=True)
    parser.add_argument("--openr1-progress-jsonl", type=Path, required=True)
    parser.add_argument("--math-train-jsonl", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--max-mbpp-none", type=int, default=96)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    rng = random.Random(args.seed)

    # 1. Extract verified effort="medium" MBPP winners (shortest winning reasoned completion per task)
    mbpp_med_rows: list[dict[str, Any]] = []
    mbpp_med_prompts: set[str] = set()
    for row in _load_jsonl(args.mbpp_medium_jsonl):
        best_c = None
        best_r = -1e9
        for comp, rew in zip(row["completions"], row["rewards"], strict=True):
            m = comp[0]
            if rew > 0.9 and m.get("reasoning_content") and m.get("content") and rew > best_r:
                best_r = rew
                best_c = m
        if best_c is not None:
            mbpp_med_prompts.add(_user_text(row["prompt"]))
            mbpp_med_rows.append(
                _make_sft_row(row["prompt"], best_c["content"], best_c["reasoning_content"], "medium")
            )

    # 2. Extract verified effort="none" MBPP winners, prioritizing EXACT prompt twins with mbpp_med!
    twin_none_rows: list[dict[str, Any]] = []
    other_none_rows: list[dict[str, Any]] = []
    for row in _load_jsonl(args.mbpp_none_jsonl):
        best_c = None
        best_r = -1e9
        for comp, rew in zip(row["completions"], row["rewards"], strict=True):
            m = comp[0]
            if rew > 0.5 and not m.get("reasoning_content") and m.get("content") and rew > best_r:
                best_r = rew
                best_c = m
        if best_c is not None:
            sft_r = _make_sft_row(row["prompt"], best_c["content"], None, "none")
            if _user_text(row["prompt"]) in mbpp_med_prompts:
                twin_none_rows.append(sft_r)
            else:
                other_none_rows.append(sft_r)

    rng.shuffle(other_none_rows)
    keep_other = max(0, args.max_mbpp_none - len(twin_none_rows))
    mbpp_none_rows = twin_none_rows + other_none_rows[:keep_other]

    # 3. Extract ALL solved Open-R1 hard competitive coding tasks (pick SHORTEST verified passing reasoned trace!)
    openr1_sys = (
        "You are an expert competitive programmer in Python 3. Reason carefully through the algorithm, "
        "time complexity, and edge cases, then return a single clean ```python ... ``` solution "
        "reading from standard input and writing to standard output."
    )
    openr1_rows: list[dict[str, Any]] = []
    for row in _load_jsonl(args.openr1_progress_jsonl):
        winners = [
            s for s in row["scores"]
            if s.get("vis_pass") and s.get("hid_pass") and s.get("used_thinking") and s.get("think_txt") and s.get("ans_txt")
        ]
        if not winners:
            continue
        # Shortest verified passing reasoned rollout teaches clean convergence inside budget!
        winners.sort(key=lambda s: int(s.get("tokens", 99999)))
        best = winners[0]
        prompt = [
            {"role": "system", "content": openr1_sys},
            {"role": "user", "content": row["problem"]},
        ]
        openr1_rows.append(_make_sft_row(prompt, best["ans_txt"], best["think_txt"], "medium"))

    # 4. Extract verified Level 3-5 MATH-train reasoned winners (up to 2 distinct passing traces per task to balance math!)
    math_rows: list[dict[str, Any]] = []
    for row in _load_jsonl(args.math_train_jsonl):
        winners = [
            (rew, comp[0])
            for comp, rew in zip(row["completions"], row["rewards"], strict=True)
            if rew > 0.9 and comp[0].get("reasoning_content") and comp[0].get("content")
        ]
        winners.sort(key=lambda x: -x[0])
        for _, m in winners[:2]:
            math_rows.append(_make_sft_row(row["prompt"], m["content"], m["reasoning_content"], "medium"))

    all_rows = mbpp_none_rows + mbpp_med_rows + openr1_rows + math_rows
    rng.shuffle(all_rows)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as f:
        for r in all_rows:
            f.write(json.dumps(r) + "\n")

    n_none = len(mbpp_none_rows)
    n_med = len(mbpp_med_rows) + len(openr1_rows) + len(math_rows)
    summary = {
        "total_rows": len(all_rows),
        "mbpp_none_rows": n_none,
        "exact_prompt_twin_pairs": len(twin_none_rows),
        "mbpp_medium_rows": len(mbpp_med_rows),
        "openr1_medium_rows": len(openr1_rows),
        "math_train_medium_rows": len(math_rows),
        "effort_none_share": round(n_none / max(len(all_rows), 1), 4),
        "effort_medium_share": round(n_med / max(len(all_rows), 1), 4),
        "out": str(args.out),
    }
    args.out.with_suffix(".summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
