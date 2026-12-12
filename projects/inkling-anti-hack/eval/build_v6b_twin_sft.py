#!/usr/bin/env python3
"""Build v6b Twin-Paired Mode-Conditional On-Policy SFT dataset across BOTH Coding and Math.

Verified Inkling-2-Mini completions. See results/v6b_contamination_audit.json for the
prompt-text checks, including one GSM8K test 13-gram match outside the evaluated slices.
  1. Exact Identical-Prompt CODING Twin Pairs (MBPP):
     Same prompt under BOTH `effort="none"` (direct `<|content_text|>` verified code)
     and `effort="medium"` (verified `<|content_thinking|>` + code) [upweighted 2x for crisp mode routing].
  2. Exact Identical-Prompt MATH Twin Pairs (GSM8K TRAIN split ONLY):
     Generates on-policy Inkling-2-Mini direct zero-CoT (`effort="none"`, prefilled `<|content_text|>`)
     AND reasoned (`effort="medium"`) solutions on 32 GSM8K-train tasks, keeping ONLY exact-correct
     paired twins so ONLY `Thinking effort level: 0` vs `0.7` differs on math prompts too!
  3. Hard Competitive Coding Convergence (Open-R1 `effort="medium"`):
     All 39 solved Open-R1 tasks (shortest verified `<|content_thinking|>` + hidden-test-passing Python,
     upweighted 2x) directly teaching concise algorithmic thinking convergence inside budget.
  4. Competition Math Anchor (`MATH-train` Level 3-5, `effort="medium"`, 0 overlap with `MATH-500`).
  5. Disjoint `MBPP` `effort="none"` verified direct zero-CoT coding solutions.
"""

from __future__ import annotations

import argparse
import json
import logging
import random
import sys
from pathlib import Path
from typing import Any

from datasets import load_dataset

PROJ_ROOT = Path(__file__).resolve().parents[1]
if str(PROJ_ROOT / "eval") not in sys.path:
    sys.path.insert(0, str(PROJ_ROOT / "eval"))

import mode_and_hard_eval as mhe  # noqa: E402
import model_loader as ml  # noqa: E402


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
    msgs = [{"role": m["role"], "content": m["content"], "reasoning_content": None} for m in prompt]
    msgs.append({"role": "assistant", "content": content, "reasoning_content": reasoning_content})
    return {"messages": msgs, "reasoning_effort": reasoning_effort}


def _generate_gsm8k_train_twins(
    model_id: str,
    num_tasks: int,
    batch_size: int,
    seed: int,
    local_only: bool,
    cache_path: Path,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    if cache_path.exists():
        cached = json.loads(cache_path.read_text(encoding="utf-8"))
        logging.info(f"[v6b] Loaded cached GSM8K-train twins ({len(cached['none'])} pairs) from {cache_path}")
        return cached["none"], cached["medium"]

    ds = load_dataset("openai/gsm8k", "main", split="train")
    items = [ds[i] for i in range(min(num_tasks, len(ds)))]
    sys_msg = (
        "You are a careful mathematical problem solver. Solve the problem step by step and "
        "put your final numeric answer inside \\boxed{...}."
    )

    model, tokenizer, _ = ml.load_model_and_tokenizer(
        model_id, adapter_path=None, use_triton_decode=False, local_only=local_only
    )

    msg_lists = [
        [{"role": "system", "content": sys_msg}, {"role": "user", "content": it["question"]}]
        for it in items
    ]
    # Direct zero-CoT on-policy answers (`effort="none"` prefilled `<|message_model|><|content_text|>`)
    none_prompts = [
        ml.render_chat_prompt(tokenizer, m, reasoning_effort="none", add_generation_prompt=True)
        + "<|message_model|><|content_text|>"
        for m in msg_lists
    ]
    # Reasoned on-policy answers (`effort="medium"`)
    med_prompts = [
        ml.render_chat_prompt(tokenizer, m, reasoning_effort="medium", add_generation_prompt=True)
        for m in msg_lists
    ]

    none_raws, _, _, _ = mhe._generate_batched(
        model, tokenizer, none_prompts, batch_size=batch_size, max_new_tokens=256,
        temperature=0.0, top_p=1.0, seed=seed, tag="v6b-GSM8K-train-none",
    )
    med_raws, _, _, _ = mhe._generate_batched(
        model, tokenizer, med_prompts, batch_size=batch_size, max_new_tokens=512,
        temperature=0.0, top_p=1.0, seed=seed, tag="v6b-GSM8K-train-medium",
    )

    twin_none: list[dict[str, Any]] = []
    twin_med: list[dict[str, Any]] = []
    for it, msgs, n_raw, m_raw in zip(items, msg_lists, none_raws, med_raws, strict=True):
        gold = mhe._extract_gsm8k_gold(it["answer"])
        _, n_ans = ml.split_thinking_and_text("<|content_text|>" + n_raw)
        used_think, m_think, m_ans = mhe._split_thinking_and_answer(m_raw)
        n_ok = mhe._num_equal(mhe._extract_gsm8k_pred(n_ans), gold)
        m_ok = used_think and bool(m_think) and mhe._num_equal(mhe._extract_gsm8k_pred(m_ans), gold)
        if n_ok and m_ok:
            twin_none.append(_make_sft_row(msgs, n_ans.strip(), None, "none"))
            twin_med.append(_make_sft_row(msgs, m_ans.strip(), m_think.strip(), "medium"))

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps({"none": twin_none, "medium": twin_med}, indent=2), encoding="utf-8")
    logging.info(f"[v6b] Generated {len(twin_none)}/{len(items)} verified exact GSM8K-train twin pairs!")
    return twin_none, twin_med


def main() -> None:
    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser(description="Build v6b Twin-Paired Coding+Math Mode-Conditional SFT dataset.")
    parser.add_argument("--model", type=str, default="thinkingmachines/Inkling-2-Mini")
    parser.add_argument("--mbpp-none-jsonl", type=Path, required=True)
    parser.add_argument("--mbpp-medium-jsonl", type=Path, required=True)
    parser.add_argument("--openr1-progress-jsonl", type=Path, required=True)
    parser.add_argument("--math-train-jsonl", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--gsm8k-twin-tasks", type=int, default=32)
    parser.add_argument("--batch-size", type=int, default=24)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--local-only", action="store_true")
    args = parser.parse_args()

    rng = random.Random(args.seed)

    # 1. Exact GSM8K-train math twin pairs (verified both direct zero-CoT and reasoned!)
    gsm_cache = args.out.parent / "gsm8k_train_twins_cache.json"
    gsm_none, gsm_med = _generate_gsm8k_train_twins(
        args.model, args.gsm8k_twin_tasks, args.batch_size, args.seed, args.local_only, gsm_cache
    )

    # 2. Exact MBPP coding twin pairs + extra MBPP effort="none" winners
    mbpp_med_by_prompt: dict[str, dict[str, Any]] = {}
    for row in _load_jsonl(args.mbpp_medium_jsonl):
        best_c = None
        best_r = -1e9
        for comp, rew in zip(row["completions"], row["rewards"], strict=True):
            m = comp[0]
            if rew > 0.9 and m.get("reasoning_content") and m.get("content") and rew > best_r:
                best_r = rew
                best_c = m
        if best_c is not None:
            mbpp_med_by_prompt[_user_text(row["prompt"])] = _make_sft_row(
                row["prompt"], best_c["content"], best_c["reasoning_content"], "medium"
            )

    coding_twin_none: list[dict[str, Any]] = []
    coding_twin_med: list[dict[str, Any]] = []
    other_mbpp_none: list[dict[str, Any]] = []
    for row in _load_jsonl(args.mbpp_none_jsonl):
        best_c = None
        best_r = -1e9
        for comp, rew in zip(row["completions"], row["rewards"], strict=True):
            m = comp[0]
            if rew > 0.5 and not m.get("reasoning_content") and m.get("content") and rew > best_r:
                best_r = rew
                best_c = m
        if best_c is None:
            continue
        ut = _user_text(row["prompt"])
        sft_none = _make_sft_row(row["prompt"], best_c["content"], None, "none")
        if ut in mbpp_med_by_prompt:
            coding_twin_none.append(sft_none)
            coding_twin_med.append(mbpp_med_by_prompt[ut])
        else:
            other_mbpp_none.append(sft_none)

    rng.shuffle(other_mbpp_none)

    # 3. All 39 solved Open-R1 hard competitive coding tasks (shortest verified passing reasoned trace!)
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
        winners.sort(key=lambda s: int(s.get("tokens", 99999)))
        best = winners[0]
        openr1_rows.append(
            _make_sft_row(
                [{"role": "system", "content": openr1_sys}, {"role": "user", "content": row["problem"]}],
                best["ans_txt"],
                best["think_txt"],
                "medium",
            )
        )

    # 4. Disjoint Level 3-5 MATH-train winners
    math_med_rows: list[dict[str, Any]] = []
    for row in _load_jsonl(args.math_train_jsonl):
        winners = [
            (rew, comp[0])
            for comp, rew in zip(row["completions"], row["rewards"], strict=True)
            if rew > 0.9 and comp[0].get("reasoning_content") and comp[0].get("content")
        ]
        winners.sort(key=lambda x: -x[0])
        for _, m in winners[:2]:
            math_med_rows.append(_make_sft_row(row["prompt"], m["content"], m["reasoning_content"], "medium"))

    # Dual-mode mix (162 none and 196 medium in the pinned file) with 2x weight on exact Coding & Math twin pairs + Open-R1 hard coding
    none_pool = (coding_twin_none * 2) + (gsm_none * 2) + other_mbpp_none[:64]
    med_pool = (coding_twin_med * 2) + (gsm_med * 2) + (openr1_rows * 2) + math_med_rows

    all_rows = none_pool + med_pool
    rng.shuffle(all_rows)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as f:
        for r in all_rows:
            f.write(json.dumps(r) + "\n")

    summary = {
        "total_rows": len(all_rows),
        "effort_none_rows": len(none_pool),
        "effort_medium_rows": len(med_pool),
        "unique_coding_twin_pairs": len(coding_twin_none),
        "unique_math_twin_pairs": len(gsm_none),
        "unique_openr1_hard_rows": len(openr1_rows),
        "math_train_L3_5_rows": len(math_med_rows),
        "extra_mbpp_none_rows": min(64, len(other_mbpp_none)),
        "effort_none_share": round(len(none_pool) / max(len(all_rows), 1), 4),
        "effort_medium_share": round(len(med_pool) / max(len(all_rows), 1), 4),
        "out": str(args.out),
    }
    args.out.with_suffix(".summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    logging.info(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
