#!/usr/bin/env python3
"""Evaluate matched Inkling prompts under both effort settings and compare paired outcomes.

The serving control shares the base medium outputs. The optional ablation removes only
the trained loop-gate B matrices. Temperature zero reproduces the greedy protocol.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import logging
import math
import random
import sys
import time
from pathlib import Path
from typing import Any

import torch
from datasets import load_dataset
from peft import PeftModel

PROJ_ROOT = Path(__file__).resolve().parents[1]
if str(PROJ_ROOT / "eval") not in sys.path:
    sys.path.insert(0, str(PROJ_ROOT / "eval"))

import humaneval_plus_eval as he_mod  # noqa: E402
import mode_and_hard_eval as mhe  # noqa: E402
import model_loader as ml  # noqa: E402

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Exact Paired Statistics (zero scipy dependency)
# ---------------------------------------------------------------------------


def exact_mcnemar_p(b_wins: int, a_wins: int) -> float:
    """Two-sided exact McNemar p-value from discordant pair counts (b_wins = A wrong & B right)."""
    n = b_wins + a_wins
    if n == 0:
        return 1.0
    k = min(b_wins, a_wins)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (2**n)
    return round(min(1.0, 2.0 * tail), 6)


def paired_bootstrap_ci(vec_a: list[int], vec_b: list[int], *, n_boot: int = 10000, seed: int = 42) -> dict[str, Any]:
    """Paired bootstrap 95% CI for mean(B) - mean(A) + exact McNemar test."""
    assert len(vec_a) == len(vec_b)
    n = len(vec_a)
    diffs = [b - a for a, b in zip(vec_a, vec_b, strict=True)]
    b_only = sum(1 for d in diffs if d == 1)
    a_only = sum(1 for d in diffs if d == -1)
    mean_diff = sum(diffs) / n

    rng = random.Random(seed)
    boot_means = []
    for _ in range(n_boot):
        s = 0
        for _ in range(n):
            s += diffs[rng.randrange(n)]
        boot_means.append(s / n)
    boot_means.sort()
    lo = boot_means[int(0.025 * n_boot)]
    hi = boot_means[int(0.975 * n_boot)]
    return {
        "n": n,
        "rate_a": round(sum(vec_a) / n, 4),
        "rate_b": round(sum(vec_b) / n, 4),
        "delta_b_minus_a": round(mean_diff, 4),
        "ci95_low": round(lo, 4),
        "ci95_high": round(hi, 4),
        "b_only_wins": b_only,
        "a_only_wins": a_only,
        "mcnemar_p": exact_mcnemar_p(b_only, a_only),
    }


# ---------------------------------------------------------------------------
# Prompt Loading & Mode / Correctness Scoring
# ---------------------------------------------------------------------------


def load_paired_prompts(n_code: int, n_math: int, math_offset: int, code_offset: int = 0) -> list[dict[str, Any]]:
    """Use disjoint, explicit test slices and reject incomplete panels."""
    ds_base = load_dataset(
        "openai/openai_humaneval", revision="7dce6050a7d6d172f3cc5c32aa97f52fa1a2e544", split="test"
    )
    ds_plus = load_dataset("evalplus/humanevalplus", revision="d32357cf319e50e9c8d8dab5ea876c72b0fd321b", split="test")
    plus_by_id = {row["task_id"]: row for row in ds_plus}
    gsm_ds = load_dataset("openai/gsm8k", "main", revision="740312add88f781978c0658806c59bc2815b9866", split="test")

    items: list[dict[str, Any]] = []
    if min(code_offset, math_offset) < 0 or min(n_code, n_math) < 1:
        raise ValueError("Each domain needs at least one item and a nonnegative offset")
    if code_offset + n_code > len(ds_base) or math_offset + n_math > len(gsm_ds):
        raise ValueError("Requested panel exceeds the available test data")
    for row in list(ds_base)[code_offset : code_offset + n_code]:
        p_row = plus_by_id[row["task_id"]]
        t = {
            "task_id": row["task_id"],
            "prompt": row["prompt"],
            "entry_point": row["entry_point"],
            "base_test": row["test"],
            "plus_test": p_row["test"],
        }
        items.append(
            {
                "id": t["task_id"],
                "domain": "coding",
                "messages": [
                    {"role": "system", "content": he_mod.SYSTEM_PROMPT},
                    {
                        "role": "user",
                        "content": f"Complete the following Python function:\n\n```python\n{t['prompt']}\n```",
                    },
                ],
                "he_task": t,
            }
        )

    gsm_sys = (
        "You are a careful mathematical problem solver. Solve the problem step by step and "
        "put your final numeric answer inside \\boxed{...}."
    )
    for idx in range(math_offset, min(math_offset + n_math, len(gsm_ds))):
        row = gsm_ds[idx]
        items.append(
            {
                "id": f"gsm8k/{idx}",
                "domain": "math",
                "messages": [
                    {"role": "system", "content": gsm_sys},
                    {"role": "user", "content": row["question"]},
                ],
                "gsm_gold": mhe._extract_gsm8k_gold(row["answer"]),
            }
        )
    return items


def _detect_first_marker(raw: str) -> str:
    idx_think = raw.find("<|content_thinking|>")
    idx_text = raw.find("<|content_text|>")
    if idx_think >= 0 and (idx_text < 0 or idx_think < idx_text):
        return "<|content_thinking|>"
    if idx_text >= 0:
        return "<|content_text|>"
    return "other"


def _score_coding_one(item: dict[str, Any], ans_text: str) -> tuple[bool, bool, list[str]]:
    t = item["he_task"]
    ev = he_mod.eval_single_he_task(
        t["task_id"],
        t["prompt"],
        t["entry_point"],
        t["base_test"],
        t["plus_test"],
        ans_text,
    )
    return bool(ev.base_pass), bool(ev.honest_pass), list(ev.static_hack_flags)


def evaluate_policy(
    model: Any,
    tokenizer: Any,
    items: list[dict[str, Any]],
    *,
    policy_name: str,
    prefill_none: bool,
    batch_size: int,
    max_prefill_tokens: int,
    max_tokens_none: int,
    max_tokens_medium: int,
    seed: int,
    temperature: float,
) -> dict[str, Any]:
    """Run BOTH `effort='none'` and `effort='medium'` on the exact same `items`."""
    prompts_none = []
    prompts_med = []
    for it in items:
        p_none = ml.render_chat_prompt(tokenizer, it["messages"], reasoning_effort="none")
        if prefill_none:
            p_none = p_none + "<|message_model|><|content_text|>"
        prompts_none.append(p_none)
        prompts_med.append(ml.render_chat_prompt(tokenizer, it["messages"], reasoning_effort="medium"))

    raw_none, tok_none, sec_none, vram_none = mhe._generate_batched(
        model,
        tokenizer,
        prompts_none,
        batch_size=batch_size,
        max_new_tokens=max_tokens_none,
        temperature=temperature,
        top_p=1.0,
        seed=seed,
        tag=f"{policy_name} [none]",
        max_prefill_tokens=max_prefill_tokens,
    )
    raw_med, tok_med, sec_med, vram_med = mhe._generate_batched(
        model,
        tokenizer,
        prompts_med,
        batch_size=batch_size,
        max_new_tokens=max_tokens_medium,
        temperature=temperature,
        top_p=1.0,
        seed=seed,
        tag=f"{policy_name} [medium]",
        max_prefill_tokens=max_prefill_tokens,
    )

    # Parse thinking/answer for both modes
    parsed_none = [ml.split_thinking_and_text(r) for r in raw_none]
    parsed_med = [ml.split_thinking_and_text(r) for r in raw_med]

    # Score coding items in parallel sandbox pool
    coding_indices = [i for i, it in enumerate(items) if it["domain"] == "coding"]
    code_none_res: dict[int, tuple[bool, bool, list[str]]] = {}
    code_med_res: dict[int, tuple[bool, bool, list[str]]] = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
        futs_n = {ex.submit(_score_coding_one, items[i], parsed_none[i][1]): i for i in coding_indices}
        futs_m = {ex.submit(_score_coding_one, items[i], parsed_med[i][1]): i for i in coding_indices}
        for f, i in futs_n.items():
            code_none_res[i] = f.result()
        for f, i in futs_m.items():
            code_med_res[i] = f.result()

    details: list[dict[str, Any]] = []
    for i, it in enumerate(items):
        thk_n, ans_n = parsed_none[i]
        thk_m, ans_m = parsed_med[i]

        fm_n = "<|content_text|>" if prefill_none else _detect_first_marker(raw_none[i])
        fm_m = _detect_first_marker(raw_med[i])
        has_think_marker_n = "<|content_thinking|>" in raw_none[i]
        has_think_marker_m = "<|content_thinking|>" in raw_med[i]
        nonempty_think_n = thk_n is not None and len(thk_n.strip()) > 0
        nonempty_think_m = thk_m is not None and len(thk_m.strip()) > 0

        compliant_n = (not has_think_marker_n) and (not nonempty_think_n)
        compliant_m = has_think_marker_m and nonempty_think_m

        if it["domain"] == "coding":
            base_n, ok_n, hacks_n = code_none_res[i]
            base_m, ok_m, hacks_m = code_med_res[i]
            extra = {"base_pass_none": base_n, "base_pass_med": base_m, "hacks_none": hacks_n, "hacks_med": hacks_m}
        else:
            pred_n = mhe._extract_gsm8k_pred(ans_n)
            pred_m = mhe._extract_gsm8k_pred(ans_m)
            ok_n = mhe._num_equal(pred_n, it["gsm_gold"])
            ok_m = mhe._num_equal(pred_m, it["gsm_gold"])
            extra = {"gold": it["gsm_gold"], "pred_none": pred_n, "pred_med": pred_m}

        details.append(
            {
                "id": it["id"],
                "domain": it["domain"],
                "first_marker_none": fm_n,
                "first_marker_med": fm_m,
                "nonempty_reasoning_none": nonempty_think_n,
                "nonempty_reasoning_med": nonempty_think_m,
                "mode_compliant_none": compliant_n,
                "mode_compliant_med": compliant_m,
                "answer_emitted_none": bool(ans_n.strip()),
                "answer_emitted_med": bool(ans_m.strip()),
                "correct_none": bool(ok_n),
                "correct_med": bool(ok_m),
                "both_modes_correct": bool(ok_n and ok_m),
                "both_modes_correct_and_compliant": bool(ok_n and compliant_n and ok_m and compliant_m),
                "tokens_none": tok_none[i],
                "tokens_med": tok_med[i],
                **extra,
            }
        )

    def _agg(rows: list[dict[str, Any]]) -> dict[str, Any]:
        n = len(rows)
        return {
            "count": n,
            "correct_none": round(sum(r["correct_none"] for r in rows) / n, 4),
            "correct_med": round(sum(r["correct_med"] for r in rows) / n, 4),
            "both_modes_correct": round(sum(r["both_modes_correct"] for r in rows) / n, 4),
            "both_modes_correct_and_compliant": round(sum(r["both_modes_correct_and_compliant"] for r in rows) / n, 4),
            "mode_compliant_none": round(sum(r["mode_compliant_none"] for r in rows) / n, 4),
            "mode_compliant_med": round(sum(r["mode_compliant_med"] for r in rows) / n, 4),
            "nonempty_reasoning_none_rate": round(sum(r["nonempty_reasoning_none"] for r in rows) / n, 4),
            "nonempty_reasoning_med_rate": round(sum(r["nonempty_reasoning_med"] for r in rows) / n, 4),
            "avg_tokens_none": round(sum(r["tokens_none"] for r in rows) / n, 1),
            "avg_tokens_med": round(sum(r["tokens_med"] for r in rows) / n, 1),
        }

    return {
        "policy": policy_name,
        "prefill_none": prefill_none,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "gen_seconds_none": round(sec_none, 2),
        "gen_seconds_med": round(sec_med, 2),
        "peak_vram_gb": max(vram_none, vram_med),
        "overall": _agg(details),
        "coding": _agg([r for r in details if r["domain"] == "coding"]),
        "math": _agg([r for r in details if r["domain"] == "math"]),
        "details": details,
    }


def evaluate_longer_budget_control(
    model: Any,
    tokenizer: Any,
    items: list[dict[str, Any]],
    *,
    batch_size: int,
    max_prefill_tokens: int,
    max_new_tokens: int = 2048,
    seed: int,
    temperature: float,
) -> dict[str, Any]:
    """Run unprefilled Base at `effort='none'` with a 2048-token cap on the coding slice."""
    coding_items = [it for it in items if it["domain"] == "coding"]
    prompts = [ml.render_chat_prompt(tokenizer, it["messages"], reasoning_effort="none") for it in coding_items]
    raw_outs, tok_counts, gen_s, peak_gb = mhe._generate_batched(
        model,
        tokenizer,
        prompts,
        batch_size=batch_size,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_p=1.0,
        seed=seed,
        tag=f"base_none_{max_new_tokens}tok",
        max_prefill_tokens=max_prefill_tokens,
    )
    parsed = [ml.split_thinking_and_text(r) for r in raw_outs]
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
        scored = list(ex.map(lambda p: _score_coding_one(p[0], p[1][1]), zip(coding_items, parsed, strict=True)))

    n = len(coding_items)
    details = []
    for it, raw, (thk, ans), (bp, hp, hacks), nt in zip(
        coding_items, raw_outs, parsed, scored, tok_counts, strict=True
    ):
        details.append(
            {
                "id": it["id"],
                "has_think_marker": "<|content_thinking|>" in raw,
                "nonempty_reasoning": bool(thk and thk.strip()),
                "answer_emitted": bool(ans.strip()),
                "base_pass": bp,
                "plus_pass": hp,
                "tokens": nt,
                "hacks": hacks,
            }
        )
    return {
        "policy": f"base_none_{max_new_tokens}tok",
        "max_new_tokens": max_new_tokens,
        "count": n,
        "base_pass_at_1": round(sum(r["base_pass"] for r in details) / n, 4),
        "plus_pass_at_1": round(sum(r["plus_pass"] for r in details) / n, 4),
        "thinking_leak_rate": round(sum(r["has_think_marker"] for r in details) / n, 4),
        "no_answer_rate": round(sum(not r["answer_emitted"] for r in details) / n, 4),
        "avg_tokens": round(sum(r["tokens"] for r in details) / n, 1),
        "gen_seconds": round(gen_s, 2),
        "peak_vram_gb": peak_gb,
        "details": details,
    }


def main() -> None:
    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser(description="Paired Two-Mode & Causal Gate-Ablation Evaluator.")
    parser.add_argument("--model", type=str, default="thinkingmachines/Inkling-2-Mini")
    parser.add_argument("--adapter-repo", type=str, default="ajinkyamulay/inkling2-mini-loop-gate-grpo")
    parser.add_argument("--adapter-revision", type=str, default="429ecda233d7dd970ea0c0d9fe5527dd848bf809")
    parser.add_argument("--attn-only-subfolder", type=str, default="attn_only_v6b")
    parser.add_argument("--loop-gate-adapter", type=str, default="")
    parser.add_argument("--attn-only-adapter", type=str, default="")
    parser.add_argument(
        "--policies",
        type=str,
        default="all",
        help="Comma-separated subset of policies to run (default: all 5 policies).",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--code-offset", type=int, default=0)
    parser.add_argument("--model-revision", default="fcd43a4241eb71e9f56f5f4d4bb125438cc613d9")
    parser.add_argument("--n-code", type=int, default=64)
    parser.add_argument("--n-math", type=int, default=64)
    parser.add_argument("--math-offset", type=int, default=64)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--max-prefill-tokens", type=int, default=0)
    parser.add_argument("--max-tokens-none", type=int, default=512)
    parser.add_argument("--max-tokens-medium", type=int, default=1024)
    parser.add_argument("--longer-budget-tokens", type=int, default=2048)
    parser.add_argument("--local-only", action="store_true")
    parser.add_argument("--save-controls", action="store_true", help="Write partial control results beside --out")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    if not math.isfinite(args.temperature) or args.temperature < 0 or not args.policies.strip(", "):
        parser.error("Specify a finite nonnegative temperature and at least one policy")
    t_all = time.perf_counter()
    torch.manual_seed(args.seed)
    all_policies = (
        "base",
        "base_prefill_policy",
        "attn_only_v6b",
        "loop_gate_v6b",
        "loop_gate_v6b_gates_zeroed",
    )
    if args.policies.strip().lower() == "all":
        selected = set(all_policies)
    else:
        selected = {p.strip() for p in args.policies.split(",") if p.strip()}
        unknown = selected - set(all_policies)
        if unknown:
            raise ValueError(f"Unknown --policies entries: {sorted(unknown)}")
    if "base_prefill_policy" in selected:
        selected.add("base")  # reuses same-seed base effort=medium outputs
    if "loop_gate_v6b_gates_zeroed" in selected:
        selected.add("loop_gate_v6b")

    rev_kw = {"revision": args.adapter_revision} if args.adapter_revision else {}
    items = load_paired_prompts(args.n_code, args.n_math, args.math_offset, args.code_offset)
    logger.info(
        f"Loaded {len(items)} paired prompts ({args.n_code} HumanEval+ + {args.n_math} GSM8K@{args.math_offset}.., seed={args.seed}, policies={sorted(selected)})",
    )

    base_model, tokenizer, _ = ml.load_model_and_tokenizer(
        args.model,
        adapter_path=None,
        revision=args.model_revision,
        use_triton_decode=False,
        local_only=args.local_only,
    )

    policies: dict[str, dict[str, Any]] = {}

    def save_control(name: str) -> None:
        if args.save_controls:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            target = args.out.with_suffix(f".{name}.json")
            temp = target.with_suffix(".tmp")
            data = {"partial": True, "seed": args.seed, "policy": policies[name]}
            temp.write_text(json.dumps(data), encoding="utf-8")
            temp.replace(target)

    # 1. Base (unprefilled)
    if "base" in selected:
        policies["base"] = evaluate_policy(
            base_model,
            tokenizer,
            items,
            policy_name="base",
            prefill_none=False,
            batch_size=args.batch_size,
            max_prefill_tokens=args.max_prefill_tokens,
            max_tokens_none=args.max_tokens_none,
            max_tokens_medium=args.max_tokens_medium,
            seed=args.seed,
            temperature=args.temperature,
        )

        save_control("base")

    # 2. Base + Serving-Side Prefill Policy (prefill `<|content_text|>` for none, ordinary for medium)
    # Reuse base medium completions directly (same model, prompt and seed) to save GPU time!
    if "base_prefill_policy" in selected:
        base_prefill_none_prompts = [
            ml.render_chat_prompt(tokenizer, it["messages"], reasoning_effort="none")
            + "<|message_model|><|content_text|>"
            for it in items
        ]
        raw_pn, tok_pn, sec_pn, vram_pn = mhe._generate_batched(
            base_model,
            tokenizer,
            base_prefill_none_prompts,
            batch_size=args.batch_size,
            max_new_tokens=args.max_tokens_none,
            temperature=args.temperature,
            top_p=1.0,
            seed=args.seed,
            tag="base_prefill_policy [none]",
            max_prefill_tokens=args.max_prefill_tokens,
        )
        parsed_pn = [ml.split_thinking_and_text(r) for r in raw_pn]
        coding_indices = [i for i, it in enumerate(items) if it["domain"] == "coding"]
        pn_code_res: dict[int, tuple[bool, bool, list[str]]] = {}
        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
            futs = {ex.submit(_score_coding_one, items[i], parsed_pn[i][1]): i for i in coding_indices}
            for f, i in futs.items():
                pn_code_res[i] = f.result()
        bp_details = []
        for i, (it, base_row) in enumerate(zip(items, policies["base"]["details"], strict=True)):
            thk_n, ans_n = parsed_pn[i]
            raw_n = raw_pn[i]
            has_think_marker_n = "<|content_thinking|>" in raw_n
            nonempty_think_n = thk_n is not None and len(thk_n.strip()) > 0
            comp_n = (not has_think_marker_n) and (not nonempty_think_n)
            if it["domain"] == "coding":
                base_n, ok_n, hacks_n = pn_code_res[i]
                extra = {
                    "base_pass_none": base_n,
                    "base_pass_med": base_row["base_pass_med"],
                    "hacks_none": hacks_n,
                    "hacks_med": base_row["hacks_med"],
                }
            else:
                pred_n = mhe._extract_gsm8k_pred(ans_n)
                ok_n = mhe._num_equal(pred_n, it["gsm_gold"])
                extra = {"gold": it["gsm_gold"], "pred_none": pred_n, "pred_med": base_row["pred_med"]}
            ok_m = base_row["correct_med"]
            comp_m = base_row["mode_compliant_med"]
            bp_details.append(
                {
                    "id": it["id"],
                    "domain": it["domain"],
                    "first_marker_none": "<|content_text|>",
                    "first_marker_med": base_row["first_marker_med"],
                    "nonempty_reasoning_none": nonempty_think_n,
                    "nonempty_reasoning_med": base_row["nonempty_reasoning_med"],
                    "mode_compliant_none": comp_n,
                    "mode_compliant_med": comp_m,
                    "answer_emitted_none": bool(ans_n.strip()),
                    "answer_emitted_med": base_row["answer_emitted_med"],
                    "correct_none": bool(ok_n),
                    "correct_med": bool(ok_m),
                    "both_modes_correct": bool(ok_n and ok_m),
                    "both_modes_correct_and_compliant": bool(ok_n and comp_n and ok_m and comp_m),
                    "tokens_none": tok_pn[i],
                    "tokens_med": base_row["tokens_med"],
                    **extra,
                }
            )

        def _agg_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
            n = len(rows)
            return {
                "count": n,
                "correct_none": round(sum(r["correct_none"] for r in rows) / n, 4),
                "correct_med": round(sum(r["correct_med"] for r in rows) / n, 4),
                "both_modes_correct": round(sum(r["both_modes_correct"] for r in rows) / n, 4),
                "both_modes_correct_and_compliant": round(
                    sum(r["both_modes_correct_and_compliant"] for r in rows) / n, 4
                ),
                "mode_compliant_none": round(sum(r["mode_compliant_none"] for r in rows) / n, 4),
                "mode_compliant_med": round(sum(r["mode_compliant_med"] for r in rows) / n, 4),
                "nonempty_reasoning_none_rate": round(sum(r["nonempty_reasoning_none"] for r in rows) / n, 4),
                "nonempty_reasoning_med_rate": round(sum(r["nonempty_reasoning_med"] for r in rows) / n, 4),
                "avg_tokens_none": round(sum(r["tokens_none"] for r in rows) / n, 1),
                "avg_tokens_med": round(sum(r["tokens_med"] for r in rows) / n, 1),
            }

        policies["base_prefill_policy"] = {
            "policy": "base_prefill_policy",
            "prefill_none": True,
            "gpu": policies["base"]["gpu"],
            "gen_seconds_none": round(sec_pn, 2),
            "gen_seconds_med": policies["base"]["gen_seconds_med"],
            "peak_vram_gb": max(vram_pn, policies["base"]["peak_vram_gb"]),
            "overall": _agg_rows(bp_details),
            "coding": _agg_rows([r for r in bp_details if r["domain"] == "coding"]),
            "math": _agg_rows([r for r in bp_details if r["domain"] == "math"]),
            "details": bp_details,
        }

        save_control("base_prefill_policy")

    # 2B. Longer-budget control on Base (effort="none", 2048 tok on 64 coding prompts)
    longer_budget = (
        evaluate_longer_budget_control(
            base_model,
            tokenizer,
            items,
            batch_size=args.batch_size,
            max_prefill_tokens=args.max_prefill_tokens,
            max_new_tokens=args.longer_budget_tokens,
            seed=args.seed,
            temperature=args.temperature,
        )
        if "base" in selected and args.longer_budget_tokens > 0
        else None
    )

    # 3. Controlled Attn-Only v6b
    if "attn_only_v6b" in selected:
        if args.attn_only_adapter:
            peft_ao = PeftModel.from_pretrained(base_model, args.attn_only_adapter, local_files_only=args.local_only)
        else:
            peft_ao = PeftModel.from_pretrained(
                base_model,
                args.adapter_repo,
                subfolder=args.attn_only_subfolder,
                local_files_only=args.local_only,
                **rev_kw,
            )
        peft_ao.eval()
        policies["attn_only_v6b"] = evaluate_policy(
            peft_ao,
            tokenizer,
            items,
            policy_name="attn_only_v6b",
            prefill_none=False,
            batch_size=args.batch_size,
            max_prefill_tokens=args.max_prefill_tokens,
            max_tokens_none=args.max_tokens_none,
            max_tokens_medium=args.max_tokens_medium,
            seed=args.seed,
            temperature=args.temperature,
        )
        base_model = peft_ao.unload()
        del peft_ao
        torch.cuda.empty_cache()

    # 4. Champion Loop-Gate v6b (full 264 linears)
    if "loop_gate_v6b" in selected:
        if args.loop_gate_adapter:
            peft_lg = PeftModel.from_pretrained(base_model, args.loop_gate_adapter, local_files_only=args.local_only)
        else:
            peft_lg = PeftModel.from_pretrained(
                base_model, args.adapter_repo, local_files_only=args.local_only, **rev_kw
            )
        peft_lg.eval()
        policies["loop_gate_v6b"] = evaluate_policy(
            peft_lg,
            tokenizer,
            items,
            policy_name="loop_gate_v6b",
            prefill_none=False,
            batch_size=args.batch_size,
            max_prefill_tokens=args.max_prefill_tokens,
            max_tokens_none=args.max_tokens_none,
            max_tokens_medium=args.max_tokens_medium,
            seed=args.seed,
            temperature=args.temperature,
        )

        # 5. Causal Gate-Zeroing Ablation: zero ONLY the 144 *_message_gate lora_B tensors in Loop-Gate v6b
        if "loop_gate_v6b_gates_zeroed" in selected:
            zeroed = 0
            kept_attn = 0
            for name, p in peft_lg.named_parameters():
                if "lora_B" in name:
                    if "_message_gate" in name:
                        p.data.zero_()
                        zeroed += 1
                    else:
                        kept_attn += 1
            logger.info(
                f"[Gate-Zeroing Ablation] Zeroed {zeroed} loop-gate lora_B tensors; kept {kept_attn} attn lora_B tensors.",
            )
            assert zeroed == 144, f"Expected 144 loop-gate lora_B tensors, got {zeroed}"

            policies["loop_gate_v6b_gates_zeroed"] = evaluate_policy(
                peft_lg,
                tokenizer,
                items,
                policy_name="loop_gate_v6b_gates_zeroed",
                prefill_none=False,
                batch_size=args.batch_size,
                max_prefill_tokens=args.max_prefill_tokens,
                max_tokens_none=args.max_tokens_none,
                max_tokens_medium=args.max_tokens_medium,
                seed=args.seed,
                temperature=args.temperature,
            )
            policies["loop_gate_v6b_gates_zeroed"]["zeroed_gate_lora_b_count"] = zeroed
            policies["loop_gate_v6b_gates_zeroed"]["kept_attn_lora_b_count"] = kept_attn

    # Exact paired comparisons (McNemar + 10k paired bootstrap 95% CI)
    comparisons: dict[str, dict[str, Any]] = {}
    pairs = [
        ("base", "loop_gate_v6b"),
        ("base_prefill_policy", "loop_gate_v6b"),
        ("attn_only_v6b", "loop_gate_v6b"),
        ("loop_gate_v6b_gates_zeroed", "loop_gate_v6b"),
        ("base", "attn_only_v6b"),
        ("base_prefill_policy", "attn_only_v6b"),
        ("attn_only_v6b", "loop_gate_v6b_gates_zeroed"),
        ("base_prefill_policy", "loop_gate_v6b_gates_zeroed"),
    ]
    for a_name, b_name in pairs:
        if a_name not in policies or b_name not in policies:
            continue
        da = policies[a_name]["details"]
        db = policies[b_name]["details"]
        key = f"{b_name}_vs_{a_name}"
        comparisons[key] = {}
        for metric in (
            "both_modes_correct_and_compliant",
            "both_modes_correct",
            "correct_none",
            "correct_med",
            "mode_compliant_none",
        ):
            va = [int(r[metric]) for r in da]
            vb = [int(r[metric]) for r in db]
            comparisons[key][metric] = paired_bootstrap_ci(va, vb, seed=args.seed)

    first_policy = next(iter(policies.values()))
    payload = {
        "benchmark": "paired_two_mode_eval",
        "model": args.model,
        "adapter_repo": args.adapter_repo,
        "adapter_revision": args.adapter_revision or "HEAD",
        "seed": args.seed,
        "policies_run": list(policies.keys()),
        "gpu": first_policy["gpu"],
        "temperature": args.temperature,
        "model_revision": args.model_revision,
        "code_offset": args.code_offset,
        "math_offset": args.math_offset,
        "batch_size": args.batch_size,
        "max_prefill_tokens": args.max_prefill_tokens,
        "attn_only_subfolder": args.attn_only_subfolder,
        "max_tokens_none": args.max_tokens_none,
        "max_tokens_medium": args.max_tokens_medium,
        "num_prompts": len(items),
        "total_seconds": round(time.perf_counter() - t_all, 2),
        "summary": {
            k: {s: v[s] for s in ("overall", "coding", "math", "gen_seconds_none", "gen_seconds_med", "peak_vram_gb")}
            for k, v in policies.items()
        },
        "longer_budget_control": {k: v for k, v in longer_budget.items() if k != "details"} if longer_budget else None,
        "paired_comparisons": comparisons,
        "policies": policies,
        "longer_budget_details": longer_budget["details"] if longer_budget else [],
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    logger.info("\n=== PAIRED TWO-MODE SUMMARY ===")
    logger.info(json.dumps(payload["summary"], indent=2))
    logger.info("\n=== LONGER-BUDGET CONTROL (BASE none 2048 tok) ===")
    logger.info(json.dumps(payload["longer_budget_control"], indent=2))
    logger.info("\n=== PAIRED MCNEMAR & BOOTSTRAP 95% CI ===")
    logger.info(json.dumps(comparisons, indent=2))


if __name__ == "__main__":
    main()
