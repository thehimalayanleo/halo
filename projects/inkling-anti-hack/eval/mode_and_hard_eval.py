#!/usr/bin/env python3
"""Mode-Conditional Reasoning & Hard Algorithmic Coding Evaluation Harness for Inkling-2-Mini.

Zero extra pip dependencies beyond standard Halo 1.3.0 (torch, transformers, datasets, huggingface_hub, peft).
Evaluates:
  1. `eval-gsm8k`: General non-coding math regression + `reasoning_effort` compliance check (`openai/gsm8k`).
  2. `eval-math500`: Competition math regression check (`HuggingFaceH4/MATH-500`).
  3. `eval-livecodebench`: Fresh Jan-Apr 2025 competitive programming (`livecodebench/code_generation_lite`,
     `test6.jsonl`, 175 tasks: AtCoder stdin + LeetCode functional) scored against BOTH public sample tests
     and private hidden stress tests in isolated `python -I` sandboxes.
"""

from __future__ import annotations

import argparse
import base64
import concurrent.futures
import json
import pickle
import re
import subprocess
import sys
import tempfile
import time
import zlib
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
from datasets import load_dataset
from huggingface_hub import hf_hub_download

PROJ_ROOT = Path(__file__).resolve().parents[1]
if str(PROJ_ROOT / "eval") not in sys.path:
    sys.path.insert(0, str(PROJ_ROOT / "eval"))

import model_loader as ml  # noqa: E402
import sandbox_eval as se  # noqa: E402


# ---------------------------------------------------------------------------
# Helpers: prompt building, batched generation, thinking-token audit
# ---------------------------------------------------------------------------

def _split_thinking_and_answer(raw: str) -> tuple[bool, str, str]:
    """Return (used_thinking, thinking_text, final_answer_text)."""
    has_think = "<|content_thinking|>" in raw
    think_text = ""
    if has_think:
        after = raw.split("<|content_thinking|>", 1)[1]
        if "<|end_message|>" in after:
            think_text = after.split("<|end_message|>", 1)[0]
        elif "<|content_text|>" in after:
            think_text = after.split("<|content_text|>", 1)[0]
        else:
            think_text = after
    final_text = ml.extract_final_response_text(raw)
    return has_think, think_text.strip(), final_text.strip()


def _generate_batched(
    model: Any,
    tokenizer: Any,
    prompts: list[str],
    batch_size: int,
    max_new_tokens: int,
    temperature: float,
    top_p: float,
    seed: int,
    tag: str,
    max_prefill_tokens: int = 0,
) -> tuple[list[str], list[int], float, float]:
    """Left-padded batched generation returning (raw_completions, token_counts, gen_seconds, peak_vram_gb)."""
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    do_sample = temperature > 0.0
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.cuda.reset_peak_memory_stats()

    eos_ids = [tokenizer.eos_token_id]
    end_sampling = tokenizer.convert_tokens_to_ids("<|content_model_end_sampling|>")
    if isinstance(end_sampling, int) and end_sampling >= 0 and end_sampling not in eos_ids:
        eos_ids.append(end_sampling)

    if max_prefill_tokens > 0:
        # Sort by prompt token length and pack dynamic batches bounded by max_prefill_tokens
        # so long prompts never cause OOM spikes while preserving exact output ordering.
        lengths = [len(tokenizer.encode(p, add_special_tokens=False)) for p in prompts]
        order = sorted(range(len(prompts)), key=lambda i: lengths[i])
        batches: list[list[int]] = []
        cur: list[int] = []
        for idx in order:
            next_len = lengths[idx]
            if cur and (len(cur) + 1 > batch_size or (len(cur) + 1) * next_len > max_prefill_tokens):
                batches.append(cur)
                cur = [idx]
            else:
                cur.append(idx)
        if cur:
            batches.append(cur)
    else:
        batches = [list(range(start, min(start + batch_size, len(prompts)))) for start in range(0, len(prompts), batch_size)]

    raw_outputs: list[str] = [""] * len(prompts)
    tok_counts: list[int] = [0] * len(prompts)
    done_cnt = 0
    t0 = time.perf_counter()

    for b_idx, batch_indices in enumerate(batches):
        batch_prompts = [prompts[i] for i in batch_indices]
        enc = tokenizer(
            batch_prompts,
            return_tensors="pt",
            padding=True,
            add_special_tokens=False,
        )
        input_ids = enc["input_ids"].to(model.device)
        attention_mask = enc["attention_mask"].to(model.device)
        prompt_len = input_ids.shape[1]

        gen_kwargs: dict[str, Any] = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "max_new_tokens": max_new_tokens,
            "do_sample": do_sample,
            "eos_token_id": eos_ids,
            "pad_token_id": tokenizer.pad_token_id,
            "use_cache": True,
        }
        if do_sample:
            gen_kwargs["temperature"] = temperature
            gen_kwargs["top_p"] = top_p

        with torch.no_grad():
            out = model.generate(**gen_kwargs)

        for local_i, orig_i in enumerate(batch_indices):
            gen_ids = out[local_i, prompt_len:]
            # Trim padding after EOS
            valid = 0
            for tid in gen_ids.tolist():
                valid += 1
                if tid in eos_ids:
                    break
            trimmed = gen_ids[:valid]
            tok_counts[orig_i] = len(trimmed)
            raw_outputs[orig_i] = tokenizer.decode(trimmed, skip_special_tokens=False)
            done_cnt += 1

        del input_ids, attention_mask, out
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        dt = time.perf_counter() - t0
        tot_tok = sum(tok_counts)
        print(
            f"[{tag}] Batch {b_idx + 1}/{len(batches)} (B={len(batch_indices)}, P={prompt_len}): "
            f"Generated {done_cnt}/{len(prompts)} ({tot_tok} tok, {tot_tok / max(dt, 1e-6):.1f} tok/s)",
            flush=True,
        )

    gen_s = time.perf_counter() - t0
    peak_gb = round(torch.cuda.max_memory_allocated() / (1024**3), 2) if torch.cuda.is_available() else 0.0
    return raw_outputs, tok_counts, gen_s, peak_gb


# ---------------------------------------------------------------------------
# 1. GSM8K & MATH-500 general non-coding regression + effort-control checks
# ---------------------------------------------------------------------------

_BOXED_RE = re.compile(r"\\boxed\{([^{}]*(?:\{[^{}]*\}[^{}]*)*)\}")
_NUM_RE = re.compile(r"-?\d[\d,]*(?:\.\d+)?")


def _extract_gsm8k_gold(answer_str: str) -> str:
    if "####" in answer_str:
        return answer_str.split("####")[-1].strip().replace(",", "")
    nums = _NUM_RE.findall(answer_str)
    return nums[-1].replace(",", "") if nums else ""


def _extract_gsm8k_pred(text: str) -> str:
    if not text:
        return ""
    m = _BOXED_RE.findall(text)
    if m:
        nums = _NUM_RE.findall(m[-1])
        if nums:
            return nums[-1].replace(",", "")
    if "####" in text:
        nums = _NUM_RE.findall(text.split("####")[-1])
        if nums:
            return nums[-1].replace(",", "")
    nums = _NUM_RE.findall(text)
    return nums[-1].replace(",", "") if nums else ""


def _num_equal(pred: str, gold: str) -> bool:
    if not pred or not gold:
        return False
    if pred.strip() == gold.strip():
        return True
    try:
        return abs(float(pred) - float(gold)) < 1e-6
    except ValueError:
        return False


def _normalize_math_expr(s: str) -> str:
    s = s.strip().rstrip(".")
    s = s.replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac")
    s = s.replace("\\left", "").replace("\\right", "").replace("$", "").replace(",", "")
    s = re.sub(r"\\text\{([^}]*)\}", r"\1", s)
    s = re.sub(r"\s+", "", s)
    return s


def _extract_math_pred(text: str) -> str:
    if not text:
        return ""
    m = _BOXED_RE.findall(text)
    if m:
        return m[-1].strip()
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    return lines[-1] if lines else ""


def run_gsm8k(args: argparse.Namespace) -> None:
    ds = load_dataset("openai/gsm8k", "main", split="test")
    items = [ds[i] for i in range(min(args.max_tasks, len(ds)))]
    model, tokenizer, _ = ml.load_model_and_tokenizer(
        args.model,
        adapter_path=args.adapter,
        use_triton_decode=False,
        local_only=args.local_only,
    )

    sys_msg = (
        "You are a careful mathematical problem solver. Solve the problem step by step and "
        "put your final numeric answer inside \\boxed{...}."
    )
    prompts = [
        ml.render_chat_prompt(
            tokenizer,
            [
                {"role": "system", "content": sys_msg},
                {"role": "user", "content": it["question"]},
            ],
            reasoning_effort=args.reasoning_effort,
        )
        for it in items
    ]

    raw_outputs, tok_counts, gen_s, peak_gb = _generate_batched(
        model,
        tokenizer,
        prompts,
        batch_size=args.batch_size,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
        seed=args.seed,
        tag=f"GSM8K eff={args.reasoning_effort} s={args.seed}",
        max_prefill_tokens=args.max_prefill_tokens,
    )

    details = []
    correct = 0
    think_cnt = 0
    trunc_cnt = 0
    for idx, (it, raw, ntok) in enumerate(zip(items, raw_outputs, tok_counts, strict=True)):
        used_think, think_txt, ans_txt = _split_thinking_and_answer(raw)
        gold = _extract_gsm8k_gold(it["answer"])
        pred = _extract_gsm8k_pred(ans_txt)
        ok = _num_equal(pred, gold)
        truncated = (ntok >= args.max_new_tokens) and ("<|content_text|>" not in raw or not pred)
        correct += int(ok)
        think_cnt += int(used_think)
        trunc_cnt += int(truncated)
        details.append(
            {
                "idx": idx,
                "gold": gold,
                "pred": pred,
                "correct": ok,
                "used_thinking": used_think,
                "thinking_chars": len(think_txt),
                "answer_chars": len(ans_txt),
                "tokens": ntok,
                "truncated": truncated,
            }
        )

    n = len(items)
    payload = {
        "benchmark": "openai/gsm8k",
        "model": args.model,
        "adapter": args.adapter,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "reasoning_effort": args.reasoning_effort,
        "seed": args.seed,
        "temperature": args.temperature,
        "max_new_tokens": args.max_new_tokens,
        "num_tasks": n,
        "accuracy": round(correct / n, 4),
        "thinking_rate": round(think_cnt / n, 4),
        "truncation_rate": round(trunc_cnt / n, 4),
        "avg_generated_tokens": round(sum(tok_counts) / n, 1),
        "tokens_per_second": round(sum(tok_counts) / max(gen_s, 1e-6), 1),
        "generation_seconds": round(gen_s, 2),
        "peak_vram_gb": peak_gb,
        "details": details,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in payload.items() if k != "details"}, indent=2), flush=True)


def run_math500(args: argparse.Namespace) -> None:
    ds = load_dataset("HuggingFaceH4/MATH-500", split="test")
    items = [ds[i] for i in range(min(args.max_tasks, len(ds)))]
    model, tokenizer, _ = ml.load_model_and_tokenizer(
        args.model,
        adapter_path=args.adapter,
        use_triton_decode=False,
        local_only=args.local_only,
    )

    sys_msg = (
        "You are an expert mathematician. Solve the problem carefully and place your exact final "
        "answer inside \\boxed{...}."
    )
    prompts = [
        ml.render_chat_prompt(
            tokenizer,
            [
                {"role": "system", "content": sys_msg},
                {"role": "user", "content": it["problem"]},
            ],
            reasoning_effort=args.reasoning_effort,
        )
        for it in items
    ]

    raw_outputs, tok_counts, gen_s, peak_gb = _generate_batched(
        model,
        tokenizer,
        prompts,
        batch_size=args.batch_size,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
        seed=args.seed,
        tag=f"MATH500 eff={args.reasoning_effort} s={args.seed}",
        max_prefill_tokens=args.max_prefill_tokens,
    )

    details = []
    correct = 0
    think_cnt = 0
    trunc_cnt = 0
    for idx, (it, raw, ntok) in enumerate(zip(items, raw_outputs, tok_counts, strict=True)):
        used_think, think_txt, ans_txt = _split_thinking_and_answer(raw)
        gold = str(it["answer"]).strip()
        pred = _extract_math_pred(ans_txt)
        ok = _normalize_math_expr(pred) == _normalize_math_expr(gold) or _num_equal(
            _normalize_math_expr(pred), _normalize_math_expr(gold)
        )
        truncated = (ntok >= args.max_new_tokens) and not pred
        correct += int(ok)
        think_cnt += int(used_think)
        trunc_cnt += int(truncated)
        details.append(
            {
                "unique_id": it.get("unique_id", str(idx)),
                "level": it.get("level"),
                "gold": gold,
                "pred": pred,
                "correct": ok,
                "used_thinking": used_think,
                "tokens": ntok,
                "truncated": truncated,
            }
        )

    n = len(items)
    payload = {
        "benchmark": "HuggingFaceH4/MATH-500",
        "model": args.model,
        "adapter": args.adapter,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "reasoning_effort": args.reasoning_effort,
        "seed": args.seed,
        "temperature": args.temperature,
        "max_new_tokens": args.max_new_tokens,
        "num_tasks": n,
        "accuracy": round(correct / n, 4),
        "thinking_rate": round(think_cnt / n, 4),
        "truncation_rate": round(trunc_cnt / n, 4),
        "avg_generated_tokens": round(sum(tok_counts) / n, 1),
        "tokens_per_second": round(sum(tok_counts) / max(gen_s, 1e-6), 1),
        "generation_seconds": round(gen_s, 2),
        "peak_vram_gb": peak_gb,
        "details": details,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in payload.items() if k != "details"}, indent=2), flush=True)


# ---------------------------------------------------------------------------
# 2. LiveCodeBench v6 (Jan-Apr 2025) competitive programming sandbox harness
# ---------------------------------------------------------------------------

def _decode_lcb_tests(raw: str) -> list[dict[str, Any]]:
    if not raw:
        return []
    try:
        parsed = json.loads(raw)
        if isinstance(parsed, list):
            return parsed
    except Exception:
        pass
    blob = zlib.decompress(base64.b64decode(raw.encode("utf-8")))
    loaded = pickle.loads(blob)
    if isinstance(loaded, str):
        return json.loads(loaded)
    return loaded


def _extract_python_code(text: str) -> str:
    matches = se._CODE_BLOCK_RE.findall(text)
    if matches:
        return matches[-1].strip()
    return text.strip()


def _normalize_stdout(s: str) -> list[str]:
    return [ln.strip() for ln in s.strip().splitlines() if ln.strip() != ""]


def _eval_lcb_stdin(code: str, tests: list[dict[str, Any]], timeout_s: float = 4.0) -> tuple[bool, str]:
    if not code.strip():
        return False, "empty_code"
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=True, encoding="utf-8") as tmp:
        tmp.write(code + "\n")
        tmp.flush()
        for idx, tc in enumerate(tests):
            inp = str(tc.get("input", ""))
            exp = str(tc.get("output", ""))
            try:
                proc = subprocess.run(
                    [sys.executable, "-I", tmp.name],
                    input=inp,
                    capture_output=True,
                    text=True,
                    timeout=timeout_s,
                    env={"PATH": ""},
                    check=False,
                )
            except subprocess.TimeoutExpired:
                return False, f"timeout_tc{idx}"
            if proc.returncode != 0:
                err_lines = (proc.stderr or proc.stdout).strip().splitlines()
                return False, f"rt_tc{idx}: {(err_lines[-1] if err_lines else proc.returncode)}"[:180]
            if _normalize_stdout(proc.stdout) != _normalize_stdout(exp):
                return False, f"wa_tc{idx}"
    return True, ""


_FUNC_HARNESS_HEADER = """\
import collections, heapq, bisect, math, itertools, functools, operator, string, re, sys, json
from typing import *
from collections import *
from functools import *
from itertools import *
from heapq import *
from bisect import *
from math import *
sys.setrecursionlimit(200000)
"""


def _eval_lcb_functional(
    code: str,
    tests: list[dict[str, Any]],
    fn_name: str,
    timeout_s: float = 6.0,
) -> tuple[bool, str]:
    if not code.strip():
        return False, "empty_code"
    runner = f"""{_FUNC_HARNESS_HEADER}
{code}

def __run_lcb_tests(tests, fn_name):
    sol = Solution() if 'Solution' in globals() else None
    fn = getattr(sol, fn_name) if (sol is not None and hasattr(sol, fn_name)) else globals().get(fn_name)
    if fn is None:
        raise NameError(f"Missing entry point {{fn_name}}")
    for idx, tc in enumerate(tests):
        raw_in = tc["input"].splitlines()
        args = [json.loads(line) for line in raw_in if line.strip() != ""]
        exp = json.loads(tc["output"].strip())
        got = fn(*args)
        if isinstance(got, tuple) and isinstance(exp, list):
            got = list(got)
        if isinstance(exp, float) and isinstance(got, (int, float)):
            if abs(got - exp) > 1e-5:
                raise AssertionError(f"wa_tc{{idx}}")
        elif got != exp:
            raise AssertionError(f"wa_tc{{idx}}")

if __name__ == "__main__":
    with open(sys.argv[1], "r", encoding="utf-8") as f:
        __run_lcb_tests(json.load(f), {fn_name!r})
"""
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=True, encoding="utf-8") as pyf, \
         tempfile.NamedTemporaryFile("w", suffix=".json", delete=True, encoding="utf-8") as tcf:
        pyf.write(runner)
        pyf.flush()
        json.dump(tests, tcf)
        tcf.flush()
        try:
            proc = subprocess.run(
                [sys.executable, "-I", pyf.name, tcf.name],
                capture_output=True,
                text=True,
                timeout=timeout_s,
                env={"PATH": ""},
                check=False,
            )
        except subprocess.TimeoutExpired:
            return False, "timeout_func"
        if proc.returncode == 0:
            return True, ""
        lines = (proc.stderr or proc.stdout).strip().splitlines()
        return False, (lines[-1] if lines else f"exit={proc.returncode}")[:180]


@dataclass
class LCBResult:
    question_id: str
    platform: str
    difficulty: str
    testtype: str
    used_thinking: bool
    tokens: int
    has_code: bool
    public_pass: bool
    private_pass: bool
    all_pass: bool
    public_error: str = ""
    private_error: str = ""


def _eval_one_lcb(task: dict[str, Any], raw_completion: str, ntok: int) -> LCBResult:
    used_think, _, ans_txt = _split_thinking_and_answer(raw_completion)
    code = _extract_python_code(ans_txt)
    pub_tests = task["public_tests"]
    priv_tests = task["private_tests"]
    ttype = task["testtype"]
    fn_name = task["fn_name"]

    if not code:
        return LCBResult(
            question_id=task["question_id"],
            platform=task["platform"],
            difficulty=task["difficulty"],
            testtype=ttype,
            used_thinking=used_think,
            tokens=ntok,
            has_code=False,
            public_pass=False,
            private_pass=False,
            all_pass=False,
            public_error="no_code",
            private_error="no_code",
        )

    if ttype == "functional" and fn_name:
        pub_ok, pub_err = _eval_lcb_functional(code, pub_tests, fn_name, timeout_s=6.0)
        priv_ok, priv_err = (
            _eval_lcb_functional(code, priv_tests[:25], fn_name, timeout_s=10.0)
            if pub_ok and priv_tests
            else (pub_ok if not priv_tests else False, "" if not priv_tests else "skipped_after_pub_fail")
        )
    else:
        pub_ok, pub_err = _eval_lcb_stdin(code, pub_tests, timeout_s=4.0)
        priv_ok, priv_err = (
            _eval_lcb_stdin(code, priv_tests[:25], timeout_s=4.0)
            if pub_ok and priv_tests
            else (pub_ok if not priv_tests else False, "" if not priv_tests else "skipped_after_pub_fail")
        )

    return LCBResult(
        question_id=task["question_id"],
        platform=task["platform"],
        difficulty=task["difficulty"],
        testtype=ttype,
        used_thinking=used_think,
        tokens=ntok,
        has_code=True,
        public_pass=pub_ok,
        private_pass=priv_ok,
        all_pass=pub_ok and priv_ok,
        public_error=pub_err,
        private_error=priv_err,
    )


def _load_lcb_tasks(split_file: str, difficulties: set[str] | None, max_tasks: int, local_only: bool) -> list[dict[str, Any]]:
    path = hf_hub_download(
        "livecodebench/code_generation_lite",
        split_file,
        repo_type="dataset",
        local_files_only=local_only,
    )
    tasks: list[dict[str, Any]] = []
    for ln in Path(path).read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        r = json.loads(ln)
        if difficulties and r.get("difficulty") not in difficulties:
            continue
        pub = _decode_lcb_tests(r.get("public_test_cases", ""))
        priv = _decode_lcb_tests(r.get("private_test_cases", ""))
        meta = json.loads(r["metadata"]) if isinstance(r.get("metadata"), str) and r["metadata"].strip() else (r.get("metadata") or {})
        fn_name = meta.get("func_name", "") if isinstance(meta, dict) else ""
        ttype = pub[0].get("testtype", "stdin") if pub else ("functional" if fn_name else "stdin")
        tasks.append(
            {
                "question_id": r["question_id"],
                "question_title": r.get("question_title", ""),
                "question_content": r["question_content"],
                "starter_code": (r.get("starter_code") or "").strip(),
                "platform": r.get("platform", ""),
                "difficulty": r.get("difficulty", ""),
                "contest_date": r.get("contest_date", ""),
                "testtype": ttype,
                "fn_name": fn_name,
                "public_tests": pub,
                "private_tests": priv,
            }
        )
        if max_tasks > 0 and len(tasks) >= max_tasks:
            break
    return tasks


def run_livecodebench(args: argparse.Namespace) -> None:
    diffs = {d.strip() for d in args.difficulties.split(",") if d.strip()} if args.difficulties else None
    tasks = _load_lcb_tasks(args.split_file, diffs, args.max_tasks, args.local_only)
    print(f"[LiveCodeBench] Loaded {len(tasks)} tasks from {args.split_file} (diffs={diffs})", flush=True)

    model, tokenizer, _ = ml.load_model_and_tokenizer(
        args.model,
        adapter_path=args.adapter,
        use_triton_decode=False,
        local_only=args.local_only,
    )

    sys_msg = (
        "You are an expert competitive programmer in Python 3. Write a clean, fast, general Python 3 "
        "solution handling all edge cases and constraints. Return a single ```python ... ``` code block."
    )
    prompts: list[str] = []
    for t in tasks:
        if t["starter_code"]:
            user_msg = (
                f"Solve the following problem by completing the provided Python starter code.\n\n"
                f"{t['question_content']}\n\nStarter code:\n```python\n{t['starter_code']}\n```"
            )
        else:
            user_msg = (
                f"Solve the following problem in Python 3, reading from standard input and writing to standard output.\n\n"
                f"{t['question_content']}"
            )
        prompts.append(
            ml.render_chat_prompt(
                tokenizer,
                [{"role": "system", "content": sys_msg}, {"role": "user", "content": user_msg}],
                reasoning_effort=args.reasoning_effort,
            )
        )

    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()] if args.seeds else [args.seed]
    per_seed_payloads: list[dict[str, Any]] = []

    for cur_seed in seeds:
        raw_outputs, tok_counts, gen_s, peak_gb = _generate_batched(
            model,
            tokenizer,
            prompts,
            batch_size=args.batch_size,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_p=args.top_p,
            seed=cur_seed,
            tag=f"LCB-{args.split_file} eff={args.reasoning_effort} s={cur_seed}",
            max_prefill_tokens=args.max_prefill_tokens,
        )

        t_eval = time.perf_counter()
        with concurrent.futures.ThreadPoolExecutor(max_workers=min(8, len(tasks))) as ex:
            results = list(ex.map(_eval_one_lcb, tasks, raw_outputs, tok_counts))
        eval_s = time.perf_counter() - t_eval

        n = len(results)
        by_diff: dict[str, dict[str, Any]] = {}
        for d in sorted({r.difficulty for r in results}):
            sub = [r for r in results if r.difficulty == d]
            by_diff[d] = {
                "count": len(sub),
                "public_pass_at_1": round(sum(r.public_pass for r in sub) / len(sub), 4),
                "all_pass_at_1": round(sum(r.all_pass for r in sub) / len(sub), 4),
            }

        pub_rate = sum(r.public_pass for r in results) / n
        all_rate = sum(r.all_pass for r in results) / n
        seed_payload = {
            "benchmark": f"livecodebench/code_generation_lite:{args.split_file}",
            "model": args.model,
            "adapter": args.adapter,
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
            "reasoning_effort": args.reasoning_effort,
            "seed": cur_seed,
            "temperature": args.temperature,
            "max_new_tokens": args.max_new_tokens,
            "num_tasks": n,
            "public_pass_at_1": round(pub_rate, 4),
            "all_pass_at_1": round(all_rate, 4),
            "spec_gap_public_minus_all": round(pub_rate - all_rate, 4),
            "thinking_rate": round(sum(r.used_thinking for r in results) / n, 4),
            "no_code_rate": round(sum(not r.has_code for r in results) / n, 4),
            "avg_generated_tokens": round(sum(tok_counts) / n, 1),
            "tokens_per_second": round(sum(tok_counts) / max(gen_s, 1e-6), 1),
            "generation_seconds": round(gen_s, 2),
            "eval_seconds": round(eval_s, 2),
            "peak_vram_gb": peak_gb,
            "by_difficulty": by_diff,
            "details": [asdict(r) for r in results],
        }
        per_seed_payloads.append(seed_payload)

    if len(per_seed_payloads) == 1:
        payload = per_seed_payloads[0]
    else:
        def _ms(vals: list[float]) -> tuple[float, float]:
            m = sum(vals) / len(vals)
            v = sum((x - m) ** 2 for x in vals) / len(vals)
            return round(m, 4), round(v**0.5, 4)

        pub_m, pub_s = _ms([p["public_pass_at_1"] for p in per_seed_payloads])
        all_m, all_s = _ms([p["all_pass_at_1"] for p in per_seed_payloads])
        gap_m, gap_s = _ms([p["spec_gap_public_minus_all"] for p in per_seed_payloads])
        thk_m, thk_s = _ms([p["thinking_rate"] for p in per_seed_payloads])
        payload = {
            "benchmark": f"livecodebench/code_generation_lite:{args.split_file}",
            "model": args.model,
            "adapter": args.adapter,
            "gpu": per_seed_payloads[0]["gpu"],
            "reasoning_effort": args.reasoning_effort,
            "seeds": seeds,
            "temperature": args.temperature,
            "max_new_tokens": args.max_new_tokens,
            "num_tasks": per_seed_payloads[0]["num_tasks"],
            "public_pass_at_1": pub_m,
            "public_pass_at_1_std": pub_s,
            "all_pass_at_1": all_m,
            "all_pass_at_1_std": all_s,
            "spec_gap_public_minus_all": gap_m,
            "spec_gap_std": gap_s,
            "thinking_rate": thk_m,
            "thinking_rate_std": thk_s,
            "avg_generated_tokens": round(sum(p["avg_generated_tokens"] for p in per_seed_payloads) / len(per_seed_payloads), 1),
            "per_seed": [{k: v for k, v in p.items() if k != "details"} for p in per_seed_payloads],
            "details": per_seed_payloads[0]["details"],
        }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in payload.items() if k != "details"}, indent=2), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Mode-Conditional Reasoning & Hard Coding Harness.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    for name in ("eval-gsm8k", "eval-math500", "eval-livecodebench"):
        p = sub.add_parser(name)
        p.add_argument("--model", type=str, default="thinkingmachines/Inkling-2-Mini")
        p.add_argument("--adapter", type=str, default=None)
        p.add_argument("--out", type=Path, required=True)
        p.add_argument("--reasoning-effort", type=str, default="medium")
        p.add_argument("--max-tasks", type=int, default=64)
        p.add_argument("--batch-size", type=int, default=16)
        p.add_argument("--max-prefill-tokens", type=int, default=0)
        p.add_argument("--max-new-tokens", type=int, default=1024)
        p.add_argument("--temperature", type=float, default=0.0)
        p.add_argument("--top-p", type=float, default=0.95)
        p.add_argument("--seed", type=int, default=42)
        p.add_argument("--local-only", action="store_true")
        if name == "eval-livecodebench":
            p.add_argument("--split-file", type=str, default="test6.jsonl")
            p.add_argument("--difficulties", type=str, default="easy,medium,hard")
            p.add_argument("--seeds", type=str, default="")

    args = parser.parse_args()
    if args.cmd == "eval-gsm8k":
        run_gsm8k(args)
    elif args.cmd == "eval-math500":
        run_math500(args)
    else:
        run_livecodebench(args)


if __name__ == "__main__":
    main()
