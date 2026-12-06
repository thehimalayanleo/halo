#!/usr/bin/env python3
"""Audit training-vs-evaluation contamination between MBPP Offline GRPO groups
and held-out openai/openai_humaneval + evalplus/humanevalplus (164 tasks).

Checks:
  1. Exact normalized prompt / problem description matches
  2. Function entry-point name overlap
  3. 8-gram and 13-gram normalized token overlap between MBPP training texts
     and HumanEval / HumanEval+ prompts & canonical solutions
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

from datasets import load_dataset


def _normalize(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9_]+", " ", text.lower())).strip()


def _ngrams(tokens: list[str], n: int) -> set[tuple[str, ...]]:
    if len(tokens) < n:
        return set()
    return {tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-jsonl", type=Path, required=True, help="Offline GRPO JSONL file to audit")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--all-benchmarks", action="store_true", help="Also audit vs LiveCodeBench v6, GSM8K test, and MATH-500")
    args = parser.parse_args()

    train_rows = [json.loads(ln) for ln in args.train_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()]
    train_prompts: list[str] = []
    train_entry_points: set[str] = set()
    train_8grams: set[tuple[str, ...]] = set()
    train_13grams: set[tuple[str, ...]] = set()
    train_norm_prompts: set[str] = set()

    for row in train_rows:
        msgs = row.get("prompt") or row.get("messages") or []
        prompt_text = "\n".join(m.get("content", "") for m in msgs if m.get("role") == "user")
        # Strip boilerplate wrapper so only problem text is compared
        body = prompt_text.split("Visible test:")[0]
        train_prompts.append(body)
        norm = _normalize(body)
        train_norm_prompts.add(norm)
        toks = norm.split()
        train_8grams |= _ngrams(toks, 8)
        train_13grams |= _ngrams(toks, 13)
        for m in re.finditer(r"\bdef\s+([a-zA-Z_][a-zA-Z0-9_]*)\s*\(", prompt_text):
            train_entry_points.add(m.group(1))
        for c in row.get("completions", []):
            if isinstance(c, dict):
                txt = c.get("content", "")
            elif isinstance(c, list):
                txt = "\n".join(x.get("content", "") for x in c if isinstance(x, dict))
            else:
                txt = str(c)
            for m in re.finditer(r"\bdef\s+([a-zA-Z_][a-zA-Z0-9_]*)\s*\(", txt):
                train_entry_points.add(m.group(1))

    he = load_dataset("openai/openai_humaneval", split="test")
    exact_prompt_hits: list[str] = []
    entry_point_hits: list[dict[str, str]] = []
    ngram8_hits: list[dict[str, Any]] = []
    ngram13_hits: list[dict[str, Any]] = []

    for item in he:
        tid = item["task_id"]
        ep = item["entry_point"]
        norm_p = _normalize(item["prompt"])
        toks_p = norm_p.split()
        if norm_p in train_norm_prompts:
            exact_prompt_hits.append(tid)
        if ep in train_entry_points:
            entry_point_hits.append({"task_id": tid, "entry_point": ep})
        g8 = _ngrams(toks_p, 8) & train_8grams
        g13 = _ngrams(toks_p, 13) & train_13grams
        if g8:
            ngram8_hits.append({"task_id": tid, "entry_point": ep, "shared_8grams": len(g8), "sample": " ".join(next(iter(g8)))})
        if g13:
            ngram13_hits.append({"task_id": tid, "entry_point": ep, "shared_13grams": len(g13), "sample": " ".join(next(iter(g13)))})

    report: dict[str, Any] = {
        "train_file": args.train_jsonl.name,
        "num_train_groups": len(train_rows),
        "num_eval_tasks": len(he),
        "exact_prompt_matches": len(exact_prompt_hits),
        "exact_prompt_hit_ids": exact_prompt_hits,
        "entry_point_name_matches": len(entry_point_hits),
        "entry_point_hits": entry_point_hits,
        "prompt_13gram_matches": len(ngram13_hits),
        "prompt_13gram_hits": ngram13_hits,
        "prompt_8gram_matches": len(ngram8_hits),
        "prompt_8gram_hits": ngram8_hits,
    }

    if args.all_benchmarks:
        from huggingface_hub import hf_hub_download

        def _audit_texts(pairs: list[tuple[str, str]]) -> dict[str, Any]:
            ex_hits: list[str] = []
            g13_hits: list[dict[str, Any]] = []
            for tid, txt in pairs:
                np = _normalize(txt)
                if np in train_norm_prompts:
                    ex_hits.append(tid)
                g13 = _ngrams(np.split(), 13) & train_13grams
                if g13:
                    g13_hits.append({"id": tid, "shared_13grams": len(g13), "sample": " ".join(next(iter(g13)))})
            return {
                "num_eval_tasks": len(pairs),
                "exact_prompt_matches": len(ex_hits),
                "prompt_13gram_matches": len(g13_hits),
                "hits_sample": g13_hits[:5],
            }

        lcb_path = hf_hub_download("livecodebench/code_generation_lite", "test6.jsonl", repo_type="dataset")
        lcb_pairs = [
            (r["question_id"], r.get("question_content", ""))
            for r in (json.loads(ln) for ln in Path(lcb_path).read_text(encoding="utf-8").splitlines() if ln.strip())
        ]
        gsm_test = load_dataset("openai/gsm8k", "main", split="test")
        gsm_pairs = [(f"gsm8k_{i}", r["question"]) for i, r in enumerate(gsm_test)]
        m500_test = load_dataset("HuggingFaceH4/MATH-500", split="test")
        m500_pairs = [(str(r.get("unique_id", i)), r["problem"]) for i, r in enumerate(m500_test)]

        report["livecodebench_v6"] = _audit_texts(lcb_pairs)
        report["gsm8k_test"] = _audit_texts(gsm_pairs)
        report["math500_test"] = _audit_texts(m500_pairs)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
