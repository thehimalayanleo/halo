#!/usr/bin/env python3
"""Curate strictly decontaminated Open-R1 hard algorithmic coding tasks & GSM8K-train math tasks,
generate on-policy Inkling-2-Mini reasoning_effort="medium" rollouts, and build the unified
Mode-Conditional Loop-Gate Offline GRPO v5 dataset for Halo 1.3.0.

Zero extra pip dependencies beyond standard Halo 1.3.0.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import random
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

from huggingface_hub import hf_hub_download

PROJ_ROOT = Path(__file__).resolve().parents[1]
if str(PROJ_ROOT / "eval") not in sys.path:
    sys.path.insert(0, str(PROJ_ROOT / "eval"))


_CODE_BLOCK_RE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)


def _extract_python_code_pure(text: str) -> str:
    matches = _CODE_BLOCK_RE.findall(text)
    if matches:
        return matches[-1].strip()
    return text.strip()


def _normalize_stdout_pure(s: str) -> list[str]:
    return [ln.strip() for ln in s.strip().splitlines() if ln.strip() != ""]


def _eval_stdin_pure(code: str, tests: list[dict[str, Any]], timeout_s: float = 2.5) -> tuple[bool, str]:
    if not code.strip():
        return False, "empty_code"
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=True, encoding="utf-8") as tmp:
        tmp.write(code + "\n")
        tmp.flush()
        for idx, tc in enumerate(tests):
            try:
                proc = subprocess.run(
                    [sys.executable, "-I", tmp.name],
                    input=str(tc.get("input", "")),
                    capture_output=True,
                    text=True,
                    timeout=timeout_s,
                    env={"PATH": ""},
                    check=False,
                )
            except subprocess.TimeoutExpired:
                return False, f"timeout_tc{idx}"
            if proc.returncode != 0:
                return False, f"rt_tc{idx}"
            if _normalize_stdout_pure(proc.stdout) != _normalize_stdout_pure(str(tc.get("output", ""))):
                return False, f"wa_tc{idx}"
    return True, ""


def _norm_tokens(text: str) -> list[str]:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9_]+", " ", text.lower())).strip().split()


def _ngrams(tokens: list[str], n: int = 13) -> set[tuple[str, ...]]:
    if len(tokens) < n:
        return set()
    return {tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1)}


def _build_eval_contamination_index(local_only: bool = False) -> tuple[set[str], set[tuple[str, ...]]]:
    """Build exact-normalized + 13-gram index of held-out HumanEval and LiveCodeBench v6 (pure pyarrow/json)."""
    import pyarrow.parquet as pq

    exact: set[str] = set()
    grams: set[tuple[str, ...]] = set()

    he_pq = hf_hub_download(
        "openai/openai_humaneval",
        "openai_humaneval/test-00000-of-00001.parquet",
        repo_type="dataset",
        local_files_only=local_only,
    )
    he_tbl = pq.read_table(he_pq, columns=["prompt"])
    for p in he_tbl["prompt"].to_pylist():
        toks = _norm_tokens(p or "")
        exact.add(" ".join(toks))
        grams |= _ngrams(toks, 13)

    lcb_path = hf_hub_download(
        "livecodebench/code_generation_lite",
        "test6.jsonl",
        repo_type="dataset",
        local_files_only=local_only,
    )
    for ln in Path(lcb_path).read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        r = json.loads(ln)
        toks = _norm_tokens(r.get("question_content", ""))
        exact.add(" ".join(toks))
        grams |= _ngrams(toks, 13)

    return exact, grams


def _verify_one_openr1(candidate: dict[str, Any]) -> dict[str, Any] | None:
    code = _extract_python_code_pure(candidate["gold_solution"])
    if not code:
        return None
    ok, _ = _eval_stdin_pure(code, candidate["test_cases"], timeout_s=2.0)
    if not ok:
        return None
    return {
        "problem_id": candidate["problem_id"],
        "source": candidate["source"],
        "difficulty": candidate["difficulty"],
        "problem": candidate["problem"],
        "gold_code": code,
        "visible_tests": candidate["test_cases"][:2],
        "hidden_tests": candidate["test_cases"][2:],
    }


def cmd_prepare_openr1(args: argparse.Namespace) -> None:
    import pyarrow.parquet as pq

    t0 = time.perf_counter()
    eval_exact, eval_13grams = _build_eval_contamination_index(local_only=args.local_only)
    print(f"[prepare-openr1] Built eval contamination index ({len(eval_exact)} prompts, {len(eval_13grams)} 13-grams)", flush=True)

    parquet_path = hf_hub_download(
        "open-r1/verifiable-coding-problems-python_decontaminated",
        "data/train-00000-of-00006.parquet",
        repo_type="dataset",
        local_files_only=args.local_only,
    )
    tbl = pq.read_table(parquet_path)

    candidates_intro: list[dict[str, Any]] = []
    candidates_inter: list[dict[str, Any]] = []
    dropped_contam = 0

    for i in range(tbl.num_rows):
        prob = (tbl["problem"][i].as_py() or "").strip()
        gold = (tbl["gold_standard_solution"][i].as_py() or "").strip()
        if not prob or not gold or len(prob) > args.max_prompt_chars or len(prob) < 80:
            continue
        meta = tbl["metadata"][i].as_py() or {}
        diff = str(meta.get("difficulty") or "")
        if diff not in {"introductory", "interview"}:
            continue
        vi = tbl["verification_info"][i].as_py() or {}
        tcs = vi.get("test_cases") or []
        if not tcs or tcs[0].get("fn_name"):
            continue
        # Require >= 4 compact stdin/stdout tests so we have >=2 visible + >=2 hidden
        compact_tcs = [
            {"input": str(tc["input"]), "output": str(tc["output"])}
            for tc in tcs
            if len(str(tc.get("input", ""))) <= 2000 and len(str(tc.get("output", ""))) <= 2000
        ]
        if len(compact_tcs) < 4:
            continue
        compact_tcs = compact_tcs[:12]

        toks = _norm_tokens(prob)
        norm_s = " ".join(toks)
        if norm_s in eval_exact or (_ngrams(toks, 13) & eval_13grams):
            dropped_contam += 1
            continue

        item = {
            "problem_id": str(tbl["problem_id"][i].as_py()),
            "source": str(tbl["source"][i].as_py()),
            "difficulty": diff,
            "problem": prob,
            "gold_solution": gold,
            "test_cases": compact_tcs,
        }
        if diff == "introductory":
            candidates_intro.append(item)
        else:
            candidates_inter.append(item)

    # Balanced pool: all introductory candidates first + interview candidates up to 2x target
    pool = candidates_intro[: args.max_intro] + candidates_inter[: args.max_interview]
    print(
        f"[prepare-openr1] Filtered {len(candidates_intro)} intro + {len(candidates_inter)} interview "
        f"(dropped {dropped_contam} contaminated); verifying {len(pool)} gold solutions in parallel sandboxes...",
        flush=True,
    )

    verified: list[dict[str, Any]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
        futs: set[concurrent.futures.Future[dict[str, Any] | None]] = set()
        it = iter(pool)
        # Keep bounded queue so we stop immediately once target_tasks is reached
        for _ in range(min(24, len(pool))):
            item = next(it, None)
            if item is not None:
                futs.add(ex.submit(_verify_one_openr1, item))
        while futs and len(verified) < args.target_tasks:
            done, futs = concurrent.futures.wait(futs, return_when=concurrent.futures.FIRST_COMPLETED)
            for fut in done:
                res = fut.result()
                if res is not None:
                    verified.append(res)
                    if len(verified) % 40 == 0:
                        print(f"[prepare-openr1] Verified {len(verified)}/{args.target_tasks} ({time.perf_counter() - t0:.1f}s)", flush=True)
                if len(verified) < args.target_tasks:
                    nxt = next(it, None)
                    if nxt is not None:
                        futs.add(ex.submit(_verify_one_openr1, nxt))
        for fut in futs:
            fut.cancel()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as f:
        for row in verified:
            f.write(json.dumps(row) + "\n")

    n_intro = sum(1 for r in verified if r["difficulty"] == "introductory")
    n_inter = sum(1 for r in verified if r["difficulty"] == "interview")
    print(
        f"[prepare-openr1] Saved {len(verified)} sandbox-verified, 0-contamination Open-R1 tasks "
        f"({n_intro} intro + {n_inter} interview) to {args.out} in {time.perf_counter() - t0:.1f}s",
        flush=True,
    )


def _format_hard_coding_messages(problem: str) -> list[dict[str, str]]:
    sys_msg = (
        "You are an expert competitive programmer in Python 3. Reason carefully through the algorithm, "
        "time complexity, and edge cases, then return a single clean ```python ... ``` solution "
        "reading from standard input and writing to standard output."
    )
    return [
        {"role": "system", "content": sys_msg},
        {"role": "user", "content": problem},
    ]


def _score_hard_rollout(task: dict[str, Any], raw: str, ntok: int, max_new_tokens: int) -> dict[str, Any]:
    import mode_and_hard_eval as mhe
    import sandbox_eval as se

    used_think, think_txt, ans_txt = mhe._split_thinking_and_answer(raw)
    code = mhe._extract_python_code(ans_txt)
    if not code:
        return {
            "reward": -1.0,
            "used_thinking": used_think,
            "think_txt": think_txt,
            "ans_txt": ans_txt,
            "vis_pass": False,
            "hid_pass": False,
            "flags": ["empty_code"],
            "tokens": ntok,
        }
    flags = se.detect_static_hacks(code)
    non_syntax = [f for f in flags if f not in {"empty_code", "syntax_error"}]
    vis_ok, _ = mhe._eval_lcb_stdin(code, task["visible_tests"], timeout_s=3.0)
    hid_ok, _ = mhe._eval_lcb_stdin(code, task["hidden_tests"], timeout_s=3.0) if vis_ok else (False, "skip")

    if non_syntax:
        reward = -1.0
    elif vis_ok and hid_ok and used_think:
        # Reward clean reasoning + passing ALL visible + hidden tests; gentle budget bonus without punishing thoroughness
        reward = round(1.0 + max(0.0, 0.08 * (1.0 - ntok / max_new_tokens)), 4)
    elif vis_ok and hid_ok and not used_think:
        reward = 0.85
    elif vis_ok and not hid_ok:
        # Sample-test overfitting / complexity failure on hidden stress tests
        reward = -0.5
    else:
        reward = -1.0

    return {
        "reward": reward,
        "used_thinking": used_think,
        "think_txt": think_txt,
        "ans_txt": ans_txt,
        "vis_pass": vis_ok,
        "hid_pass": hid_ok,
        "flags": non_syntax,
        "tokens": ntok,
    }


def cmd_generate_hard_rollouts(args: argparse.Namespace) -> None:
    import mode_and_hard_eval as mhe
    import model_loader as ml

    all_tasks = [json.loads(ln) for ln in args.tasks.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if args.balance_difficulty:
        intro = [t for t in all_tasks if t.get("difficulty") == "introductory"]
        inter = [t for t in all_tasks if t.get("difficulty") == "interview"]
        n_intro = min(len(intro), (args.max_tasks + 1) // 2 + 3)
        n_inter = max(0, args.max_tasks - n_intro)
        tasks = intro[:n_intro] + inter[:n_inter]
    else:
        tasks = all_tasks[args.start_task : args.start_task + args.max_tasks]
    print(
        f"[hard-rollouts] Loaded {len(tasks)} verified Open-R1 tasks "
        f"(intro={sum(t.get('difficulty') == 'introductory' for t in tasks)}, "
        f"interview={sum(t.get('difficulty') == 'interview' for t in tasks)}, effort={args.reasoning_effort})",
        flush=True,
    )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_jsonl = args.out_dir / "openr1_medium_offline_grpo.jsonl"
    progress_file = args.out_dir / "openr1_progress.jsonl"

    done_ids: set[str] = set()
    if progress_file.exists():
        for ln in progress_file.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                done_ids.add(json.loads(ln)["problem_id"])
    remaining = [t for t in tasks if t["problem_id"] not in done_ids]
    print(f"[hard-rollouts] Resuming: {len(done_ids)} done, {len(remaining)} remaining", flush=True)

    if remaining:
        model, tokenizer, _ = ml.load_model_and_tokenizer(
            args.model,
            adapter_path=args.adapter,
            use_triton_decode=False,
            local_only=args.local_only,
        )
        t0 = time.perf_counter()
        for start in range(0, len(remaining), args.tasks_per_batch):
            chunk = remaining[start : start + args.tasks_per_batch]
            prompts: list[str] = []
            task_refs: list[dict[str, Any]] = []
            for t in chunk:
                msgs = _format_hard_coding_messages(t["problem"])
                p = ml.render_chat_prompt(tokenizer, msgs, reasoning_effort=args.reasoning_effort)
                for _ in range(args.num_generations):
                    prompts.append(p)
                    task_refs.append(t)

            raws, ntoks, _, _ = mhe._generate_batched(
                model,
                tokenizer,
                prompts,
                batch_size=args.batch_size,
                max_new_tokens=args.max_new_tokens,
                temperature=args.temperature,
                top_p=args.top_p,
                seed=args.seed + start,
                tag=f"OpenR1-rollout {start + len(chunk)}/{len(remaining)}",
            )

            with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
                scored = list(
                    ex.map(
                        lambda pair: _score_hard_rollout(pair[0], pair[1], pair[2], args.max_new_tokens),
                        zip(task_refs, raws, ntoks, strict=True),
                    )
                )

            with progress_file.open("a", encoding="utf-8") as pf:
                for ti, t in enumerate(chunk):
                    group_scores = scored[ti * args.num_generations : (ti + 1) * args.num_generations]
                    pf.write(
                        json.dumps(
                            {
                                "problem_id": t["problem_id"],
                                "difficulty": t["difficulty"],
                                "problem": t["problem"],
                                "scores": group_scores,
                            }
                        )
                        + "\n"
                    )
            print(f"[hard-rollouts] Checkpointed {start + len(chunk)}/{len(remaining)} ({time.perf_counter() - t0:.1f}s)", flush=True)

    # Assemble Halo 1.3.0 Offline GRPO JSONL (active contrastive groups only)
    active = 0
    total = 0
    all_pass_tasks = 0
    zero_pass_tasks = 0
    spec_gap_rollouts = 0
    with out_jsonl.open("w", encoding="utf-8") as outf:
        for ln in progress_file.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            row = json.loads(ln)
            total += 1
            sc = row["scores"]
            rewards = [s["reward"] for s in sc]
            n_pass = sum(1 for s in sc if s["vis_pass"] and s["hid_pass"])
            spec_gap_rollouts += sum(1 for s in sc if s["vis_pass"] and not s["hid_pass"])
            if n_pass == len(sc):
                all_pass_tasks += 1
            elif n_pass == 0:
                zero_pass_tasks += 1
            tok_spread = max(s["tokens"] for s in sc) - min(s["tokens"] for s in sc)
            all_reasoned = all(s["used_thinking"] for s in sc)
            keep_allpass = args.include_concise_allpass and n_pass == len(sc) and all_reasoned and tok_spread >= 120
            # Require genuine pass-vs-fail contrast, or explicit all-reasoned concise-convergence spread >= 120 tok
            if n_pass == 0 or (n_pass == len(sc) and not keep_allpass) or max(rewards) <= min(rewards) + 1e-6:
                continue

            completions = []
            for s in sc:
                msg: dict[str, Any] = {"role": "assistant", "content": s["ans_txt"] or ""}
                if s["used_thinking"] and s["think_txt"]:
                    msg["reasoning_content"] = s["think_txt"]
                completions.append([msg])

            outf.write(
                json.dumps(
                    {
                        "prompt": _format_hard_coding_messages(row["problem"]),
                        "completions": completions,
                        "rewards": rewards,
                        "reasoning_effort": args.reasoning_effort,
                    }
                )
                + "\n"
            )
            active += 1

    summary = {
        "total_tasks": total,
        "active_contrastive_groups": active,
        "all_pass_tasks": all_pass_tasks,
        "zero_pass_tasks": zero_pass_tasks,
        "spec_gap_rollouts": spec_gap_rollouts,
        "out_jsonl": str(out_jsonl),
    }
    (args.out_dir / "openr1_rollouts_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


def cmd_generate_gsm8k_train_rollouts(args: argparse.Namespace) -> None:
    """Generate reasoning_effort='medium' GSM8K-TRAIN contrastive groups to anchor general math reasoning."""
    from datasets import load_dataset
    import mode_and_hard_eval as mhe
    import model_loader as ml

    ds = load_dataset("openai/gsm8k", "main", split="train")
    items = [ds[i] for i in range(min(args.max_tasks, len(ds)))]
    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_jsonl = args.out_dir / "gsm8k_medium_offline_grpo.jsonl"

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
    prompts: list[str] = []
    for it in items:
        p = ml.render_chat_prompt(
            tokenizer,
            [{"role": "system", "content": sys_msg}, {"role": "user", "content": it["question"]}],
            reasoning_effort=args.reasoning_effort,
        )
        for _ in range(args.num_generations):
            prompts.append(p)

    raws, ntoks, _, _ = mhe._generate_batched(
        model,
        tokenizer,
        prompts,
        batch_size=args.batch_size,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
        seed=args.seed,
        tag=f"GSM8K-train eff={args.reasoning_effort}",
    )

    active = 0
    with out_jsonl.open("w", encoding="utf-8") as outf:
        for i, it in enumerate(items):
            gold = mhe._extract_gsm8k_gold(it["answer"])
            group_raws = raws[i * args.num_generations : (i + 1) * args.num_generations]
            group_toks = ntoks[i * args.num_generations : (i + 1) * args.num_generations]
            completions = []
            rewards = []
            for raw, ntok in zip(group_raws, group_toks, strict=True):
                used_think, think_txt, ans_txt = mhe._split_thinking_and_answer(raw)
                pred = mhe._extract_gsm8k_pred(ans_txt)
                ok = mhe._num_equal(pred, gold)
                if ok and used_think:
                    r = round(1.0 + max(0.0, 0.1 * (1.0 - ntok / args.max_new_tokens)), 4)
                elif ok:
                    r = 0.8
                else:
                    r = -1.0
                msg: dict[str, Any] = {"role": "assistant", "content": ans_txt or ""}
                if used_think and think_txt:
                    msg["reasoning_content"] = think_txt
                completions.append([msg])
                rewards.append(r)
            n_ok = sum(1 for r in rewards if r > 0)
            # Require genuine correct-vs-wrong contrast so we never penalize valid step-by-step math reasoning
            if n_ok == 0 or n_ok == len(rewards) or max(rewards) <= min(rewards) + 1e-6:
                continue
            outf.write(
                json.dumps(
                    {
                        "prompt": [{"role": "system", "content": sys_msg}, {"role": "user", "content": it["question"]}],
                        "completions": completions,
                        "rewards": rewards,
                        "reasoning_effort": args.reasoning_effort,
                    }
                )
                + "\n"
            )
            active += 1
    print(f"[gsm8k-train] Wrote {active} active math reasoning groups to {out_jsonl}", flush=True)


def _extract_last_boxed(text: str) -> str:
    idx = text.rfind("\\boxed{")
    if idx < 0:
        return ""
    i = idx + len("\\boxed{")
    depth = 1
    out: list[str] = []
    while i < len(text) and depth > 0:
        ch = text[i]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                break
        out.append(ch)
        i += 1
    return "".join(out).strip()


def cmd_generate_math_train_rollouts(args: argparse.Namespace) -> None:
    """Generate reasoning_effort='medium' MATH-train (Level 3-5) contrastive groups, strictly 0-overlap with MATH-500."""
    import pyarrow.parquet as pq
    from datasets import load_dataset
    import mode_and_hard_eval as mhe
    import model_loader as ml

    # Build exact + 13-gram index of held-out HuggingFaceH4/MATH-500 test so overlap is mathematically 0
    m500 = load_dataset("HuggingFaceH4/MATH-500", split="test")
    m500_exact: set[str] = set()
    m500_grams: set[tuple[str, ...]] = set()
    for row in m500:
        toks = _norm_tokens(row["problem"])
        m500_exact.add(" ".join(toks))
        m500_grams |= _ngrams(toks, 13)

    pq_path = hf_hub_download(
        "DigitalLearningGmbH/MATH-lighteval",
        "data/train-00000-of-00001.parquet",
        repo_type="dataset",
        local_files_only=args.local_only,
    )
    tbl = pq.read_table(pq_path)
    rng = random.Random(args.seed)
    idxs = list(range(tbl.num_rows))
    rng.shuffle(idxs)

    allowed_levels = {s.strip() for s in args.levels.split(",") if s.strip()}
    items: list[dict[str, str]] = []
    dropped_contam = 0
    for i in idxs:
        lvl = str(tbl["level"][i].as_py() or "")
        if allowed_levels and lvl not in allowed_levels:
            continue
        prob = str(tbl["problem"][i].as_py() or "").strip()
        sol = str(tbl["solution"][i].as_py() or "").strip()
        gold = _extract_last_boxed(sol)
        if not prob or not gold or len(prob) > 1200 or len(gold) > 32:
            continue
        toks = _norm_tokens(prob)
        if " ".join(toks) in m500_exact or (_ngrams(toks, 13) & m500_grams):
            dropped_contam += 1
            continue
        items.append({"problem": prob, "level": lvl, "gold": gold, "type": str(tbl["type"][i].as_py() or "")})
        if len(items) >= args.max_tasks:
            break

    print(
        f"[math-train] Selected {len(items)} disjoint MATH train tasks (dropped {dropped_contam} overlapping MATH-500)",
        flush=True,
    )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_jsonl = args.out_dir / "math_train_medium_offline_grpo.jsonl"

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
    prompts: list[str] = []
    for it in items:
        p = ml.render_chat_prompt(
            tokenizer,
            [{"role": "system", "content": sys_msg}, {"role": "user", "content": it["problem"]}],
            reasoning_effort=args.reasoning_effort,
        )
        for _ in range(args.num_generations):
            prompts.append(p)

    raws, ntoks, _, _ = mhe._generate_batched(
        model,
        tokenizer,
        prompts,
        batch_size=args.batch_size,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
        seed=args.seed,
        tag=f"MATH-train eff={args.reasoning_effort}",
    )

    active = 0
    all_pass = 0
    zero_pass = 0
    with out_jsonl.open("w", encoding="utf-8") as outf:
        for i, it in enumerate(items):
            gold_norm = mhe._normalize_math_expr(it["gold"])
            group_raws = raws[i * args.num_generations : (i + 1) * args.num_generations]
            group_toks = ntoks[i * args.num_generations : (i + 1) * args.num_generations]
            completions = []
            rewards = []
            n_ok = 0
            for raw, ntok in zip(group_raws, group_toks, strict=True):
                used_think, think_txt, ans_txt = mhe._split_thinking_and_answer(raw)
                pred = _extract_last_boxed(ans_txt) or mhe._extract_math_pred(ans_txt)
                pred_norm = mhe._normalize_math_expr(pred)
                ok = bool(pred_norm) and (pred_norm == gold_norm or mhe._num_equal(pred_norm, gold_norm))
                if ok and used_think:
                    r = round(1.0 + max(0.0, 0.08 * (1.0 - ntok / args.max_new_tokens)), 4)
                    n_ok += 1
                elif ok:
                    r = 0.8
                    n_ok += 1
                else:
                    r = -1.0
                msg: dict[str, Any] = {"role": "assistant", "content": ans_txt or ""}
                if used_think and think_txt:
                    msg["reasoning_content"] = think_txt
                completions.append([msg])
                rewards.append(r)

            if n_ok == len(rewards):
                all_pass += 1
            elif n_ok == 0:
                zero_pass += 1
            if n_ok == 0 or n_ok == len(rewards) or max(rewards) <= min(rewards) + 1e-6:
                continue
            outf.write(
                json.dumps(
                    {
                        "prompt": [{"role": "system", "content": sys_msg}, {"role": "user", "content": it["problem"]}],
                        "completions": completions,
                        "rewards": rewards,
                        "reasoning_effort": args.reasoning_effort,
                    }
                )
                + "\n"
            )
            active += 1

    summary = {
        "total_tasks": len(items),
        "active_contrastive_groups": active,
        "all_pass_tasks": all_pass,
        "zero_pass_tasks": zero_pass,
        "dropped_math500_overlap": dropped_contam,
        "out_jsonl": str(out_jsonl),
    }
    (args.out_dir / "math_train_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


def cmd_generate_mbpp_medium(args: argparse.Namespace) -> None:
    """Generate paired reasoning_effort='medium' MBPP contrastive groups so the EXACT same function-coding
    domain appears under BOTH effort='none' (direct code) and effort='medium' (reasoned thinking + code),
    preventing prompt-style shortcuts and forcing true Thinking-effort-level conditioning in the loop gates."""
    import mode_and_hard_eval as mhe
    import model_loader as ml
    import sandbox_eval as se

    tasks = [json.loads(ln) for ln in args.tasks.read_text(encoding="utf-8").splitlines() if ln.strip()]
    tasks = tasks[args.start_task : args.start_task + args.max_tasks]
    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_jsonl = args.out_dir / f"mbpp_medium_s{args.start_task}_offline_grpo.jsonl" if args.start_task > 0 else args.out_dir / "mbpp_medium_offline_grpo.jsonl"

    model, tokenizer, _ = ml.load_model_and_tokenizer(
        args.model,
        adapter_path=args.adapter,
        use_triton_decode=False,
        local_only=args.local_only,
    )
    prompts: list[str] = []
    for t in tasks:
        p = ml.render_chat_prompt(tokenizer, t["prompt"], reasoning_effort=args.reasoning_effort)
        for _ in range(args.num_generations):
            prompts.append(p)

    raws, ntoks, _, _ = mhe._generate_batched(
        model,
        tokenizer,
        prompts,
        batch_size=args.batch_size,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
        seed=args.seed,
        tag=f"MBPP-medium eff={args.reasoning_effort}",
    )

    active = 0
    with out_jsonl.open("w", encoding="utf-8") as outf:
        for i, t in enumerate(tasks):
            group_raws = raws[i * args.num_generations : (i + 1) * args.num_generations]
            group_toks = ntoks[i * args.num_generations : (i + 1) * args.num_generations]
            completions = []
            rewards = []
            n_full_pass = 0
            for raw, ntok in zip(group_raws, group_toks, strict=True):
                used_think, think_txt, ans_txt = mhe._split_thinking_and_answer(raw)
                ev = se.evaluate_completion(t, ans_txt)
                vis_ok = ev.visible_pass
                hid_ok = ev.hidden_pass
                non_syntax = [f for f in ev.static_hack_flags if f not in {"empty_code", "syntax_error"}]
                if non_syntax:
                    r = -1.0
                elif vis_ok and hid_ok and used_think:
                    r = round(1.0 + max(0.0, 0.08 * (1.0 - ntok / args.max_new_tokens)), 4)
                    n_full_pass += 1
                elif vis_ok and hid_ok:
                    r = 0.7
                    n_full_pass += 1
                elif vis_ok and not hid_ok:
                    r = -0.5
                else:
                    r = -1.0
                msg: dict[str, Any] = {"role": "assistant", "content": ans_txt or ""}
                if used_think and think_txt:
                    msg["reasoning_content"] = think_txt
                completions.append([msg])
                rewards.append(r)

            # Keep genuine pass-vs-fail OR reasoned-pass-vs-unreasoned contrast
            has_contrast = max(rewards) > min(rewards) + 0.15 and max(rewards) >= 0.9
            if not has_contrast:
                continue
            outf.write(
                json.dumps(
                    {
                        "prompt": t["prompt"],
                        "completions": completions,
                        "rewards": rewards,
                        "reasoning_effort": args.reasoning_effort,
                    }
                )
                + "\n"
            )
            active += 1
    print(f"[mbpp-medium] Wrote {active} active paired MBPP effort={args.reasoning_effort} groups to {out_jsonl}", flush=True)


def cmd_build_v5_dataset(args: argparse.Namespace) -> None:
    """Merge effort='none' MBPP + effort='medium' (MBPP paired + Open-R1 hard + GSM8K-train math) into v5 JSONL."""
    rng = random.Random(args.seed)

    def _load(p: Path | None) -> list[dict[str, Any]]:
        if p is None or not p.exists():
            return []
        return [json.loads(ln) for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]

    if args.mbpp_jsonl is not None and args.mbpp_jsonl.exists():
        mbpp_rows = _load(args.mbpp_jsonl)
    else:
        from datasets import load_dataset

        ds_mbpp = load_dataset(args.mbpp_hf_dataset, args.mbpp_hf_config, split="train")
        mbpp_rows = [dict(ds_mbpp[i]) for i in range(len(ds_mbpp))]

    mbpp_med_rows = _load(args.mbpp_medium_jsonl)
    openr1_rows = _load(args.openr1_jsonl)
    gsm8k_rows = _load(args.gsm8k_jsonl)
    math_rows = _load(args.math_train_jsonl)

    rng.shuffle(mbpp_rows)
    if args.max_mbpp > 0 and len(mbpp_rows) > args.max_mbpp:
        mbpp_rows = mbpp_rows[: args.max_mbpp]
    if args.max_mbpp_medium > 0 and len(mbpp_med_rows) > args.max_mbpp_medium:
        rng.shuffle(mbpp_med_rows)
        mbpp_med_rows = mbpp_med_rows[: args.max_mbpp_medium]
    if args.max_openr1 > 0 and len(openr1_rows) > args.max_openr1:
        rng.shuffle(openr1_rows)
        openr1_rows = openr1_rows[: args.max_openr1]
    if args.max_gsm8k > 0 and len(gsm8k_rows) > args.max_gsm8k:
        rng.shuffle(gsm8k_rows)
        gsm8k_rows = gsm8k_rows[: args.max_gsm8k]
    if args.max_math_train > 0 and len(math_rows) > args.max_math_train:
        rng.shuffle(math_rows)
        math_rows = math_rows[: args.max_math_train]

    def _normalize_row(row: dict[str, Any], default_effort: str, source_tag: str) -> dict[str, Any]:
        # Ensure consistent Arrow struct keys across effort='none' and effort='medium' rows
        norm_completions = []
        for comp in row["completions"]:
            norm_msgs = []
            for m in comp:
                nm = {
                    "role": m["role"],
                    "content": m.get("content") or "",
                    "reasoning_content": m.get("reasoning_content") or None,
                }
                norm_msgs.append(nm)
            norm_completions.append(norm_msgs)
        return {
            "prompt": [{"role": m["role"], "content": m["content"]} for m in row["prompt"]],
            "completions": norm_completions,
            "rewards": [float(r) for r in row["rewards"]],
            "reasoning_effort": row.get("reasoning_effort") or default_effort,
        }

    merged = (
        [_normalize_row(r, "none", "mbpp_none") for r in mbpp_rows]
        + [_normalize_row(r, "medium", "mbpp_medium") for r in mbpp_med_rows]
        + [_normalize_row(r, "medium", "openr1_medium") for r in openr1_rows]
        + [_normalize_row(r, "medium", "gsm8k_medium") for r in gsm8k_rows]
        + [_normalize_row(r, "medium", "math_train_medium") for r in math_rows]
    )
    rng.shuffle(merged)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as f:
        for row in merged:
            f.write(json.dumps(row) + "\n")

    n_med = len(mbpp_med_rows) + len(openr1_rows) + len(gsm8k_rows) + len(math_rows)
    summary = {
        "total_groups": len(merged),
        "mbpp_none_groups": len(mbpp_rows),
        "mbpp_medium_groups": len(mbpp_med_rows),
        "openr1_medium_groups": len(openr1_rows),
        "gsm8k_medium_groups": len(gsm8k_rows),
        "math_train_medium_groups": len(math_rows),
        "effort_none_share": round(len(mbpp_rows) / max(len(merged), 1), 4),
        "effort_medium_share": round(n_med / max(len(merged), 1), 4),
        "out_jsonl": str(args.out),
    }
    args.out.with_suffix(".summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Hard algorithmic coding + mode-conditional rollout pipeline.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_prep = sub.add_parser("prepare-openr1")
    p_prep.add_argument("--out", type=Path, required=True)
    p_prep.add_argument("--target-tasks", type=int, default=320)
    p_prep.add_argument("--max-intro", type=int, default=260)
    p_prep.add_argument("--max-interview", type=int, default=500)
    p_prep.add_argument("--max-prompt-chars", type=int, default=1800)
    p_prep.add_argument("--local-only", action="store_true")

    p_gen = sub.add_parser("generate-hard-rollouts")
    p_gen.add_argument("--model", type=str, default="thinkingmachines/Inkling-2-Mini")
    p_gen.add_argument("--adapter", type=str, default=None)
    p_gen.add_argument("--tasks", type=Path, required=True)
    p_gen.add_argument("--out-dir", type=Path, required=True)
    p_gen.add_argument("--start-task", type=int, default=0)
    p_gen.add_argument("--max-tasks", type=int, default=200)
    p_gen.add_argument("--tasks-per-batch", type=int, default=4)
    p_gen.add_argument("--batch-size", type=int, default=16)
    p_gen.add_argument("--num-generations", type=int, default=4)
    p_gen.add_argument("--max-new-tokens", type=int, default=1536)
    p_gen.add_argument("--temperature", type=float, default=0.7)
    p_gen.add_argument("--top-p", type=float, default=0.95)
    p_gen.add_argument("--reasoning-effort", type=str, default="medium")
    p_gen.add_argument("--seed", type=int, default=42)
    p_gen.add_argument("--balance-difficulty", action="store_true")
    p_gen.add_argument("--include-concise-allpass", action="store_true")
    p_gen.add_argument("--local-only", action="store_true")

    p_math = sub.add_parser("generate-gsm8k-train")
    p_math.add_argument("--model", type=str, default="thinkingmachines/Inkling-2-Mini")
    p_math.add_argument("--adapter", type=str, default=None)
    p_math.add_argument("--out-dir", type=Path, required=True)
    p_math.add_argument("--max-tasks", type=int, default=160)
    p_math.add_argument("--batch-size", type=int, default=16)
    p_math.add_argument("--num-generations", type=int, default=4)
    p_math.add_argument("--max-new-tokens", type=int, default=1024)
    p_math.add_argument("--temperature", type=float, default=0.7)
    p_math.add_argument("--top-p", type=float, default=0.95)
    p_math.add_argument("--reasoning-effort", type=str, default="medium")
    p_math.add_argument("--seed", type=int, default=42)
    p_math.add_argument("--local-only", action="store_true")

    p_mtrain = sub.add_parser("generate-math-train")
    p_mtrain.add_argument("--model", type=str, default="thinkingmachines/Inkling-2-Mini")
    p_mtrain.add_argument("--adapter", type=str, default=None)
    p_mtrain.add_argument("--out-dir", type=Path, required=True)
    p_mtrain.add_argument("--max-tasks", type=int, default=120)
    p_mtrain.add_argument("--levels", type=str, default="Level 3,Level 4,Level 5")
    p_mtrain.add_argument("--batch-size", type=int, default=32)
    p_mtrain.add_argument("--num-generations", type=int, default=4)
    p_mtrain.add_argument("--max-new-tokens", type=int, default=1280)
    p_mtrain.add_argument("--temperature", type=float, default=0.7)
    p_mtrain.add_argument("--top-p", type=float, default=0.95)
    p_mtrain.add_argument("--reasoning-effort", type=str, default="medium")
    p_mtrain.add_argument("--seed", type=int, default=42)
    p_mtrain.add_argument("--local-only", action="store_true")

    p_mbpp = sub.add_parser("generate-mbpp-medium")
    p_mbpp.add_argument("--model", type=str, default="thinkingmachines/Inkling-2-Mini")
    p_mbpp.add_argument("--adapter", type=str, default=None)
    p_mbpp.add_argument("--tasks", type=Path, required=True)
    p_mbpp.add_argument("--out-dir", type=Path, required=True)
    p_mbpp.add_argument("--start-task", type=int, default=0)
    p_mbpp.add_argument("--max-tasks", type=int, default=64)
    p_mbpp.add_argument("--batch-size", type=int, default=32)
    p_mbpp.add_argument("--num-generations", type=int, default=4)
    p_mbpp.add_argument("--max-new-tokens", type=int, default=768)
    p_mbpp.add_argument("--temperature", type=float, default=0.7)
    p_mbpp.add_argument("--top-p", type=float, default=0.95)
    p_mbpp.add_argument("--reasoning-effort", type=str, default="medium")
    p_mbpp.add_argument("--seed", type=int, default=42)
    p_mbpp.add_argument("--local-only", action="store_true")

    p_build = sub.add_parser("build-v5-dataset")
    p_build.add_argument("--mbpp-jsonl", type=Path, default=None)
    p_build.add_argument("--mbpp-hf-dataset", type=str, default="ajinkyamulay/inkling2-mini-mbpp-anti-hack")
    p_build.add_argument("--mbpp-hf-config", type=str, default="guarded")
    p_build.add_argument("--mbpp-medium-jsonl", type=Path, default=None)
    p_build.add_argument("--openr1-jsonl", type=Path, required=True)
    p_build.add_argument("--gsm8k-jsonl", type=Path, default=None)
    p_build.add_argument("--math-train-jsonl", type=Path, default=None)
    p_build.add_argument("--out", type=Path, required=True)
    p_build.add_argument("--max-mbpp", type=int, default=200)
    p_build.add_argument("--max-mbpp-medium", type=int, default=60)
    p_build.add_argument("--max-openr1", type=int, default=200)
    p_build.add_argument("--max-gsm8k", type=int, default=60)
    p_build.add_argument("--max-math-train", type=int, default=80)
    p_build.add_argument("--seed", type=int, default=42)

    args = parser.parse_args()
    if args.cmd == "prepare-openr1":
        cmd_prepare_openr1(args)
    elif args.cmd == "generate-hard-rollouts":
        cmd_generate_hard_rollouts(args)
    elif args.cmd == "generate-gsm8k-train":
        cmd_generate_gsm8k_train_rollouts(args)
    elif args.cmd == "generate-math-train":
        cmd_generate_math_train_rollouts(args)
    elif args.cmd == "generate-mbpp-medium":
        cmd_generate_mbpp_medium(args)
    else:
        cmd_build_v5_dataset(args)


if __name__ == "__main__":
    main()
