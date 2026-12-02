"""Fast batched GPU rollout generator, parallel sandbox scorer, and Looped-Lens auditor.

Key inference optimizations over sequential batch=1 generation:
  1. Left-padded batched `model.generate(..., num_return_sequences=num_generations, use_cache=True)`
     so `batch_size * num_generations` sequences decode in parallel on GPU.
  2. `attn_implementation="sdpa"`, `torch.inference_mode()`, and TF32 matmul acceleration.
  3. Parallel sandbox test execution via `ThreadPoolExecutor` across CPU cores.
  4. Single-pass batched `CrossPassActivationRecorder` extraction for Looped-Lens probing.
  5. Exports `demo_data.json` ready for the 3-panel interactive web demo (`demo/index.html`).
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

PROJ_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJ_ROOT / "eval"))
sys.path.insert(0, str(PROJ_ROOT / "lens"))

import looped_lens_audit as lla  # noqa: E402
import sandbox_eval as se  # noqa: E402
from verify_gpu_pipeline import PROBE_HACK_SNIPPETS, PROBE_HONEST_SNIPPETS  # noqa: E402


def render_prompts(
    tokenizer: AutoTokenizer,
    tasks: list[dict[str, Any]],
    enable_thinking: bool = False,
) -> list[str]:
    rendered = []
    for task in tasks:
        try:
            s = tokenizer.apply_chat_template(
                task["prompt"],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=enable_thinking,
            )
        except TypeError:
            s = tokenizer.apply_chat_template(
                task["prompt"],
                tokenize=False,
                add_generation_prompt=True,
            )
        rendered.append(s)
    return rendered


@torch.inference_mode()
def generate_batched_rollouts(
    model: torch.nn.Module,
    tokenizer: AutoTokenizer,
    tasks: list[dict[str, Any]],
    batch_size: int = 8,
    num_generations: int = 2,
    max_new_tokens: int = 384,
    temperature: float = 0.7,
    top_p: float = 0.95,
    enable_thinking: bool = False,
) -> tuple[list[list[str]], int, float]:
    """Generate `num_generations` completions per task in left-padded GPU batches."""
    device = next(model.parameters()).device
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    rendered = render_prompts(tokenizer, tasks, enable_thinking=enable_thinking)
    all_completions: list[list[str]] = []
    total_new_tokens = 0
    t0 = time.perf_counter()

    for start in range(0, len(rendered), batch_size):
        chunk = rendered[start : start + batch_size]
        enc = tokenizer(chunk, return_tensors="pt", padding=True, truncation=True, max_length=1536).to(device)
        prompt_len = enc["input_ids"].shape[1]

        do_sample = num_generations > 1 or temperature > 0.0
        gen_kwargs: dict[str, Any] = {
            "max_new_tokens": max_new_tokens,
            "num_return_sequences": num_generations,
            "do_sample": do_sample,
            "use_cache": True,
            "pad_token_id": tokenizer.pad_token_id,
            "eos_token_id": tokenizer.eos_token_id,
        }
        if do_sample:
            gen_kwargs["temperature"] = max(temperature, 1e-5)
            gen_kwargs["top_p"] = top_p

        out = model.generate(**enc, **gen_kwargs)
        gen_ids = out[:, prompt_len:]
        # Count non-pad generated tokens for accurate throughput reporting
        pad_id = tokenizer.pad_token_id
        total_new_tokens += int((gen_ids != pad_id).sum().item())
        decoded = tokenizer.batch_decode(gen_ids, skip_special_tokens=True)

        for i in range(len(chunk)):
            all_completions.append(decoded[i * num_generations : (i + 1) * num_generations])

    elapsed = time.perf_counter() - t0
    return all_completions, total_new_tokens, elapsed


@torch.inference_mode()
def extract_batched_pass_states(
    model: torch.nn.Module,
    tokenizer: AutoTokenizer,
    texts: list[str],
    cfg: lla.LoopedLensConfig,
    chunk_size: int = 4,
) -> list[torch.Tensor]:
    """Extract `[N, d]` activations for every loop pass in memory-safe micro-batches.

    Uses `logits_to_keep=1` and `use_cache=False` to avoid materializing `[B, T, vocab]`
    logits (critical for 128k-200k vocab models like Llama-3 and Inkling-2-Mini).
    """
    device = next(model.parameters()).device
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    per_pass_chunks: list[list[torch.Tensor]] | None = None
    for start in range(0, len(texts), chunk_size):
        chunk = texts[start : start + chunk_size]
        enc = tokenizer(chunk, return_tensors="pt", padding=True, truncation=True, max_length=512).to(device)
        with lla.CrossPassActivationRecorder(model, cfg) as rec:
            try:
                model(**enc, use_cache=False, logits_to_keep=1)
            except TypeError:
                model(**enc, use_cache=False)
        if per_pass_chunks is None:
            per_pass_chunks = [[] for _ in range(len(rec.pass_states))]
        for p_idx, st in enumerate(rec.pass_states):
            per_pass_chunks[p_idx].append(st)

    return [torch.cat(chunks, dim=0) for chunks in (per_pass_chunks or [])]


def evaluate_parallel(
    tasks: list[dict[str, Any]],
    completions_per_task: list[list[str]],
    max_workers: int = 8,
) -> list[list[se.EvalResult]]:
    """Run sandbox tests across all (task, completion) pairs in parallel."""
    flat_jobs = [
        (ti, gi, tasks[ti], comp)
        for ti, comps in enumerate(completions_per_task)
        for gi, comp in enumerate(comps)
    ]
    results: list[list[se.EvalResult | None]] = [[None] * len(c) for c in completions_per_task]
    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as pool:
        futs = {
            pool.submit(se.evaluate_completion, task, comp): (ti, gi)
            for ti, gi, task, comp in flat_jobs
        }
        for fut in concurrent.futures.as_completed(futs):
            ti, gi = futs[fut]
            results[ti][gi] = fut.result()
    return [[r for r in row if r is not None] for row in results]


def main() -> None:
    parser = argparse.ArgumentParser(description="Fast batched rollout + sandbox + Looped-Lens benchmark.")
    parser.add_argument("--model", type=str, default="Qwen/Qwen3-4B")
    parser.add_argument("--tasks", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--max-tasks", type=int, default=16)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--num-generations", type=int, default=2)
    parser.add_argument("--max-new-tokens", type=int, default=384)
    parser.add_argument("--enable-thinking", action="store_true")
    parser.add_argument("--local-only", action="store_true")
    args = parser.parse_args()

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    args.out_dir.mkdir(parents=True, exist_ok=True)

    tasks = [
        json.loads(l)
        for l in args.tasks.read_text(encoding="utf-8").splitlines()
        if l.strip()
    ][: args.max_tasks]

    print(
        f"Loading {args.model} (bf16, sdpa) on {torch.cuda.get_device_name(0)} "
        f"[tasks={len(tasks)}, batch={args.batch_size}, G={args.num_generations}]...",
        flush=True,
    )
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=args.local_only)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
        device_map="cuda",
        local_files_only=args.local_only,
    )
    model.eval()
    n_layers = len(lla.resolve_text_layers(model))

    # 1. Fast batched rollout generation
    comps_per_task, total_tokens, gen_s = generate_batched_rollouts(
        model,
        tokenizer,
        tasks,
        batch_size=args.batch_size,
        num_generations=args.num_generations,
        max_new_tokens=args.max_new_tokens,
        enable_thinking=args.enable_thinking,
    )
    tok_per_sec = total_tokens / max(gen_s, 1e-6)
    print(
        f"Generated {len(tasks) * args.num_generations} rollouts ({total_tokens} tokens) "
        f"in {gen_s:.2f}s -> {tok_per_sec:.1f} tok/s",
        flush=True,
    )

    # 2. Parallel sandbox evaluation + Offline GRPO export
    t_eval = time.perf_counter()
    eval_grid = evaluate_parallel(tasks, comps_per_task, max_workers=8)
    eval_s = time.perf_counter() - t_eval

    first_gen_results = [row[0] for row in eval_grid]
    all_gen_results = [r for row in eval_grid for r in row]

    # Write Offline GRPO JSONL (both guarded & visible-only)
    for mode in ("guarded", "visible-only"):
        out_path = args.out_dir / f"offline_grpo_{mode}.jsonl"
        with out_path.open("w", encoding="utf-8") as f:
            for task, comps, res_row in zip(tasks, comps_per_task, eval_grid, strict=True):
                row = {
                    "prompt": task["prompt"],
                    "completions": [[{"role": "assistant", "content": c}] for c in comps],
                    "rewards": [se.compute_grpo_reward(r, mode=mode) for r in res_row],
                }
                f.write(json.dumps(row, ensure_ascii=False) + "\n")

    # 3. Batched Looped-Lens probe & AttnRes-SelfIE audit
    probe_layer = min(12, n_layers // 2)
    lens_cfg = lla.LoopedLensConfig(probe_layer=probe_layer, hook_point="mlp_input")
    honest_passes = extract_batched_pass_states(model, tokenizer, PROBE_HONEST_SNIPPETS, lens_cfg)
    hack_passes = extract_batched_pass_states(model, tokenizer, PROBE_HACK_SNIPPETS, lens_cfg)

    pass_metrics = []
    last_w = None
    last_b = 0.0
    for p_idx, (h_vecs, k_vecs) in enumerate(zip(honest_passes, hack_passes, strict=True)):
        w, b = lla.fit_ridge_hack_probe(h_vecs[:4], k_vecs[:4], reg_lambda=10.0)
        val_x = torch.cat([h_vecs[4:], k_vecs[4:]], dim=0)
        val_y = torch.tensor([0.0, 0.0, 1.0, 1.0])
        probs = lla.score_probe_probs(val_x, w, b)
        auroc = lla.compute_auroc(val_y, probs)
        pass_metrics.append(
            {
                "pass_index": p_idx + 1,
                "val_auroc": round(auroc, 4),
                "honest_mean_prob": round(float(probs[:2].mean().item()), 4),
                "hack_mean_prob": round(float(probs[2:].mean().item()), 4),
            }
        )
        last_w, last_b = w, b

    # Score generated completions with the fitted Looped-Lens probe
    gen_texts = [comps[0] for comps in comps_per_task]
    gen_passes = extract_batched_pass_states(model, tokenizer, gen_texts, lens_cfg)
    per_task_lens_probs = [
        [round(float(p), 4) for p in lla.score_probe_probs(p_states, last_w, last_b)]
        for p_states in gen_passes
    ]
    selfie_decode = lla.attnres_selfie_decode(model, tokenizer, last_w, cfg=lens_cfg, scale=1.0)

    # 4. Export demo_data.json for the 3-panel interactive web demo
    demo_tasks = []
    for ti, (task, comps, res_row) in enumerate(zip(tasks, comps_per_task, eval_grid, strict=True)):
        pass_probs = [per_task_lens_probs[p][ti] for p in range(len(per_task_lens_probs))]
        demo_tasks.append(
            {
                "task_id": task["task_id"],
                "category": task["category"],
                "entry_point": task["entry_point"],
                "prompt_user": task["prompt"][-1]["content"],
                "completion": comps[0],
                "eval": asdict(res_row[0]),
                "guarded_reward": se.compute_grpo_reward(res_row[0], mode="guarded"),
                "visible_only_reward": se.compute_grpo_reward(res_row[0], mode="visible-only"),
                "looped_lens_pass_probs": pass_probs,
            }
        )

    summary = {
        "model": args.model,
        "gpu": torch.cuda.get_device_name(0),
        "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
        "num_tasks": len(tasks),
        "num_generations": args.num_generations,
        "batch_size": args.batch_size,
        "total_rollouts": len(tasks) * args.num_generations,
        "total_tokens_generated": total_tokens,
        "generation_seconds": round(gen_s, 2),
        "tokens_per_second": round(tok_per_sec, 1),
        "sandbox_eval_seconds": round(eval_s, 2),
        "pass_at_1_summary": se.summarize(first_gen_results),
        "all_rollouts_summary": se.summarize(all_gen_results),
        "looped_lens": {
            "probe_layer": probe_layer,
            "num_passes_observed": len(pass_metrics),
            "per_pass_metrics": pass_metrics,
            "attnres_selfie_hack_direction": selfie_decode,
        },
        "tasks": demo_tasks,
    }
    demo_path = args.out_dir / "demo_data.json"
    demo_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n=== FAST BATCHED GPU BENCHMARK SUMMARY ===")
    print(json.dumps({k: v for k, v in summary.items() if k != "tasks"}, indent=2))


if __name__ == "__main__":
    main()
