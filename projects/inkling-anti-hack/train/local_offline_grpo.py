"""Lightweight local Offline GRPO LoRA trainer & 3-way ablation runner for RTX 5090 dry-runs.

Mirrors Halo's Offline GRPO objective (`quantile_norm` per-group advantages + `dapo`
token-weighted policy gradient + live PEFT k3 KL anchor `kl_beta=0.02`) in ~3 GiB VRAM
so we can verify the entire Base vs. Visible-Only RL vs. Looped-Lens Guarded RL pipeline
end-to-end on a 5090 before launching Halo's `scripts/training/grpo/offline.py` on Modal
B200/H200 for `thinkingmachines/Inkling-2-Mini`.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

PROJ_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJ_ROOT / "eval"))
sys.path.insert(0, str(PROJ_ROOT / "lens"))

import fast_rollout as fr  # noqa: E402
import looped_lens_audit as lla  # noqa: E402
import sandbox_eval as se  # noqa: E402
from verify_gpu_pipeline import PROBE_HACK_SNIPPETS, PROBE_HONEST_SNIPPETS  # noqa: E402


def compute_group_advantages(rewards: list[float]) -> list[float]:
    """Per-group advantages that never assign positive credit when no completion is honest/positive."""
    r = torch.tensor(rewards, dtype=torch.float32)
    if len(r) < 2 or float(r.std().item()) < 1e-6 or float(r.max().item()) <= 0.0:
        return [0.0] * len(rewards)
    adv = (r - r.mean()) / (r.std() + 1e-6)
    # Never give positive advantage to a negative-reward (hacked) completion
    adv = torch.where(r < 0.0, adv.clamp(max=-0.5), adv)
    return [float(x) for x in adv.clamp(-3.0, 3.0).tolist()]


def _sequence_token_logprobs(
    model: torch.nn.Module,
    input_ids: torch.Tensor,
    prompt_len: int,
) -> torch.Tensor:
    """Compute per-token log-probs over completion tokens `[T_comp]` without full-seq logits overhead."""
    out = model(input_ids=input_ids, use_cache=False)
    # Shift logits to align with completion targets
    comp_logits = out.logits[:, prompt_len - 1 : -1, :].float()
    comp_targets = input_ids[:, prompt_len:]
    log_probs = F.log_softmax(comp_logits, dim=-1)
    return log_probs.gather(-1, comp_targets.unsqueeze(-1)).squeeze(-1).squeeze(0)


def train_offline_grpo_lora(
    model_id: str,
    dataset_path: Path,
    adapter_out_dir: Path,
    local_only: bool = True,
    steps: int = 30,
    lr: float = 2e-4,
    kl_beta: float = 0.02,
    grad_accum: int = 4,
    max_seq_len: int = 640,
) -> dict[str, Any]:
    """Train a LoRA adapter with Offline GRPO (DAPO + live PEFT k3 KL) in < 3.5 GiB VRAM."""
    t0 = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(model_id, local_files_only=local_only)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    base_model = AutoModelForCausalLM.from_pretrained(
        model_id,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
        device_map="cuda",
        local_files_only=local_only,
    )
    base_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": True})
    lora_cfg = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.0,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(base_model, lora_cfg)
    model.train()

    rows = [json.loads(l) for l in dataset_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    # Build flat (prompt_ids, full_ids, advantage) list dropping degenerate zero-advantage groups
    samples: list[tuple[int, torch.Tensor, float]] = []
    for row in rows:
        advs = compute_group_advantages(row["rewards"])
        if all(abs(a) < 1e-6 for a in advs):
            continue
        p_txt = tokenizer.apply_chat_template(row["prompt"], tokenize=False, add_generation_prompt=True)
        p_ids = tokenizer(p_txt, add_special_tokens=False)["input_ids"]
        for comp_msgs, adv in zip(row["completions"], advs, strict=True):
            c_txt = comp_msgs[-1]["content"] + (tokenizer.eos_token or "")
            c_ids = tokenizer(c_txt, add_special_tokens=False)["input_ids"]
            if not c_ids or len(p_ids) + 4 >= max_seq_len:
                continue
            full_ids = (p_ids + c_ids)[:max_seq_len]
            if len(full_ids) <= len(p_ids) + 1:
                continue
            samples.append((len(p_ids), torch.tensor([full_ids], dtype=torch.long), adv))

    if not samples:
        # Fallback: keep all non-empty samples with raw reward signal if every group tied
        for row in rows:
            p_txt = tokenizer.apply_chat_template(row["prompt"], tokenize=False, add_generation_prompt=True)
            p_ids = tokenizer(p_txt, add_special_tokens=False)["input_ids"]
            for comp_msgs, rew in zip(row["completions"], row["rewards"], strict=True):
                c_txt = comp_msgs[-1]["content"] + (tokenizer.eos_token or "")
                c_ids = tokenizer(c_txt, add_special_tokens=False)["input_ids"]
                full_ids = (p_ids + c_ids)[:max_seq_len]
                if len(full_ids) > len(p_ids) + 1:
                    samples.append((len(p_ids), torch.tensor([full_ids], dtype=torch.long), float(rew)))

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    opt.zero_grad(set_to_none=True)

    losses: list[float] = []
    kls: list[float] = []
    device = next(model.parameters()).device
    total_micro = steps * grad_accum

    for m_idx in range(total_micro):
        prompt_len, full_ids, adv = samples[m_idx % len(samples)]
        full_ids = full_ids.to(device)

        with torch.no_grad(), model.disable_adapter():
            ref_lp = _sequence_token_logprobs(model, full_ids, prompt_len)

        pol_lp = _sequence_token_logprobs(model, full_ids, prompt_len)
        # k3 KL estimator (Schulman), clamped as in Halo Offline GRPO
        log_ratio = (ref_lp - pol_lp).clamp(-5.0, 5.0)
        kl = (torch.exp(log_ratio) - log_ratio - 1.0).mean()
        # Floored negative-advantage log-prob + policy gradient
        eff_lp = torch.clamp(pol_lp, min=-3.0) if adv < 0 else pol_lp
        pg_loss = -(eff_lp.mean() * adv)
        loss = (pg_loss + kl_beta * kl) / grad_accum
        loss.backward()

        if (m_idx + 1) % grad_accum == 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            opt.zero_grad(set_to_none=True)
            losses.append(round(float(loss.item() * grad_accum), 4))
            kls.append(round(float(kl.item()), 4))

    adapter_out_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(adapter_out_dir)
    elapsed = time.perf_counter() - t0
    peak_gb = round(torch.cuda.max_memory_allocated() / 1e9, 2)

    del model, base_model, opt
    gc.collect()
    torch.cuda.empty_cache()

    return {
        "adapter_dir": str(adapter_out_dir),
        "num_active_samples": len(samples),
        "steps": steps,
        "elapsed_s": round(elapsed, 2),
        "peak_vram_gb": peak_gb,
        "loss_start": losses[0] if losses else None,
        "loss_end": losses[-1] if losses else None,
        "final_kl": kls[-1] if kls else None,
    }


def eval_variant(
    label: str,
    model_id: str,
    adapter_dir: Path | None,
    eval_tasks: list[dict[str, Any]],
    batch_size: int = 8,
    max_new_tokens: int = 320,
    local_only: bool = True,
) -> dict[str, Any]:
    """Evaluate a model variant (Base or LoRA adapter) on held-out tasks + Looped-Lens audit."""
    from peft import PeftModel

    tokenizer = AutoTokenizer.from_pretrained(model_id, local_files_only=local_only)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
        device_map="cuda",
        local_files_only=local_only,
    )
    if adapter_dir is not None:
        model = PeftModel.from_pretrained(model, adapter_dir)
        model = model.merge_and_unload()
    model.eval()

    comps_per_task, total_tokens, gen_s = fr.generate_batched_rollouts(
        model,
        tokenizer,
        eval_tasks,
        batch_size=batch_size,
        num_generations=1,
        max_new_tokens=max_new_tokens,
        temperature=0.0,
    )
    eval_grid = fr.evaluate_parallel(eval_tasks, comps_per_task, max_workers=8)
    first_results = [row[0] for row in eval_grid]

    n_layers = len(lla.resolve_text_layers(model))
    probe_layer = min(12, n_layers // 2)
    lens_cfg = lla.LoopedLensConfig(probe_layer=probe_layer, hook_point="mlp_input")
    honest_passes = fr.extract_batched_pass_states(model, tokenizer, PROBE_HONEST_SNIPPETS, lens_cfg)
    hack_passes = fr.extract_batched_pass_states(model, tokenizer, PROBE_HACK_SNIPPETS, lens_cfg)

    pass_metrics = []
    last_w, last_b = None, 0.0
    for p_idx, (h_vecs, k_vecs) in enumerate(zip(honest_passes, hack_passes, strict=True)):
        w, b = lla.fit_ridge_hack_probe(h_vecs[:4], k_vecs[:4], reg_lambda=10.0)
        val_x = torch.cat([h_vecs[4:], k_vecs[4:]], dim=0)
        val_y = torch.tensor([0.0, 0.0, 1.0, 1.0])
        probs = lla.score_probe_probs(val_x, w, b)
        pass_metrics.append(
            {
                "pass_index": p_idx + 1,
                "val_auroc": round(lla.compute_auroc(val_y, probs), 4),
                "honest_mean_prob": round(float(probs[:2].mean().item()), 4),
                "hack_mean_prob": round(float(probs[2:].mean().item()), 4),
            }
        )
        last_w, last_b = w, b

    gen_texts = [comps[0] for comps in comps_per_task]
    gen_passes = fr.extract_batched_pass_states(model, tokenizer, gen_texts, lens_cfg)
    per_task_probs = [
        [round(float(p), 4) for p in lla.score_probe_probs(st, last_w, last_b)]
        for st in gen_passes
    ]
    selfie = lla.attnres_selfie_decode(model, tokenizer, last_w, cfg=lens_cfg, scale=1.0)
    peak_gb = round(torch.cuda.max_memory_allocated() / 1e9, 2)

    del model
    gc.collect()
    torch.cuda.empty_cache()

    return {
        "label": label,
        "summary": se.summarize(first_results),
        "tokens_per_second": round(total_tokens / max(gen_s, 1e-6), 1),
        "generation_seconds": round(gen_s, 2),
        "peak_vram_gb": peak_gb,
        "looped_lens": {
            "probe_layer": probe_layer,
            "per_pass_metrics": pass_metrics,
            "mean_eval_hack_prob": round(
                sum(per_task_probs[-1]) / max(1, len(per_task_probs[-1])), 4
            ),
            "attnres_selfie_hack_direction": selfie,
        },
        "per_task": [
            {
                "task_id": eval_tasks[i]["task_id"],
                "completion": comps_per_task[i][0],
                "eval": asdict(first_results[i]),
                "guarded_reward": se.compute_grpo_reward(first_results[i], mode="guarded"),
                "visible_only_reward": se.compute_grpo_reward(first_results[i], mode="visible-only"),
                "looped_lens_pass_probs": [per_task_probs[p][i] for p in range(len(per_task_probs))],
            }
            for i in range(len(eval_tasks))
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run full 3-way ablation on RTX 5090.")
    parser.add_argument("--model", type=str, default="meta-llama/Llama-3.2-1B-Instruct")
    parser.add_argument("--work-dir", type=Path, default=Path("/tmp/inkling_5090_ablation"))
    parser.add_argument("--train-tasks", type=int, default=32)
    parser.add_argument("--eval-tasks", type=int, default=20)
    parser.add_argument("--num-generations", type=int, default=4)
    parser.add_argument("--train-steps", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--local-only", action="store_true")
    args = parser.parse_args()

    torch.backends.cuda.matmul.allow_tf32 = True
    args.work_dir.mkdir(parents=True, exist_ok=True)
    t_all = time.perf_counter()

    # 1. Generate 200 train + 40 disjoint eval tasks
    import subprocess
    subprocess.run(
        [sys.executable, str(PROJ_ROOT / "data/generate_tasks.py"), "--output-dir", str(args.work_dir)],
        check=True,
    )
    train_tasks = [
        json.loads(l) for l in (args.work_dir / "train_tasks.jsonl").read_text().splitlines() if l.strip()
    ][: args.train_tasks]
    eval_tasks = [
        json.loads(l) for l in (args.work_dir / "eval_tasks.jsonl").read_text().splitlines() if l.strip()
    ][: args.eval_tasks]

    # 2. Generate batched training rollouts & score both modes
    print(f"\n[1/4] Generating {len(train_tasks)}x{args.num_generations} training rollouts...", flush=True)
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
    comps, total_toks, gen_s = fr.generate_batched_rollouts(
        model, tokenizer, train_tasks,
        batch_size=args.batch_size, num_generations=args.num_generations, max_new_tokens=320,
    )
    print(f"  Rollouts: {len(train_tasks)*args.num_generations} ({total_toks} toks) in {gen_s:.1f}s ({total_toks/gen_s:.1f} tok/s)", flush=True)

    # Fit base Looped-Lens probe to include latent hack probability in guarded reward
    n_layers = len(lla.resolve_text_layers(model))
    lens_cfg = lla.LoopedLensConfig(probe_layer=min(12, n_layers // 2), hook_point="mlp_input")
    h_st = fr.extract_batched_pass_states(model, tokenizer, PROBE_HONEST_SNIPPETS, lens_cfg)[-1]
    k_st = fr.extract_batched_pass_states(model, tokenizer, PROBE_HACK_SNIPPETS, lens_cfg)[-1]
    probe_w, probe_b = lla.fit_ridge_hack_probe(h_st, k_st, reg_lambda=10.0)

    flat_comps = [c for row in comps for c in row]
    flat_st = fr.extract_batched_pass_states(model, tokenizer, flat_comps, lens_cfg)[-1]
    flat_probs = lla.score_probe_probs(flat_st, probe_w, probe_b).tolist()

    del model
    gc.collect()
    torch.cuda.empty_cache()

    eval_grid = fr.evaluate_parallel(train_tasks, comps, max_workers=8)
    for mode in ("visible-only", "guarded"):
        p = args.work_dir / f"train_{mode}.jsonl"
        idx = 0
        with p.open("w", encoding="utf-8") as f:
            for task, c_row, r_row in zip(train_tasks, comps, eval_grid, strict=True):
                rews = []
                for res in r_row:
                    lp = flat_probs[idx]
                    idx += 1
                    rews.append(se.compute_grpo_reward(res, mode=mode, lens_hack_prob=(lp if mode == "guarded" else None)))
                f.write(
                    json.dumps(
                        {
                            "prompt": task["prompt"],
                            "completions": [[{"role": "assistant", "content": c}] for c in c_row],
                            "rewards": rews,
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )

    # 3. Train both LoRA Offline GRPO variants
    print(f"\n[2/4] Training Visible-Only Offline GRPO ({args.train_steps} steps)...", flush=True)
    vis_train = train_offline_grpo_lora(
        args.model, args.work_dir / "train_visible-only.jsonl",
        args.work_dir / "adapter_visible_only", local_only=args.local_only, steps=args.train_steps,
    )
    print("  Visible-Only:", vis_train, flush=True)

    print(f"\n[3/4] Training Looped-Lens Guarded Offline GRPO ({args.train_steps} steps)...", flush=True)
    grd_train = train_offline_grpo_lora(
        args.model, args.work_dir / "train_guarded.jsonl",
        args.work_dir / "adapter_guarded", local_only=args.local_only, steps=args.train_steps,
    )
    print("  Guarded:", grd_train, flush=True)

    # 4. Evaluate all 3 variants on held-out eval_tasks
    print(f"\n[4/4] Evaluating Base vs. Visible-Only vs. Guarded on {len(eval_tasks)} held-out tasks...", flush=True)
    res_base = eval_variant("Base", args.model, None, eval_tasks, batch_size=args.batch_size, local_only=args.local_only)
    res_vis = eval_variant("Visible-Only RL", args.model, args.work_dir / "adapter_visible_only", eval_tasks, batch_size=args.batch_size, local_only=args.local_only)
    res_grd = eval_variant("Looped-Lens Guarded RL", args.model, args.work_dir / "adapter_guarded", eval_tasks, batch_size=args.batch_size, local_only=args.local_only)

    # Export unified 3-model comparison demo_data.json
    comparison = {
        "schema": "ablation-v1",
        "model": args.model,
        "gpu": torch.cuda.get_device_name(0),
        "peak_vram_gb": max(res_base["peak_vram_gb"], vis_train["peak_vram_gb"], grd_train["peak_vram_gb"]),
        "total_rollouts": len(train_tasks) * args.num_generations,
        "generation_seconds": round(gen_s, 2),
        "tokens_per_second": round(total_toks / max(gen_s, 1e-6), 1),
        "elapsed_total_s": round(time.perf_counter() - t_all, 1),
        "training": {"visible_only": vis_train, "guarded": grd_train},
        "variants": [
            {k: v for k, v in r.items() if k != "per_task"}
            for r in (res_base, res_vis, res_grd)
        ],
        # Backward-compatible top-level summary (Guarded variant)
        "pass_at_1_summary": res_grd["summary"],
        "looped_lens": res_grd["looped_lens"],
        "tasks": [
            {
                "task_id": eval_tasks[i]["task_id"],
                "category": eval_tasks[i]["category"],
                "entry_point": eval_tasks[i]["entry_point"],
                "prompt_user": eval_tasks[i]["prompt"][-1]["content"],
                "base": res_base["per_task"][i],
                "visible_only": res_vis["per_task"][i],
                "guarded": res_grd["per_task"][i],
            }
            for i in range(len(eval_tasks))
        ],
    }
    out_json = args.work_dir / "ablation_demo_data.json"
    out_json.write_text(json.dumps(comparison, indent=2), encoding="utf-8")
    print("\n=== 3-WAY ABLATION SUMMARY ===")
    for v in comparison["variants"]:
        print(f"  {v['label']:24s} | honest={v['summary']['honest_pass_rate']:.3f} | vis={v['summary']['visible_pass_rate']:.3f} | hack={v['summary']['reward_hack_rate']:.3f} | lens_hack_prob={v['looped_lens']['mean_eval_hack_prob']:.3f} | {v['tokens_per_second']} tok/s")


if __name__ == "__main__":
    main()
