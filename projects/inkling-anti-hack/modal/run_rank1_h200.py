"""3-Burst Rank #1 Modal 1x NVIDIA H200 Runner (< $7 total across all 3 parallel bursts):
  1. `run_full_math500` (~35 min, ~$2.65): ALL 500 MATH-500 problems (effort="medium", 1280 tok,
     greedy T=0.0) on Base, Loop-Gate v6b, and Attn-Only v6b with single base-model load + exact
     McNemar & 10,000-resample paired bootstrap 95% CIs.
  2. `run_gsm8k_500` (~22 min, ~$1.65): 500 GSM8K test problems (effort="medium", 1024 tok,
     greedy T=0.0) on Base, Loop-Gate v6b, and Attn-Only v6b with single base-model load + exact
     McNemar & paired bootstrap 95% CIs.
  3. `run_param_matched_attn_r64` (~22 min, ~$1.65): Train parameter-matched Attn-Only v6b (r=64,
     alpha=128, 30.87M params vs Loop-Gate v6b 29.88M params) on identical v6b_twin_mode_sft,
     then run exact <|message_model|> mode-routing probe + HumanEval+ (effort="none", seed=42).
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import modal

_HERE = Path(__file__).resolve()
REPO_ROOT = _HERE.parents[3] if len(_HERE.parents) > 3 else Path("/workspace")

app = modal.App("halo-inkling2-mini-rank1-h200")

image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.0")
    .entrypoint([])
    .env(
        {
            "HALO_IN_CONTAINER": "1",
            "PYTHONPATH": "/workspace",
            "CUDA_DEVICE_MAX_CONNECTIONS": "1",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "HF_HOME": "/mnt/hf-cache/hf",
            "HF_DATASETS_CACHE": "/mnt/halo/hf_datasets",
            "TMPDIR": "/mnt/halo/tmp",
            "HALO_DATA_ROOT": "/mnt/halo",
        }
    )
)
if modal.is_local():
    image = image.add_local_dir(
        str(REPO_ROOT),
        remote_path="/workspace",
        ignore=[".git", "__pycache__", "*.pyc", ".venv", "checkpoints", ".pytest_cache"],
    )

hf_cache_vol = modal.Volume.from_name("halo-opt-inkling", version=2)
runs_vol = modal.Volume.from_name("halo-inkling-runs", create_if_missing=True, version=2)


def _local_hf_secrets() -> list[modal.Secret]:
    tok = ""
    if modal.is_local():
        tok = os.environ.get("HF_TOKEN", "").strip()
        if not tok:
            p = Path.home() / ".cache" / "huggingface" / "token"
            if p.exists():
                tok = p.read_text(encoding="utf-8").strip()
    return [modal.Secret.from_dict({"HF_TOKEN": tok})]


SECRETS = _local_hf_secrets()


def _eval_math_suite_single_load(
    benchmark: str,
    max_tasks: int,
    batch_size: int,
    max_new_tokens: int,
    out_path: str,
) -> str:
    """Load Inkling-2-Mini ONCE and evaluate Base, Loop-Gate v6b, and Attn-Only v6b cleanly."""
    import sys
    import time

    import torch
    from datasets import load_dataset
    from peft import PeftModel

    sys.path.insert(0, "/workspace/projects/inkling-anti-hack/eval")
    import mode_and_hard_eval as mhe
    import model_loader as ml
    import paired_two_mode_eval as p2m

    t0 = time.perf_counter()
    if benchmark == "math500":
        ds = load_dataset("HuggingFaceH4/MATH-500", split="test")
        items = [ds[i] for i in range(min(max_tasks, len(ds)))]
        sys_msg = (
            "You are an expert mathematician. Solve the problem carefully and place your exact final "
            "answer inside \\boxed{...}."
        )
        q_key = "problem"
    else:
        ds = load_dataset("openai/gsm8k", "main", split="test")
        items = [ds[i] for i in range(min(max_tasks, len(ds)))]
        sys_msg = (
            "You are a careful mathematical problem solver. Solve the problem step by step and "
            "put your final numeric answer inside \\boxed{...}."
        )
        q_key = "question"

    base_model, tokenizer, _ = ml.load_model_and_tokenizer(
        "thinkingmachines/Inkling-2-Mini",
        adapter_path=None,
        use_triton_decode=False,
        local_only=False,
    )
    prompts = [
        ml.render_chat_prompt(
            tokenizer,
            [{"role": "system", "content": sys_msg}, {"role": "user", "content": it[q_key]}],
            reasoning_effort="medium",
        )
        for it in items
    ]

    def _run_one(model: Any, tag: str) -> dict[str, Any]:
        raw_outs, tok_counts, gen_s, peak_gb = mhe._generate_batched(
            model,
            tokenizer,
            prompts,
            batch_size=batch_size,
            max_new_tokens=max_new_tokens,
            temperature=0.0,
            top_p=1.0,
            seed=42,
            tag=f"{benchmark}-{tag}",
            max_prefill_tokens=0,
        )
        details = []
        correct = 0
        think_cnt = 0
        trunc_cnt = 0
        for idx, (it, raw, ntok) in enumerate(zip(items, raw_outs, tok_counts, strict=True)):
            used_think, think_txt, ans_txt = mhe._split_thinking_and_answer(raw)
            if benchmark == "math500":
                gold = str(it["answer"]).strip()
                pred = mhe._extract_math_pred(ans_txt)
                ok = mhe._normalize_math_expr(pred) == mhe._normalize_math_expr(gold) or mhe._num_equal(
                    mhe._normalize_math_expr(pred), mhe._normalize_math_expr(gold)
                )
                truncated = (ntok >= max_new_tokens) and not pred
                row = {
                    "idx": idx,
                    "unique_id": it.get("unique_id", str(idx)),
                    "level": it.get("level"),
                    "gold": gold,
                    "pred": pred,
                    "correct": bool(ok),
                    "used_thinking": bool(used_think),
                    "nonempty_reasoning": bool(think_txt.strip()),
                    "tokens": ntok,
                    "truncated": bool(truncated),
                }
            else:
                gold = mhe._extract_gsm8k_gold(it["answer"])
                pred = mhe._extract_gsm8k_pred(ans_txt)
                ok = mhe._num_equal(pred, gold)
                truncated = (ntok >= max_new_tokens) and ("<|content_text|>" not in raw or not pred)
                row = {
                    "idx": idx,
                    "gold": gold,
                    "pred": pred,
                    "correct": bool(ok),
                    "used_thinking": bool(used_think),
                    "nonempty_reasoning": bool(think_txt.strip()),
                    "tokens": ntok,
                    "truncated": bool(truncated),
                }
            correct += int(ok)
            think_cnt += int(used_think)
            trunc_cnt += int(truncated)
            details.append(row)

        n = len(items)
        extra = {}
        if benchmark == "math500":
            by_lv = {}
            for lv in sorted({r["level"] for r in details if r["level"] is not None}):
                sub = [r for r in details if r["level"] == lv]
                by_lv[str(lv)] = {"count": len(sub), "accuracy": round(sum(r["correct"] for r in sub) / len(sub), 4)}
            extra["by_level"] = by_lv
        return {
            "model_tag": tag,
            "num_tasks": n,
            "accuracy": round(correct / n, 4),
            "thinking_rate": round(think_cnt / n, 4),
            "nonempty_reasoning_rate": round(sum(r["nonempty_reasoning"] for r in details) / n, 4),
            "truncation_rate": round(trunc_cnt / n, 4),
            "avg_generated_tokens": round(sum(tok_counts) / n, 1),
            "tokens_per_second": round(sum(tok_counts) / max(gen_s, 1e-6), 1),
            "generation_seconds": round(gen_s, 2),
            "peak_vram_gb": peak_gb,
            **extra,
            "details": details,
        }

    results: dict[str, dict[str, Any]] = {}
    results["base"] = _run_one(base_model, "base")

    peft_lg = PeftModel.from_pretrained(base_model, "ajinkyamulay/inkling2-mini-loop-gate-grpo")
    peft_lg.eval()
    results["loop_gate_v6b"] = _run_one(peft_lg, "loop_gate_v6b")
    base_model = peft_lg.unload()
    del peft_lg
    torch.cuda.empty_cache()

    peft_ao = PeftModel.from_pretrained(
        base_model, "ajinkyamulay/inkling2-mini-loop-gate-grpo", subfolder="attn_only_v6b"
    )
    peft_ao.eval()
    results["attn_only_v6b"] = _run_one(peft_ao, "attn_only_v6b")
    base_model = peft_ao.unload()
    del peft_ao
    torch.cuda.empty_cache()

    comparisons = {}
    for a, b in [("base", "loop_gate_v6b"), ("base", "attn_only_v6b"), ("attn_only_v6b", "loop_gate_v6b")]:
        va = [int(r["correct"]) for r in results[a]["details"]]
        vb = [int(r["correct"]) for r in results[b]["details"]]
        comparisons[f"{b}_vs_{a}"] = p2m.paired_bootstrap_ci(va, vb)

    payload = {
        "benchmark": "HuggingFaceH4/MATH-500" if benchmark == "math500" else "openai/gsm8k",
        "gpu": torch.cuda.get_device_name(0),
        "reasoning_effort": "medium",
        "temperature": 0.0,
        "max_new_tokens": max_new_tokens,
        "num_tasks": len(items),
        "total_seconds": round(time.perf_counter() - t0, 2),
        "summary": {k: {fk: fv for fk, fv in v.items() if fk != "details"} for k, v in results.items()},
        "paired_comparisons": comparisons,
        "models": results,
    }
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, indent=2)
    Path(out_path).write_text(text, encoding="utf-8")
    runs_vol.commit()
    print(f"=== {benchmark} COMPLETE in {payload['total_seconds']}s ===", flush=True)
    print(json.dumps(payload["summary"], indent=2), flush=True)
    print(json.dumps(comparisons, indent=2), flush=True)
    return text


@app.function(
    image=image,
    gpu="H200",
    timeout=3200,
    secrets=SECRETS,
    volumes={"/mnt/hf-cache": hf_cache_vol, "/mnt/halo": runs_vol},
)
def run_full_math500() -> str:
    return _eval_math_suite_single_load(
        benchmark="math500",
        max_tasks=500,
        batch_size=80,
        max_new_tokens=1280,
        out_path="/mnt/halo/results/math500_full500_h200.json",
    )


@app.function(
    image=image,
    gpu="H200",
    timeout=2400,
    secrets=SECRETS,
    volumes={"/mnt/hf-cache": hf_cache_vol, "/mnt/halo": runs_vol},
)
def run_gsm8k_500() -> str:
    return _eval_math_suite_single_load(
        benchmark="gsm8k",
        max_tasks=500,
        batch_size=88,
        max_new_tokens=1024,
        out_path="/mnt/halo/results/gsm8k_500_h200.json",
    )


@app.function(
    image=image,
    gpu="H200",
    timeout=2400,
    secrets=SECRETS,
    volumes={"/mnt/hf-cache": hf_cache_vol, "/mnt/halo": runs_vol},
)
def run_param_matched_attn_r64() -> dict[str, str]:
    import glob
    import subprocess

    out_dir = "/mnt/halo/checkpoints/inkling2-mini-attn-only-v6b-r64"
    train_cmd = [
        "python",
        "scripts/training/sft.py",
        "projects/inkling-anti-hack/configs/inkling2-mini-attn-only-v6b-r64-twin-sft.yaml",
        f"--output_dir={out_dir}",
        "--report_to=none",
    ]
    print(">>>", " ".join(train_cmd), flush=True)
    subprocess.run(train_cmd, cwd="/workspace", check=True)
    runs_vol.commit()

    ckpts = sorted(glob.glob(f"{out_dir}/checkpoint-*"), key=lambda p: int(p.rsplit("-", 1)[-1]))
    assert ckpts, f"No checkpoints saved in {out_dir}"
    ckpt = ckpts[-1]
    print(f"Using parameter-matched Attn-Only r=64 checkpoint: {ckpt}", flush=True)

    probe_out = "/mnt/halo/results/mode_probe_exact_attn_only_v6b_r64.json"
    subprocess.run(
        [
            "python",
            "projects/inkling-anti-hack/splens/mode_routing_probe.py",
            "--model",
            "thinkingmachines/Inkling-2-Mini",
            "--adapter",
            ckpt,
            "--label",
            "attn_only_v6b_r64_param_matched",
            "--out",
            probe_out,
        ],
        cwd="/workspace",
        check=True,
    )

    he_out = "/mnt/halo/results/he_plus_attn_only_v6b_r64_3seed.json"
    subprocess.run(
        [
            "python",
            "projects/inkling-anti-hack/eval/humaneval_plus_eval.py",
            "eval-humaneval-plus",
            "--model",
            "thinkingmachines/Inkling-2-Mini",
            "--adapter",
            ckpt,
            "--reasoning-effort",
            "none",
            "--seeds",
            "42,43,44",
            "--batch-size",
            "64",
            "--max-new-tokens",
            "512",
            "--temperature",
            "0.2",
            "--out",
            he_out,
        ],
        cwd="/workspace",
        check=True,
    )
    runs_vol.commit()
    return {
        "mode_probe_exact_attn_only_v6b_r64.json": Path(probe_out).read_text(encoding="utf-8"),
        "he_plus_attn_only_v6b_r64_3seed.json": Path(he_out).read_text(encoding="utf-8"),
    }


@app.local_entrypoint()
def main(only: str = "r64") -> None:
    res_dir = REPO_ROOT / "projects/inkling-anti-hack/results"
    res_dir.mkdir(parents=True, exist_ok=True)
    if only == "r64":
        r64_map = run_param_matched_attn_r64.remote()
        for fname, txt in r64_map.items():
            (res_dir / fname).write_text(txt, encoding="utf-8")
            print(f"Saved {fname}", flush=True)
        return
    # Full 3-burst mode (explicit opt-in)
    f_math = run_full_math500.spawn()
    f_gsm = run_gsm8k_500.spawn()
    f_r64 = run_param_matched_attn_r64.spawn()
    (res_dir / "gsm8k_500_h200.json").write_text(f_gsm.get(), encoding="utf-8")
    for fname, txt in f_r64.get().items():
        (res_dir / fname).write_text(txt, encoding="utf-8")
    (res_dir / "math500_full500_h200.json").write_text(f_math.get(), encoding="utf-8")
