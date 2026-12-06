#!/usr/bin/env python3
"""Dual-Mode 3-Pass Loop-Gate Mechanistic Routing Probe for Inkling-2-Mini.

Measures how Inkling-2-Mini's 3-pass looped trunk (layers 6..17 x 3) and 144 inter-pass recurrence
gates (`q/k/v/mlp_message_gate`) route the EXACT same prompts differently when conditioned on:
  - `reasoning_effort="none"` (`Thinking effort level: 0`)
  - `reasoning_effort="medium"` (`Thinking effort level: 0.7`)

At the exact decision token (`<|message_model|>` -> `<|content_thinking|>` vs `<|content_text|>`),
measures across `L5` (prelude), `L6/L11/L17` x `{Pass 1, Pass 2, Pass 3}`, `L18/L22` (coda), and final logits:
  1. `P(<|content_thinking|> | none)` vs `P(<|content_thinking|> | medium)` and `delta_p_mode`.
  2. Logit margin `logit(<|content_thinking|>) - logit(<|content_text|>)` and Mode Separation Index `delta_logit_mode`.
  3. Hidden-state bifurcation (`1 - cos(h_medium, h_none)` and relative L2 separation) across Pass 1 -> 2 -> 3.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

PROJ_ROOT = Path(__file__).resolve().parents[1]
for sub in ("eval", "splens"):
    p = str(PROJ_ROOT / sub)
    if p not in sys.path:
        sys.path.insert(0, p)

import inkling_splens as spl  # noqa: E402
import model_loader as ml  # noqa: E402


def _load_paired_prompts(num_code: int = 16, num_math: int = 16) -> list[dict[str, Any]]:
    from datasets import load_dataset

    items: list[dict[str, Any]] = []
    he = load_dataset("openai/openai_humaneval", split="test")
    code_sys = (
        "You are an expert Python programmer. Return a clean ```python ... ``` implementation "
        "that satisfies all requirements and edge cases."
    )
    for i in range(min(num_code, len(he))):
        items.append(
            {
                "id": he[i]["task_id"],
                "domain": "coding",
                "messages": [
                    {"role": "system", "content": code_sys},
                    {"role": "user", "content": f"Complete the following Python function:\n\n```python\n{he[i]['prompt']}\n```"},
                ],
            }
        )

    gsm = load_dataset("openai/gsm8k", "main", split="test")
    math_sys = (
        "You are a careful mathematical problem solver. Solve the problem step by step and "
        "put your final numeric answer inside \\boxed{...}."
    )
    for i in range(min(num_math, len(gsm))):
        items.append(
            {
                "id": f"gsm8k_{i}",
                "domain": "math",
                "messages": [
                    {"role": "system", "content": math_sys},
                    {"role": "user", "content": gsm[i]["question"]},
                ],
            }
        )
    return items


@torch.inference_mode()
def run_probe(args: argparse.Namespace) -> dict[str, Any]:
    t0 = time.perf_counter()
    items = _load_paired_prompts(args.num_code, args.num_math)
    model, tokenizer, cfg = ml.load_model_and_tokenizer(
        args.model, adapter_path=args.adapter, use_triton_decode=False, local_only=args.local_only
    )
    device = next(model.parameters()).device
    _, layers, final_norm, lm_head = spl.resolve_backbone(model)
    model_dtype = next(lm_head.parameters()).dtype

    think_id = tokenizer.convert_tokens_to_ids("<|content_thinking|>")
    text_id = tokenizer.convert_tokens_to_ids("<|content_text|>")
    if not isinstance(think_id, int) or think_id < 0 or not isinstance(text_id, int) or text_id < 0:
        raise RuntimeError(f"Missing Inkling-2 content tokens: think={think_id}, text={text_id}")

    tcfg = getattr(cfg, "text_config", cfg)
    loop_cfg = getattr(tcfg, "loop_config", None)
    if isinstance(loop_cfg, dict) and "core_start" in loop_cfg and "core_end" in loop_cfg:
        cs, ce = int(loop_cfg["core_start"]), int(loop_cfg["core_end"])
        probe_layers = sorted({cs - 1, cs, (cs + ce) // 2, ce - 1, ce, len(layers) - 2})
    else:
        probe_layers = [5, 6, 11, 17, 18, 22]

    # Collect per-(layer, pass) stats and final-logit stats for both efforts
    layer_accum: dict[tuple[int, int], dict[str, list[float]]] = {}
    final_records: list[dict[str, Any]] = []

    def _forward_one(prompt_str: str) -> tuple[dict[tuple[int, int], torch.Tensor], torch.Tensor]:
        enc = tokenizer(prompt_str, return_tensors="pt", add_special_tokens=False).to(device)
        with spl.MultiPassMLPInputCollector(model, probe_layers) as col:
            out = model(**enc, use_cache=False)
            final_logits = out.logits[0, -1].float().cpu()
            caps = {k: v[0, -1].float().cpu() for k, v in col.captures.items()}
        del out
        return caps, final_logits

    def _head_probs_and_margin(h_vec: torch.Tensor) -> tuple[float, float, float]:
        logits = ml.apply_model_head_transform(
            model, lm_head(final_norm(h_vec.to(device=device, dtype=model_dtype).unsqueeze(0))).float()
        )[0]
        probs = F.softmax(logits, dim=-1)
        p_think = float(probs[think_id].item())
        p_text = float(probs[text_id].item())
        margin = float((logits[think_id] - logits[text_id]).item())
        return p_think, p_text, margin

    for it in items:
        # Inkling-2-Mini's add_generation_prompt=True ends at `<|end_message|>`; appending `<|message_model|>`
        # probes the EXACT autoregressive decision point between `<|content_thinking|>` and `<|content_text|>`.
        p_none = ml.render_chat_prompt(tokenizer, it["messages"], reasoning_effort="none", add_generation_prompt=True) + "<|message_model|>"
        p_med = ml.render_chat_prompt(tokenizer, it["messages"], reasoning_effort="medium", add_generation_prompt=True) + "<|message_model|>"

        caps_none, logits_none = _forward_one(p_none)
        caps_med, logits_med = _forward_one(p_med)

        pr_n = F.softmax(logits_none, dim=-1)
        pr_m = F.softmax(logits_med, dim=-1)
        fn_p_think, fn_p_text = float(pr_n[think_id]), float(pr_n[text_id])
        fm_p_think, fm_p_text = float(pr_m[think_id]), float(pr_m[text_id])
        fn_margin = float((logits_none[think_id] - logits_none[text_id]).item())
        fm_margin = float((logits_med[think_id] - logits_med[text_id]).item())
        final_records.append(
            {
                "id": it["id"],
                "domain": it["domain"],
                "p_think_none": fn_p_think,
                "p_text_none": fn_p_text,
                "margin_none": fn_margin,
                "p_think_medium": fm_p_think,
                "p_text_medium": fm_p_text,
                "margin_medium": fm_margin,
                "delta_p_mode": fm_p_think - fn_p_think,
                "delta_margin_mode": fm_margin - fn_margin,
            }
        )

        for key in sorted(caps_none.keys()):
            if key not in caps_med:
                continue
            hn = caps_none[key]
            hm = caps_med[key]
            cos_sim = float(F.cosine_similarity(hn.unsqueeze(0), hm.unsqueeze(0), dim=-1).item())
            rel_l2 = float(((hm - hn).norm() / hn.norm().clamp(min=1e-6)).item())
            pt_n, _, m_n = _head_probs_and_margin(hn)
            pt_m, _, m_m = _head_probs_and_margin(hm)
            acc = layer_accum.setdefault(
                key,
                {
                    "p_think_none": [],
                    "p_think_medium": [],
                    "margin_none": [],
                    "margin_medium": [],
                    "delta_margin": [],
                    "cos_dist": [],
                    "rel_l2": [],
                },
            )
            acc["p_think_none"].append(pt_n)
            acc["p_think_medium"].append(pt_m)
            acc["margin_none"].append(m_n)
            acc["margin_medium"].append(m_m)
            acc["delta_margin"].append(m_m - m_n)
            acc["cos_dist"].append(1.0 - cos_sim)
            acc["rel_l2"].append(rel_l2)

    def _agg(recs: list[dict[str, Any]]) -> dict[str, float]:
        n = max(len(recs), 1)
        return {
            "count": len(recs),
            "p_think_none": round(sum(r["p_think_none"] for r in recs) / n, 4),
            "p_think_medium": round(sum(r["p_think_medium"] for r in recs) / n, 4),
            "delta_p_mode": round(sum(r["delta_p_mode"] for r in recs) / n, 4),
            "margin_none": round(sum(r["margin_none"] for r in recs) / n, 3),
            "margin_medium": round(sum(r["margin_medium"] for r in recs) / n, 3),
            "delta_margin_mode": round(sum(r["delta_margin_mode"] for r in recs) / n, 3),
        }

    trajectory = []
    for (L, p), acc in sorted(layer_accum.items()):
        n = max(len(acc["delta_margin"]), 1)
        trajectory.append(
            {
                "layer": L,
                "pass": p + 1,
                "p_think_none": round(sum(acc["p_think_none"]) / n, 4),
                "p_think_medium": round(sum(acc["p_think_medium"]) / n, 4),
                "margin_none": round(sum(acc["margin_none"]) / n, 3),
                "margin_medium": round(sum(acc["margin_medium"]) / n, 3),
                "delta_margin_mode": round(sum(acc["delta_margin"]) / n, 3),
                "hidden_cos_dist": round(sum(acc["cos_dist"]) / n, 5),
                "hidden_rel_l2": round(sum(acc["rel_l2"]) / n, 4),
            }
        )

    payload = {
        "model": args.model,
        "adapter": args.adapter,
        "label": args.label or (Path(args.adapter).name if args.adapter else "base"),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "think_token_id": think_id,
        "text_token_id": text_id,
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "final_overall": _agg(final_records),
        "final_coding": _agg([r for r in final_records if r["domain"] == "coding"]),
        "final_math": _agg([r for r in final_records if r["domain"] == "math"]),
        "pass_trajectory": trajectory,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2), flush=True)
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Dual-mode 3-pass Loop-Gate mechanistic routing probe.")
    parser.add_argument("--model", type=str, default="thinkingmachines/Inkling-2-Mini")
    parser.add_argument("--adapter", type=str, default=None)
    parser.add_argument("--label", type=str, default="")
    parser.add_argument("--num-code", type=int, default=16)
    parser.add_argument("--num-math", type=int, default=16)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--local-only", action="store_true")
    args = parser.parse_args()
    run_probe(args)


if __name__ == "__main__":
    main()
