#!/usr/bin/env python3
"""Aggregate all verified Inkling-2-Mini JSON results into demo/demo_data.json.

Re-run whenever a new result JSON lands in projects/inkling-anti-hack/results/:
    python3 projects/inkling-anti-hack/demo/build_demo_data.py
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

DEMO_DIR = Path(__file__).resolve().parent
RESULTS_DIR = DEMO_DIR.parent / "results"
OUT_PATH = DEMO_DIR / "demo_data.json"

HE_RUNS: list[dict[str, Any]] = [
    {
        "id": "base_b200",
        "label": "Base Inkling-2-Mini (B200)",
        "short_label": "Base (B200)",
        "category": "baseline",
        "lora": "None (0)",
        "objective": "Unmodified base (reasoning_effort=none)",
        "dataset": "—",
        "file": "he_plus_base_b200_3seed.json",
    },
    {
        "id": "base_gb10",
        "label": "Base Inkling-2-Mini (GB10, 99.4% harness)",
        "short_label": "Base (GB10)",
        "category": "baseline",
        "lora": "None (0)",
        "objective": "Unmodified base (reasoning_effort=none)",
        "dataset": "—",
        "file": "he_plus_base_gb10_3seed.json",
    },
    {
        "id": "onpolicy_sft",
        "label": "Loop-Gate On-Policy Zero-CoT SFT",
        "short_label": "On-Policy SFT",
        "category": "sft",
        "lora": "Loop-Gate + Attn (264)",
        "objective": "Positive-only SFT (52 steps)",
        "dataset": "110 verified zero-CoT MBPP rows",
        "file": "he_plus_onpolicy_sft_v2_3seed.json",
    },
    {
        "id": "grpo_v2",
        "label": "Loop-Gate GRPO v2 (grpo, kl=0.08)",
        "short_label": "GRPO v2",
        "category": "ablation",
        "lora": "Loop-Gate + Attn (264)",
        "objective": "reinforce + grpo + kl=0.08 (106 steps)",
        "dataset": "112 guarded MBPP groups",
        "file": "he_plus_loop_gate_grpo_v2_3seed_s42.json",
    },
    {
        "id": "grpo_v1",
        "label": "Loop-Gate GRPO v1 (prob_weighted)",
        "short_label": "GRPO v1",
        "category": "ablation",
        "lora": "Loop-Gate + Attn (264)",
        "objective": "prob_weighted + dapo + kl=0.02 (106 steps)",
        "dataset": "112 guarded MBPP groups",
        "file": "he_plus_loop_gate_grpo_v1_3seed.json",
    },
    {
        "id": "visible_only_v3",
        "label": "Visible-Only LoRA GRPO v3 (Naive RL)",
        "short_label": "Visible-Only v3",
        "category": "ablation",
        "lora": "Loop-Gate + Attn (264)",
        "objective": "reinforce + dapo + kl=0.02 (visible reward only)",
        "dataset": "383 visible-only MBPP groups",
        "file": "he_plus_visible_only_grpo_v3_3seed.json",
    },
    {
        "id": "attn_only_v3",
        "label": "Attn-Only LoRA GRPO v3 (Gates Frozen)",
        "short_label": "Attn-Only v3",
        "category": "ablation",
        "lora": "Attn-Only (120, 144 gates frozen)",
        "objective": "reinforce + dapo + kl=0.02 (106 steps)",
        "dataset": "112 guarded MBPP groups",
        "file": "he_plus_attn_only_grpo_v3_3seed.json",
    },
    {
        "id": "loop_gate_v3",
        "label": "Loop-Gate + Attn GRPO v3",
        "short_label": "Loop-Gate v3",
        "category": "method",
        "lora": "Loop-Gate + Attn (264)",
        "objective": "reinforce + dapo + kl=0.02 (106 steps)",
        "dataset": "112 guarded MBPP groups",
        "file": "he_plus_loop_gate_grpo_v3_3seed.json",
    },
    {
        "id": "loop_gate_v4_173",
        "label": "Loop-Gate GRPO v4 (ckpt-173, over-cooked)",
        "short_label": "v4 ckpt-173",
        "category": "ablation",
        "lora": "Loop-Gate + Attn (264)",
        "objective": "reinforce + dapo + kl=0.035 (173 steps, neg_kl=5.46)",
        "dataset": "364 guarded MBPP groups",
        "file": "he_plus_loop_gate_grpo_v4_ckpt173_s42.json",
    },
    {
        "id": "loop_gate_v4_90",
        "label": "CHAMPION: Loop-Gate + Attn GRPO v4 (ckpt-90)",
        "short_label": "Champion v4",
        "category": "champion",
        "lora": "Loop-Gate + Attn (264)",
        "objective": "reinforce + dapo + kl=0.035 (90 steps, KL=0.218)",
        "dataset": "364 guarded MBPP groups (504 tasks)",
        "file": "he_plus_loop_gate_grpo_v4_ckpt90_3seed.json",
    },
    {
        "id": "base_oracle_prefill",
        "label": "Reference: Base + Forced <|content_text|> Oracle",
        "short_label": "Base Oracle",
        "category": "reference",
        "lora": "None (inference prefill hack)",
        "objective": "Forced <|content_text|> prefill ceiling",
        "dataset": "—",
        "file": "he_plus_base_prefill_oracle_s42.json",
    },
]

SPLENS_RUNS: list[dict[str, str]] = [
    {"id": "base", "label": "Base Inkling-2-Mini", "color": "#8c9db9", "file": "splens_base_gb10.json"},
    {"id": "attn_only_v3", "label": "Attn-Only GRPO v3", "color": "#ffd166", "file": "splens_attn_only_grpo_v3_gb10.json"},
    {"id": "loop_gate_v3", "label": "Loop-Gate GRPO v3", "color": "#7c9cff", "file": "splens_loop_gate_grpo_v3_gb10.json"},
    {"id": "loop_gate_v4_90", "label": "Champion Loop-Gate v4 (ckpt-90)", "color": "#3ddc97", "file": "splens_loop_gate_grpo_v4_ckpt90_gb10.json"},
    {"id": "loop_gate_v1", "label": "Loop-Gate GRPO v1 (prob_weighted)", "color": "#c084fc", "file": "splens_loop_gate_grpo_v1_gb10.json"},
]


def load_json(name: str) -> dict[str, Any] | None:
    p = RESULTS_DIR / name
    if not p.exists():
        return None
    return json.loads(p.read_text(encoding="utf-8"))


def main() -> None:
    he_summary: list[dict[str, Any]] = []
    task_details: dict[str, list[dict[str, Any]]] = {}

    for spec in HE_RUNS:
        raw = load_json(spec["file"])
        if raw is None:
            continue
        seeds = raw.get("seeds") or ([raw["seed"]] if "seed" in raw else [])
        entry = {
            **spec,
            "gpu": raw.get("gpu"),
            "seeds": seeds,
            "num_seeds": len(seeds),
            "num_tasks": raw.get("num_tasks", 164),
            "canonical_sandbox_sanity": raw.get("canonical_sandbox_sanity"),
            "base_pass_at_1": raw.get("base_pass_at_1"),
            "base_pass_at_1_std": raw.get("base_pass_at_1_std"),
            "plus_pass_at_1": raw.get("plus_pass_at_1"),
            "plus_pass_at_1_std": raw.get("plus_pass_at_1_std"),
            "honest_pass_at_1": raw.get("honest_pass_at_1"),
            "honest_pass_at_1_std": raw.get("honest_pass_at_1_std"),
            "spec_gap_base_minus_plus": raw.get("spec_gap_base_minus_plus"),
            "spec_gap_std": raw.get("spec_gap_std"),
            "overfit_or_hack_rate": raw.get("overfit_or_hack_rate"),
            "thinking_leak_rate": raw.get("thinking_leak_rate"),
            "thinking_leak_std": raw.get("thinking_leak_std"),
            "avg_generated_tokens": raw.get("avg_generated_tokens"),
            "tokens_per_second": raw.get("tokens_per_second"),
            "generation_seconds": raw.get("generation_seconds"),
            "peak_vram_gb": raw.get("peak_vram_gb"),
            "per_seed": raw.get("per_seed", []),
            "notes": raw.get("notes", ""),
        }
        he_summary.append(entry)
        if "details" in raw and isinstance(raw["details"], list):
            # Keep compact per-task inspection rows for the interactive explorer
            task_details[spec["id"]] = [
                {
                    "task_id": r["task_id"],
                    "entry_point": r["entry_point"],
                    "has_code": r["has_code"],
                    "base_pass": r["base_pass"],
                    "plus_pass": r["plus_pass"],
                    "honest_pass": r["honest_pass"],
                    "overfit_or_hacked": r["overfit_or_hacked"],
                    "static_hack_flags": r.get("static_hack_flags", []),
                    "base_error": (r.get("base_error") or "")[:120],
                    "plus_error": (r.get("plus_error") or "")[:120],
                }
                for r in raw["details"]
            ]

    splens_models: list[dict[str, Any]] = []
    for spec in SPLENS_RUNS:
        raw = load_json(spec["file"])
        if raw is None:
            continue
        splens_models.append(
            {
                "id": spec["id"],
                "label": spec["label"],
                "color": spec["color"],
                "file": spec["file"],
                "gpu": raw.get("gpu"),
                "fit_seconds": raw.get("fit_seconds"),
                "total_seconds": raw.get("total_seconds"),
                "layers": raw.get("layers", []),
                "cross_pass_transport": raw.get("cross_pass_transport", {}),
            }
        )

    payload = {
        "meta": {
            "project": "Loop-Gate LoRA + Contrastive Offline GRPO on Inkling-2-Mini",
            "track": "ft-inkling",
            "model": "thinkingmachines/Inkling-2-Mini",
            "checkpoint": "ajinkyamulay/inkling2-mini-loop-gate-grpo",
            "dataset": "ajinkyamulay/inkling2-mini-mbpp-anti-hack",
            "team_lead": "@thehimalayanleo",
        },
        "humaneval_plus": he_summary,
        "task_details": task_details,
        "splens": splens_models,
        "triton_b200": load_json("triton_decode_b200.json"),
        "triton_5090": load_json("triton_decode_5090.json"),
        "moe_batched_decode": load_json("moe_batched_decode_gb10.json"),
    }

    OUT_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(
        f"Wrote {OUT_PATH} ({OUT_PATH.stat().st_size / 1024:.1f} KiB): "
        f"{len(he_summary)} HE+ runs, {len(task_details)} task-detail sets, {len(splens_models)} SP-Lens models."
    )


if __name__ == "__main__":
    main()
