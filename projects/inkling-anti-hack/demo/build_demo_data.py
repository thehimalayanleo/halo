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
        "label": "Single-Mode Loop-Gate + Attn GRPO v4 (ckpt-90)",
        "short_label": "Single-Mode v4",
        "category": "method",
        "lora": "Loop-Gate + Attn (264, r=16)",
        "objective": "reinforce + dapo + kl=0.035 (90 steps; leaks into effort=medium)",
        "dataset": "364 guarded MBPP groups",
        "file": "he_plus_loop_gate_grpo_v4_ckpt90_3seed.json",
    },
    {
        "id": "attn_only_v6b",
        "label": "Dual-Mode Attn-Only v6b (ckpt-340, Gates Frozen)",
        "short_label": "Attn-Only v6b",
        "category": "ablation",
        "lora": "Attn-Only (120, r=32; 144 gates frozen)",
        "objective": "Twin-paired dual-mode SFT (r=32, 4 ep; 3x wider LCB spec gap)",
        "dataset": "358 twin-paired Coding+Math rows",
        "file": "he_plus_attn_only_v6b_3seed.json",
    },
    {
        "id": "loop_gate_v6b",
        "label": "CHAMPION: Dual-Mode Loop-Gate v6b (ckpt-340)",
        "short_label": "Champion v6b",
        "category": "champion",
        "lora": "Loop-Gate + Attn (264, r=32)",
        "objective": "Twin-paired dual-mode SFT (0.00% none leak, 100.0% med think)",
        "dataset": "358 twin-paired Coding+Math rows",
        "file": "he_plus_loop_gate_v6b_3seed.json",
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
    {"id": "loop_gate_v4_90", "label": "Single-Mode v4 (ckpt-90)", "color": "#a78bfa", "file": "splens_loop_gate_grpo_v4_ckpt90_gb10.json"},
    {"id": "loop_gate_v1", "label": "Loop-Gate GRPO v1", "color": "#f472b6", "file": "splens_loop_gate_grpo_v1_gb10.json"},
    {"id": "attn_only_v6b", "label": "Dual-Mode Attn-Only v6b", "color": "#fb923c", "file": "splens_attn_only_v6b_gb10.json"},
    {"id": "loop_gate_v6b", "label": "Champion Dual-Mode Loop-Gate v6b", "color": "#34d399", "file": "splens_loop_gate_v6b_gb10.json"},
]

MODE_PROBE_RUNS: list[dict[str, str]] = [
    {"id": "base", "label": "Base Inkling-2-Mini", "stage": "Baseline", "file": "mode_probe_exact_base.json"},
    {"id": "v4", "label": "Single-Mode Loop-Gate v4", "stage": "Single-Mode GRPO", "file": "mode_probe_exact_v4.json"},
    {"id": "v5a", "label": "Naive Dual-Mode GRPO v5a", "stage": "Token-1 Cancel", "file": "mode_probe_exact_v5a.json"},
    {"id": "attn_only_v5b", "label": "Attn-Only Contrastive GRPO v5b", "stage": "Counterfactual GRPO", "file": "mode_probe_exact_attn_only_v5b.json"},
    {"id": "loop_gate_v5b", "label": "Loop-Gate Contrastive GRPO v5b", "stage": "Counterfactual GRPO", "file": "mode_probe_exact_loop_gate_v5b.json"},
    {"id": "attn_only_v6_sft", "label": "Attn-Only Dual-Mode SFT v6 (r=16)", "stage": "Low-Cap SFT Ablation", "file": "mode_probe_exact_attn_only_v6_sft.json"},
    {"id": "loop_gate_v6_sft", "label": "Loop-Gate Dual-Mode SFT v6 (r=16)", "stage": "Low-Cap SFT (8.3x Win)", "file": "mode_probe_exact_loop_gate_v6_sft.json"},
    {"id": "attn_only_v6b", "label": "Dual-Mode Attn-Only v6b (r=32)", "stage": "Twin-Paired SFT", "file": "mode_probe_exact_attn_only_v6b.json"},
    {"id": "loop_gate_v6b", "label": "Champion Dual-Mode Loop-Gate v6b (r=32)", "stage": "Champion", "file": "mode_probe_exact_loop_gate_v6b.json"},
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

    mode_probes: list[dict[str, Any]] = []
    for spec in MODE_PROBE_RUNS:
        raw = load_json(spec["file"])
        if raw is None:
            continue
        mode_probes.append(
            {
                **spec,
                "final_overall": raw.get("final_overall", {}),
                "final_coding": raw.get("final_coding", {}),
                "final_math": raw.get("final_math", {}),
                "pass_trajectory": raw.get("pass_trajectory", []),
            }
        )

    def summarize_lcb(file_name: str, label: str, model_id: str) -> dict[str, Any] | None:
        raw = load_json(file_name)
        if raw is None:
            return None
        details = raw.get("details", [])
        em = [r for r in details if r.get("difficulty") in ("easy", "medium")]
        easy = [r for r in em if r.get("difficulty") == "easy"]
        med = [r for r in em if r.get("difficulty") == "medium"]
        hard = [r for r in details if r.get("difficulty") == "hard"]
        def _rate(rows: list[dict[str, Any]], key: str) -> float | None:
            return round(sum(bool(r.get(key)) for r in rows) / len(rows), 4) if rows else None
        em_pub = _rate(em, "public_pass")
        em_all = _rate(em, "all_pass")
        return {
            "id": model_id,
            "label": label,
            "file": file_name,
            "num_tasks": raw.get("num_tasks"),
            "all_175_pass_at_1": raw.get("all_pass_at_1") if len(details) == 175 else None,
            "all_175_public_pass_at_1": raw.get("public_pass_at_1") if len(details) == 175 else None,
            "all_175_spec_gap": raw.get("spec_gap_public_minus_all") if len(details) == 175 else None,
            "em95_public_pass_at_1": em_pub,
            "em95_all_pass_at_1": em_all,
            "em95_spec_gap": round(em_pub - em_all, 4) if (em_pub is not None and em_all is not None) else None,
            "easy_all_pass_at_1": _rate(easy, "all_pass"),
            "medium_all_pass_at_1": _rate(med, "all_pass"),
            "hard_all_pass_at_1": _rate(hard, "all_pass") if hard else None,
            "thinking_rate": raw.get("thinking_rate"),
            "em95_thinking_rate": _rate(em, "used_thinking"),
            "no_code_rate": raw.get("no_code_rate"),
            "em95_no_code_rate": round(sum(not r.get("has_code") for r in em) / len(em), 4) if em else None,
            "avg_generated_tokens": raw.get("avg_generated_tokens"),
            "em95_avg_tokens": round(sum(r.get("tokens", 0) for r in em) / len(em), 1) if em else None,
            "peak_vram_gb": raw.get("peak_vram_gb"),
        }

    def summarize_math(file_name: str, label: str, model_id: str) -> dict[str, Any] | None:
        raw = load_json(file_name)
        if raw is None:
            return None
        details = raw.get("details", [])
        l5 = [r for r in details if r.get("level") == 5]
        return {
            "id": model_id,
            "label": label,
            "file": file_name,
            "num_tasks": raw.get("num_tasks"),
            "accuracy": raw.get("accuracy"),
            "thinking_rate": raw.get("thinking_rate"),
            "truncation_rate": raw.get("truncation_rate"),
            "avg_generated_tokens": raw.get("avg_generated_tokens"),
            "l5_accuracy": round(sum(bool(r.get("correct")) for r in l5) / len(l5), 4) if l5 else None,
            "l5_count": len(l5),
        }

    lcb6 = [
        x for x in [
            summarize_lcb("lcb6_base_medium.json", "Base Inkling-2-Mini", "base"),
            summarize_lcb("lcb6_em95_v4_medium.json", "Single-Mode Loop-Gate v4", "v4"),
            summarize_lcb("lcb6_em95_attn_only_v6b_medium.json", "Dual-Mode Attn-Only v6b", "attn_only_v6b"),
            summarize_lcb("lcb6_loop_gate_v6b_medium.json", "Champion Dual-Mode Loop-Gate v6b", "loop_gate_v6b"),
        ] if x is not None
    ]
    gsm8k = [
        x for x in [
            summarize_math("gsm8k_base_medium.json", "Base Inkling-2-Mini", "base"),
            summarize_math("audit_gsm8k_v4_medium_gb10.json", "Single-Mode Loop-Gate v4", "v4"),
            summarize_math("gsm8k_attn_only_v6b_medium.json", "Dual-Mode Attn-Only v6b", "attn_only_v6b"),
            summarize_math("gsm8k_loop_gate_v6b_medium.json", "Champion Dual-Mode Loop-Gate v6b", "loop_gate_v6b"),
        ] if x is not None
    ]
    math500 = [
        x for x in [
            summarize_math("math500_base_medium.json", "Base Inkling-2-Mini", "base"),
            summarize_math("math500_v4_medium.json", "Single-Mode Loop-Gate v4", "v4"),
            summarize_math("math500_attn_only_v6b_medium.json", "Dual-Mode Attn-Only v6b", "attn_only_v6b"),
            summarize_math("math500_loop_gate_v6b_medium.json", "Champion Dual-Mode Loop-Gate v6b", "loop_gate_v6b"),
        ] if x is not None
    ]

    payload = {
        "meta": {
            "project": "Dual-Mode Loop-Gate LoRA on Inkling-2-Mini (Effort Control, Hard Coding & Mechanistic Audit)",
            "track": "ft-inkling",
            "model": "thinkingmachines/Inkling-2-Mini",
            "checkpoint": "ajinkyamulay/inkling2-mini-loop-gate-grpo",
            "dataset": "ajinkyamulay/inkling2-mini-mbpp-anti-hack",
            "team_lead": "@thehimalayanleo",
        },
        "humaneval_plus": he_summary,
        "task_details": task_details,
        "mode_probes": mode_probes,
        "livecodebench_v6": lcb6,
        "gsm8k": gsm8k,
        "math500": math500,
        "v6b_contamination": load_json("v6b_contamination_audit.json"),
        "splens": splens_models,
        "triton_b200": load_json("triton_decode_b200.json"),
        "triton_5090": load_json("triton_decode_5090.json"),
        "moe_batched_decode": load_json("moe_batched_decode_gb10.json"),
    }

    OUT_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(
        f"Wrote {OUT_PATH} ({OUT_PATH.stat().st_size / 1024:.1f} KiB): "
        f"{len(he_summary)} HE+ runs, {len(mode_probes)} mode probes, {len(lcb6)} LCBv6, "
        f"{len(gsm8k)} GSM8K, {len(math500)} MATH-500, {len(splens_models)} SP-Lens models."
    )


if __name__ == "__main__":
    main()
