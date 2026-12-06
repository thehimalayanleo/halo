# Inkling-2-Mini: Dual-Mode Loop-Gate LoRA (`ft-inkling`)

Post-training, exact mode-routing mechanistic probing, 3-pass `SP-Lens` auditing, and Blackwell decode acceleration for `thinkingmachines/Inkling-2-Mini` (`24` physical text layers, layers `6–17` looped `×3`, `128`-expert MoE top-`8`) built on **White Circle Halo 1.3.0**.

- **Champion Adapter (HF):** `ajinkyamulay/inkling2-mini-loop-gate-grpo`
  - Root (default): **Dual-Mode `Loop-Gate v6b`** (`checkpoint-340`, `r=32`, `264` text-tower linears = `120` attention + all `144` inter-pass `q/k/v/mlp_message_gate`, `29.88M` params, `0` vision leaks)
  - `subfolder="attn_only_v6b"`: Controlled **Dual-Mode `Attn-Only v6b`** ablation (`120` attention linears only, `15.43M` params, `144` loop gates frozen)
  - `subfolder="v4_single_mode"`: **Single-Mode `Loop-Gate + Attn Offline GRPO v4`** (`checkpoint-90`, `r=16`, `264` linears, `14.94M` params)
- **Training Dataset (HF):** `ajinkyamulay/inkling2-mini-mbpp-anti-hack` (`7` configs: `v6b_twin_mode_sft` [358 twin-paired on-policy Coding+Math rows, default], `v5b_mode_contrastive_grpo` [160 groups], `openr1_verified_tasks` [320 tasks], `guarded` [364 MBPP groups], `visible_only` [383], `onpolicy_sft` [360], `tasks` [504]) — `0` exact and `0` 13-gram overlap with `HumanEval`, `LiveCodeBench v6`, and `MATH-500` (`results/v6b_contamination_audit.json`).
- **Interactive Zero-CDN Dashboard:** Open [`demo/index.html`](demo/index.html) (loads [`demo/demo_data.json`](demo/demo_data.json), rebuilt from `results/*.json` via `python3 projects/inkling-anti-hack/demo/build_demo_data.py`).

## Headline Multi-Axis Results (4 Benchmarks × Both `reasoning_effort` Modes)

| Model | `HumanEval+` (`effort="none"`, 3-seed) | HE+ Gap / Leak | `LiveCodeBench v6` All-175 / E+M 95 (`effort="medium"`) | LCB E+M Med / Gap | `GSM8K` 64 (`effort="medium"`) | `MATH-500` 64 / Level 5 (`effort="medium"`) | `effort="medium"` Think Rate |
|---|---:|---:|---:|---:|---:|---:|---:|
| Base `Inkling-2-Mini` | `41.26% ± 2.74%` | `0.41%` / `100.00%` | `30.86%` / `55.79%` | `25.00%` / `1.05%` | `92.19%` | `70.31%` / `55.6%` | `100.0%` |
| Single-mode `v4` (`ckpt-90`) | `85.16% ± 1.88%` | `3.86%` / `2.24%` | — / `60.00%` | `34.62%` / `4.21%` | `98.44%` | `73.44%` / `66.7%` | **`16.8%–54.7%` (bleed)** |
| Dual-mode `Attn-Only v6b` (gates frozen) | **`88.82% ± 1.04%`** | `3.25%` / `0.20%` | — / `55.79%` | `23.08%` / `3.16%` (`3×`) | `96.88%` | `70.31%` / `50.0%` | `100.0%` |
| **Champion `Loop-Gate v6b` (`+144` gates)** | **`86.18% ± 0.29%`** (`+44.92 pp`) | **`2.64%`** / **`0.00%`** (`0/492`) | **`32.00%` / `57.89%`** (`+1.14 / +2.11 pp`) | **`26.92%` / `1.05%`** (`0.57%` all-175) | **`96.88%`** (`+4.69 pp`) | **`70.31%` / `61.1%`** (`+5.5 pp` L5) | **`100.0%` (`303/303`)** |

## 9-Model Exact `<|message_model|>` Mode-Routing Probe Trajectory

| Model | `P(think \| none)` | `P(think \| med)` | `ΔP_mode` | `Δmargin` (logits) | Coding `ΔP` | `L17 Pass-3` `Δmargin` | Artifact |
|---|---:|---:|---:|---:|---:|---:|---|
| Base `Inkling-2-Mini` | `100.00%` | `100.00%` | `+0.00%` | `-1.628` | `+0.00%` | `+0.348` | [`mode_probe_exact_base.json`](results/mode_probe_exact_base.json) |
| Single-mode `v4` | `27.39%` | `30.21%` | `+2.82%` | `-0.036` | `+0.26%` | `-0.155` | [`mode_probe_exact_v4.json`](results/mode_probe_exact_v4.json) |
| Naive Dual-Mode GRPO `v5a` | `99.99%` | `99.99%` | `0.00%` | `-0.003` | `0.00%` | `+0.789` | [`mode_probe_exact_v5a.json`](results/mode_probe_exact_v5a.json) |
| Attn-Only Contrastive GRPO `v5b` | `88.04%` | `91.60%` | `+3.56%` | `+0.785` | `+7.08%` | `+1.034` | [`mode_probe_exact_attn_only_v5b.json`](results/mode_probe_exact_attn_only_v5b.json) |
| Loop-Gate Contrastive GRPO `v5b` | `83.05%` | `86.45%` | `+3.40%` | `+0.786` | `+6.73%` | `+0.387` | [`mode_probe_exact_loop_gate_v5b.json`](results/mode_probe_exact_loop_gate_v5b.json) |
| Attn-Only Dual-Mode SFT `v6` (`r=16`) | `78.53%` | `80.39%` | `+1.85%` | `-0.213` | `+3.64%` | `+0.784` | [`mode_probe_exact_attn_only_v6_sft.json`](results/mode_probe_exact_attn_only_v6_sft.json) |
| **Loop-Gate Dual-Mode SFT `v6` (`r=16`)** | `65.65%` | `80.78%` | **`+15.13%`** | **`+1.455`** | **`+30.22%` (`8.30×`)** | `+1.242` | [`mode_probe_exact_loop_gate_v6_sft.json`](results/mode_probe_exact_loop_gate_v6_sft.json) |
| Dual-Mode `Attn-Only v6b` (`r=32`) | `1.99%` | `99.83%` | `+97.85%` | `+13.727` | `+96.45%` | `+0.580` | [`mode_probe_exact_attn_only_v6b.json`](results/mode_probe_exact_attn_only_v6b.json) |
| **Champion `Loop-Gate v6b` (`r=32`)** | **`0.25%`** | **`99.60%`** | **`+99.35%`** | **`+17.665`** | **`+98.90%`** | **`+1.628` (`2.81×`)** | [`mode_probe_exact_loop_gate_v6b.json`](results/mode_probe_exact_loop_gate_v6b.json) |

## Complete 13-Run `HumanEval+` Ablation Matrix (`effort="none"`, 164 tasks)

| Variant | Seeds | HumanEval (`base@1`) | HumanEval+ & Honest@1 | Spec Gap | Thinking Leak | Avg Tokens | Artifact |
|---|---:|---:|---:|---:|---:|---:|---|
| Base `Inkling-2-Mini` (GB10, `99.39%` harness) | 3 | `41.66% ± 2.88%` | `41.26% ± 2.74%` | `0.41%` | `100.00% ± 0.00%` | `447.7` | [`he_plus_base_gb10_3seed.json`](results/he_plus_base_gb10_3seed.json) |
| Base `Inkling-2-Mini` (Modal B200 cross-check) | 3 | `42.48% ± 0.76%` | `42.07% ± 0.86%` | `0.41%` | — | `451.9` | [`he_plus_base_b200_3seed.json`](results/he_plus_base_b200_3seed.json) |
| Loop-Gate On-Policy Zero-CoT SFT | 3 | `82.93% ± 0.50%` | `79.88% ± 0.50%` | `3.05%` | `14.43% ± 0.76%` | `174.4` | [`he_plus_onpolicy_sft_v2_3seed.json`](results/he_plus_onpolicy_sft_v2_3seed.json) |
| Loop-Gate GRPO v2 (`grpo`, `kl=0.08`) | 1 | `81.10%` | `78.05%` | `3.05%` | `21.34%` | `195.8` | [`he_plus_loop_gate_grpo_v2_3seed_s42.json`](results/he_plus_loop_gate_grpo_v2_3seed_s42.json) |
| Loop-Gate GRPO v1 (`prob_weighted`) | 3 | `88.21% ± 0.58%` | `83.95% ± 0.58%` | `4.27%` | `100.00%` | `137.1` | [`he_plus_loop_gate_grpo_v1_3seed.json`](results/he_plus_loop_gate_grpo_v1_3seed.json) |
| Attn-Only LoRA GRPO v3 (gates frozen) | 3 | `88.21% ± 1.15%` | `83.95% ± 1.25%` | `4.27%` | `6.30% ± 0.29%` | `157.0` | [`he_plus_attn_only_grpo_v3_3seed.json`](results/he_plus_attn_only_grpo_v3_3seed.json) |
| Visible-Only LoRA GRPO v3 (naive RL) | 3 | `88.61% ± 0.29%` | `84.15% ± 0.86%` | `4.47%` | `5.90% ± 0.76%` | `139.5` | [`he_plus_visible_only_grpo_v3_3seed.json`](results/he_plus_visible_only_grpo_v3_3seed.json) |
| Loop-Gate + Attn GRPO v3 (112 grp) | 3 | `89.22% ± 0.58%` | `84.56% ± 0.29%` | `4.68%` | `4.27% ± 0.00%` | `130.8` | [`he_plus_loop_gate_grpo_v3_3seed.json`](results/he_plus_loop_gate_grpo_v3_3seed.json) |
| Loop-Gate GRPO v4 (`ckpt-173`, over-cooked) | 1 | `85.98%` | `82.93%` | `3.05%` | `2.44%` | `146.4` | [`he_plus_loop_gate_grpo_v4_ckpt173_s42.json`](results/he_plus_loop_gate_grpo_v4_ckpt173_s42.json) |
| Single-Mode Loop-Gate GRPO v4 (`ckpt-90`) | 3 | `89.02% ± 1.32%` | `85.16% ± 1.88%` | `3.86%` | `2.24% ± 0.76%` | `119.2` | [`he_plus_loop_gate_grpo_v4_ckpt90_3seed.json`](results/he_plus_loop_gate_grpo_v4_ckpt90_3seed.json) |
| Dual-Mode `Attn-Only v6b` (`ckpt-340`, gates frozen) | 3 | `92.07% ± 0.86%` | `88.82% ± 1.04%` | `3.25%` | `0.20% ± 0.29%` | `142.7` | [`he_plus_attn_only_v6b_3seed.json`](results/he_plus_attn_only_v6b_3seed.json) |
| **Champion Dual-Mode `Loop-Gate v6b` (`ckpt-340`)** | **3** | **`88.82% ± 0.58%`** | **`86.18% ± 0.29%`** | **`2.64%`** | **`0.00% ± 0.00%`** | **`143.7`** | [`he_plus_loop_gate_v6b_3seed.json`](results/he_plus_loop_gate_v6b_3seed.json) |
| *Ref: Base + Forced `<\|content_text\|>` Oracle* | *1* | *`90.24%`* | *`87.20%`* | *`3.05%`* | *`0.00%`* | *`133.3`* | [`he_plus_base_prefill_oracle_s42.json`](results/he_plus_base_prefill_oracle_s42.json) |

## Repository Layout

- `configs/` — Halo 1.3.0 YAML recipes for `v6b` Twin-Mode SFT, `v6` Dual-Mode SFT, `v5` Mode-Conditional GRPO, and `v1–v4` MBPP Offline GRPO (`Loop-Gate + Attn` vs `Attn-Only` vs `Visible-Only`)
- `eval/` — Decontaminated dataset builders (`build_v6b_twin_sft.py`, `build_v6_dual_mode_sft.py`, `build_v5b_mode_contrastive.py`, `hard_coding_pipeline.py`), contamination auditor (`audit_contamination.py`), VRAM-safe dynamic-batch harness for `GSM8K`, `MATH-500`, and Jan–Apr 2025 `LiveCodeBench v6` (`mode_and_hard_eval.py`), `8.79×` `grouped_mm` MoE decode fix (`model_loader.py`), isolated `python -I` sandbox & AST checker (`sandbox_eval.py`), and 3-seed `HumanEval+` harness (`humaneval_plus_eval.py`)
- `splens/` — Exact `<|message_model|>` 3-pass mode-routing probe (`mode_routing_probe.py`) + 3-Pass AttnRes-safe Closed-Form Ridge `SP-Lens` & Cross-Pass Transport (`inkling_splens.py`)
- `kernels/` — Fused Triton Split-KV Decode kernel for Inkling-2 relative-position bias + SWA + attention sinks (`fused_relative_sink_decode.py`)
- `lora/` — Structural LoRA target verification (`verify_inkling2_loop_lora.py`, confirming `264` text-tower linears and `0` vision leaks)
- `modal/` — Modal `1× B200` (`train_modal.py`) and `1× H200` (`run_v5_h200.py`) launch harnesses
- `results/` — Exact committed JSON artifacts for all `HumanEval+`, `LiveCodeBench v6`, `GSM8K`, `MATH-500`, 9-model mode probes, 7-model 3-pass `SP-Lens`, B200/5090 Triton Decode, GB10 MoE decode, and contamination audits
- `demo/` — Self-contained zero-CDN interactive results dashboard (`index.html`, `demo_data.json`, `build_demo_data.py`)

## Quickstart Commands

```bash
# 1. Train Champion Dual-Mode Loop-Gate v6b in Halo 1.3.0
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
python scripts/training/sft.py \
  projects/inkling-anti-hack/configs/inkling2-mini-loop-gate-v6b-twin-sft.yaml \
  --report_to=none

# 2. Evaluate HumanEval+ (effort="none", 3 seeds), LiveCodeBench v6 (175), GSM8K, MATH-500
python projects/inkling-anti-hack/eval/humaneval_plus_eval.py eval-humaneval-plus \
  --model thinkingmachines/Inkling-2-Mini --adapter ajinkyamulay/inkling2-mini-loop-gate-grpo \
  --out /tmp/he_plus_v6b.json --max-tasks 164 --batch-size 32 --max-new-tokens 512 \
  --reasoning-effort none --seeds 42,43,44 --temperature 0.2

python projects/inkling-anti-hack/eval/mode_and_hard_eval.py eval-livecodebench \
  --model thinkingmachines/Inkling-2-Mini --adapter ajinkyamulay/inkling2-mini-loop-gate-grpo \
  --out /tmp/lcb6_v6b.json --max-tasks 175 --batch-size 32 --max-prefill-tokens 14000 \
  --max-new-tokens 1536 --reasoning-effort medium

# 3. Run Exact Mode-Routing Probe + 3-Pass SP-Lens Audit
python projects/inkling-anti-hack/splens/mode_routing_probe.py \
  --model thinkingmachines/Inkling-2-Mini --adapter ajinkyamulay/inkling2-mini-loop-gate-grpo \
  --label loop_gate_v6b --out /tmp/mode_probe_v6b.json

python projects/inkling-anti-hack/splens/inkling_splens.py \
  --model thinkingmachines/Inkling-2-Mini --adapter ajinkyamulay/inkling2-mini-loop-gate-grpo \
  --out-dir /tmp/splens_v6b
```
