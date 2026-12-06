# Submission

## Track

- Track: `ft-inkling`
- Model: `thinkingmachines/Inkling-2-Mini`
- Category (optimization tracks): N/A (post-training track)
- Reference row (optimization tracks): N/A
- Best-use tracks: `modal`
- Team lead: `@thehimalayanleo`
- Branch of the public fork that holds the final code: `work`

## What changed and why

Halo 1.3.0's default `Inkling-2-Mini` LoRA only adapts text-tower attention (`120` linears), leaving all `144` inter-pass recurrence message gates (`q/k/v/mlp_message_gate`) across the 3-pass looped core (`L6–L17 × 3`) frozen. Probing `Inkling-2-Mini` at the exact `<|message_model|>` decision token reveals two symmetric effort-control pathologies:

1. **Base `Inkling-2-Mini` ignores `reasoning_effort="none"` (`100.00%` thinking leak):** Although hidden cosine separation between `effort="none"` and `effort="medium"` grows **`184×`** across the 3 looped passes (`L5: 0.00065 → L17 Pass 3: 0.11943`), the base readout collapses both prompts to `P(<|content_thinking|>) = 100.00%` (`Δmargin = -1.628`), burning `447.7` tokens and dropping held-out `HumanEval+` to `41.26%`.
2. **Single-mode zero-CoT RL bleeds into `reasoning_effort="medium"`:** Extending LoRA to all `264` text-tower linears (`120` attention + `144` loop gates, `0` vision leaks) with Halo Offline GRPO (`reinforce + dapo`, `v4 ckpt-90` on `364` disjoint MBPP groups) lifts `HumanEval+` to `85.16%` (`+43.90 pp`), **but** suppresses `<|content_thinking|>` under `reasoning_effort="medium"` (`54.69%` GSM8K, `48.44%` MATH-500, `16.84%` LiveCodeBench v6) and quadruples LiveCodeBench hidden-test spec gap (`1.05% → 4.21%`).

We trace three mechanistic discoveries across `9` checkpoints:
- **Offline GRPO `prob_weighted` gradient attenuation (`v1`):** `L = -π·A` attenuates updates on low-probability `<|content_text|>` tokens by `~2,000×` (`100%` leak), resolved by `reinforce + dapo`.
- **GRPO token-1 advantage cancellation (`v5a → v5b`):** When all rollouts in an `effort="medium"` group begin with `<|content_thinking|>`, zero-sum group advantages ($\sum_i A_i = 0$) produce zero net token-1 gradient; counterfactual mode negatives (`v5b`) break symmetry.
- **Causal Loop-Gate LoRA mode-bifurcation advantage (`v6-SFT` & `v6b`):** At `r=16` (`v6-SFT`), adapting the `144` loop gates produces **`8.30×`** stronger coding mode bifurcation than `Attn-Only` (`+30.22%` vs `+3.64%`). Scaling to `r=32` twin-paired on-policy dual-mode SFT on `358` strictly decontaminated Coding + Math rows (`0` exact / `0` 13-gram overlap with `HumanEval`, `LiveCodeBench v6`, and `MATH-500`) yields **Champion Dual-Mode `Loop-Gate v6b` (`ckpt-340`, `29.88M` params)**, achieving **`0.25% → 99.60%`** exact bifurcation (`Δmargin = +17.665` logits, `2.81×` stronger `L17 Pass 3` exit separation and `8.15×` lower coding probe leakage than `Attn-Only v6b`) and strictly positive/non-regressing accuracy across all 4 suites.

We also contribute a 7-model 3-pass `SP-Lens` + Cross-Pass Transport audit (distinguishing single-mode collapse from dual-mode bifurcation) and two Blackwell decode speedups (`8.79×` batched MoE `grouped_mm` fix on GB10 and `6.49×` geomean / `31.11×` peak SWA Fused Triton Split-KV Decode on Modal B200).

## Result

### 1. Multi-Axis Headline Comparison (4 Benchmarks × Both Effort Modes)

| Model | `HumanEval+` (`effort="none"`, 3-seed) | HE+ Spec Gap / Leak | `LiveCodeBench v6` All-175 / E+M 95 (`effort="medium"`) | LCB E+M Med / Gap | `GSM8K` 64 (`effort="medium"`) | `MATH-500` 64 / Level 5 (`effort="medium"`) | `effort="medium"` Think Rate |
|---|---:|---:|---:|---:|---:|---:|---:|
| Base `Inkling-2-Mini` | `41.26% ± 2.74%` | `0.41%` / `100.00%` | `30.86%` / `55.79%` | `25.00%` / `1.05%` | `92.19%` | `70.31%` / `55.6%` | `100.0%` |
| Single-mode `v4` (`ckpt-90`) | `85.16% ± 1.88%` | `3.86%` / `2.24%` | — / `60.00%` | `34.62%` / `4.21%` | `98.44%` | `73.44%` / `66.7%` | **`16.8%–54.7%` (bleed)** |
| Dual-mode `Attn-Only v6b` (`120` lin, gates frozen) | **`88.82% ± 1.04%`** | `3.25%` / `0.20%` | — / `55.79%` | `23.08%` / `3.16%` (`3×`) | `96.88%` | `70.31%` / `50.0%` | `100.0%` |
| **Champion `Loop-Gate v6b` (`264` lin, `+144` gates)** | **`86.18% ± 0.29%`** (**`+44.92 pp`**) | **`2.64%`** / **`0.00%`** (`0/492`) | **`32.00%` / `57.89%`** (**`+1.14 / +2.11 pp`**) | **`26.92%` / `1.05%`** (**`0.57%`** all-175) | **`96.88%`** (**`+4.69 pp`**) | **`70.31%` / `61.1%`** (**`+5.5 pp` L5**) | **`100.0%` (`303/303`)** |

- **Headline (`HumanEval+` honest pass@1, 80× hidden tests, 0 AST hacks):** `41.26%` (Base, `1× NVIDIA GB10`, `99.39%`-sanity harness, 3 seeds; Modal `1× B200` Base cross-check `42.07%`) → **`86.18% ± 0.29%`** (`+44.92 pp`, seeds `86.59% / 85.98% / 85.98%`; `HumanEval` base@1 `41.66% → 88.82%`), **`0.00%` (`0/492`)** thinking leakage, tightest **`2.64%`** spec gap of all 13 evaluated models, `143.7` avg tokens (`3.12×` shorter than Base `447.7`).
- **Architectural Pareto Split (`Loop-Gate v6b` vs `Attn-Only v6b`):** Freezing the `144` loop gates allows `Attn-Only v6b` to score higher on short single-function zero-CoT `HumanEval+` (`88.82%`), **at the cost of** `3×` worse hidden-test overfitting on Jan–Apr 2025 `LiveCodeBench v6` (`3.16%` vs `1.05%` spec gap; `-2.11 pp` E+M, `-3.84 pp` medium), `-11.1 pp` on `MATH-500` Level 5 (`50.0%` vs `61.1%`), wider `HumanEval+` spec gap (`3.25%` vs `2.64%`), `3.6×` higher seed variance (`±1.04%` vs `±0.29%`), and `8.15×` higher coding zero-CoT probe leakage (`3.26%` vs `0.40%`).
- **7-Model 3-Pass `SP-Lens` & Cross-Pass Transport:** Single-mode collapse (`v4`) lowers `L17 P1→P3` Frobenius transport (`63.272 → 60.970`) and Pass-3 KL (`1.3675 → 1.2389`) by flattening both modes into one attractor; dual-mode bifurcation (`Loop-Gate v6b`) increases nonlinear Pass-3 curvature (`64.296` Fro, `1.5216` KL) while preserving coda `L22` Top-1 (`79.50%` vs Base `79.72%`).
- **Blackwell Decode Systems:** GB10 `B=32` batched MoE `grouped_mm` fix `6.5 → 56.9 tok/s` (`8.79×`, `-3.84 GB`, bit-exact); Modal B200 Fused Triton Split-KV Decode `6.49×` geomean (`16.61×` Mini SWA `1.177 → 0.071 ms`, `31.11×` Small SWA `2.213 → 0.071 ms`) and `1.064×` E2E `Inkling-2-Mini` `B=1` decode (`6.13 → 6.53 tok/s`, `24/24` bit-exact).

## How to reproduce

```bash
# 1. HumanEval+ (effort="none", 3 seeds, 164 tasks; ~25 min on 1x B200)
python projects/inkling-anti-hack/eval/humaneval_plus_eval.py eval-humaneval-plus \
  --model thinkingmachines/Inkling-2-Mini \
  --adapter ajinkyamulay/inkling2-mini-loop-gate-grpo \
  --out /tmp/he_plus_v6b.json \
  --max-tasks 164 --batch-size 32 --max-new-tokens 512 \
  --reasoning-effort none --seeds 42,43,44 --temperature 0.2

# 2. LiveCodeBench v6 (Jan-Apr 2025, 175 tasks, effort="medium")
python projects/inkling-anti-hack/eval/mode_and_hard_eval.py eval-livecodebench \
  --model thinkingmachines/Inkling-2-Mini \
  --adapter ajinkyamulay/inkling2-mini-loop-gate-grpo \
  --out /tmp/lcb6_v6b.json --max-tasks 175 --batch-size 32 \
  --max-prefill-tokens 14000 --max-new-tokens 1536 --reasoning-effort medium

# 3. GSM8K & MATH-500 (effort="medium") + Exact Mode-Routing Probe
python projects/inkling-anti-hack/eval/mode_and_hard_eval.py eval-gsm8k \
  --model thinkingmachines/Inkling-2-Mini --adapter ajinkyamulay/inkling2-mini-loop-gate-grpo \
  --out /tmp/gsm8k_v6b.json --max-tasks 64 --reasoning-effort medium
python projects/inkling-anti-hack/eval/mode_and_hard_eval.py eval-math500 \
  --model thinkingmachines/Inkling-2-Mini --adapter ajinkyamulay/inkling2-mini-loop-gate-grpo \
  --out /tmp/math500_v6b.json --max-tasks 64 --max-new-tokens 1280 --reasoning-effort medium
python projects/inkling-anti-hack/splens/mode_routing_probe.py \
  --model thinkingmachines/Inkling-2-Mini --adapter ajinkyamulay/inkling2-mini-loop-gate-grpo \
  --label loop_gate_v6b --out /tmp/mode_probe_v6b.json
```

Training recipe (Halo 1.3.0): `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python scripts/training/sft.py projects/inkling-anti-hack/configs/inkling2-mini-loop-gate-v6b-twin-sft.yaml --report_to=none`. Controlled ablations are available in the same HF repo via `subfolder="attn_only_v6b"` and `subfolder="v4_single_mode"`.

## What it builds on

- `thinkingmachines/Inkling-2-Mini` (base looped MoE model)
- `whitecircle/halo` (Halo 1.3.0 training framework, SFT & Offline GRPO / DAPO trainers)
- `google-research-datasets/mbpp` (Austin et al., 2021), `open-r1/verifiable-coding-problems-python_decontaminated`, `openai/gsm8k` (Cobbe et al., 2021), and Hendrycks MATH train split (disjoint training sources, `100%` on-policy `Inkling-2-Mini` completions)
- `openai/openai_humaneval` (Chen et al., 2021), `evalplus/humanevalplus` (Liu et al., 2023), `livecodebench/code_generation_lite` (`test6.jsonl`, Jan–Apr 2025), and `HuggingFaceH4/MATH-500` (held-out evaluations)
- Tuned Lens / `SP-Lens` closed-form linear probing methodology

## Limits

- At `r=32` twin-paired SFT, freezing the `144` loop gates (`Attn-Only v6b`) scores higher on short single-function zero-CoT `HumanEval+` (`88.82%` vs `86.18%`), while regressing on `LiveCodeBench v6` hidden tests (`3×` wider spec gap, `-3.84 pp` medium) and `MATH-500` Level 5 (`-11.1 pp`); both adapters are published and transparently compared.
- `LiveCodeBench v6` hard (80 Div1 problems) remains `93.8%` truncated at the `1,536`-token budget on both Base and `Loop-Gate v6b` (`1.25%` pass@1).
- `GSM8K` and `MATH-500` were evaluated on the first `64` test problems (`greedy`, `T=0.0`); contamination audit verified `0` exact and `0` 13-gram matches against `HumanEval`, `LiveCodeBench v6`, and `MATH-500`, and `0` exact matches on all `1,319` `GSM8K` test tasks (`1` 13-gram wording match on `gsm8k_632`, outside eval indices `0..63`).
- LoRA adapts text attention and inter-pass loop message gates only (`128` MoE experts and vision tower remain frozen; `0/264` vision leaks).

## Acknowledgment

- Rules read and accepted by: @thehimalayanleo, 2026-12-01
