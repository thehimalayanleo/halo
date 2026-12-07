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

**One-sentence thesis:** With `358` strictly decontaminated, `100%` on-policy twin-paired SFT examples in Halo 1.3.0, we teach `thinkingmachines/Inkling-2-Mini` a native `reasoning_effort` switch — achieving **`108/128` (`84.38%`)** `both_modes_correct_and_compliant` with `Attn-Only v6b` (`15.43M` params) versus **`102/128` (`79.69%`)** for a zero-training serving-side prefill policy (`+4.69 pp`, `p = 0.286`; prefill `none` compliance assumed from its forced opening prefix) and **`0/128` (`0.00%`, `p < 1e-6`)** for unprefilled base, while matching or exceeding the `87.20%` forced-prefix oracle on `HumanEval+` at **`4.6×` fewer tokens** (`158.7` vs `730.8` tok; `Loop-Gate v6b` `4.9×`, prefill policy `139.3` tok) than a `2,048`-token unprefilled base control (`90.62%`, `100%` leak).

As documented in `Inkling-2-Mini`'s model card, minimum reasoning effort (`reasoning_effort="none"`) can still emit `<|content_thinking|>` (`100.0%` of prompts in our unprefilled runs). Conversely, naive single-mode zero-CoT RL (`v4` Offline GRPO, preserved in `v4_single_mode/`) suppresses thinking at `none` (`85.16%` `HumanEval+`) **but bleeds thinking suppression into `effort="medium"`** (`54.69%` GSM8K, `48.44%` MATH-500, `16.84%` LiveCodeBench v6).

We construct `v6b_twin_mode_sft.jsonl` (`358` weighted on-policy rows generated strictly by `Inkling-2-Mini` itself across disjoint `MBPP`, `Open-R1`, `GSM8K-train`, and `MATH-train L3–5`; `0` exact and `0` 13-gram overlap with `HumanEval`, `LiveCodeBench v6`, and `MATH-500`) pairing identical prompts across `effort="none"` and `effort="medium"`, and train both `Attn-Only v6b` (`120` attention linears, `15.43M` params) and `Loop-Gate v6b` (`264` linears including all `144` inter-pass `q/k/v/mlp_message_gate` projections, `29.88M` params, `0` vision leaks) in Halo 1.3.0 SFT. *(Note: the HuggingFace repo slug `ajinkyamulay/inkling2-mini-loop-gate-grpo` reflects our earlier Offline GRPO lineage; both `v6b` dual-mode adapters are Twin-Paired **SFT**.)*

## Result

### 1. Primary Evaluation: 128 Identical Prompts × Both Effort Modes (`paired_two_mode_gb10.json`)

Evaluated on identical `1× NVIDIA GB10` hardware (`greedy`, `T=0.0`) across **`64` `HumanEval+` (`0..63`) + `64` fresh `GSM8K` (`64..127`)** under **both** `reasoning_effort="none"` (`512` tok) and `reasoning_effort="medium"` (`1024` tok):

| Policy / Adapter | **Both Correct & Compliant** | `none` Acc / Comp / Avg Tok | `medium` Acc / Comp / Avg Tok | Coding Both (64) | Math Both (64) |
|---|---:|---:|---:|---:|---:|
| Base `Inkling-2-Mini` (unprefilled) | `0.00%` (`62.50%` raw) | `63.28%` / `0.0%` / `374.4` | `84.38%` / `100.0%` / `503.3` | `0.00%` | `0.00%` |
| *Base + Serving-Side Prefill Policy (zero training)* | *`79.69%`* | *`91.41%` / `100.0%` / `144.8`* | *`84.38%` / `100.0%` / `503.3`* | *`78.12%`* | *`81.25%`* |
| **Dual-Mode `Attn-Only v6b` (`15.43M` params)** | **`84.38%`** (`+4.69 pp` vs prefill) | **`92.97%` / `100.0%` / `150.5`** | **`87.50%` / `99.2%` / `473.8`** | **`79.69%`** | **`89.06%`** |
| Dual-Mode `Loop-Gate v6b` (`29.88M` params) | `82.03%` (`+2.34 pp` vs prefill) | `92.19%` / `100.0%` / `149.8` | `86.72%` / `99.2%` / `474.5` | `79.69%` | `84.38%` |
| **Causal Ablation: `Loop-Gate v6b` (144 Gates Zeroed)** | **`85.16%`** (`+3.12 pp` vs full LG) | **`94.53%` / `100.0%` / `154.0`** | **`87.50%` / `99.2%` / `470.4`** | **`79.69%`** | **`90.62%`** |

- **Paired statistics (`n=128`, 10,000-resample bootstrap 95% CI, two-sided exact McNemar):**
  - `Attn-Only v6b` vs unprefilled Base: **`+84.38 pp`** `both_modes_correct_and_compliant` (95% CI `[+78.12, +90.62]`, `+108 / -0`, `p < 1e-6`); raw `both_modes_correct`: **`+22.66 pp`** (`62.50% → 85.16%`, `p < 1e-6`).
  - `Attn-Only v6b` vs Serving-Side Prefill Policy: **`+4.69 pp`** (`79.69% → 84.38%`, 95% CI `[-2.34, +11.72]`, `+14 / -8`, `p = 0.286`); `effort="medium"` accuracy: `+3.12 pp` (`84.38% → 87.50%`, `p = 0.503`) at `-29.5` fewer avg tokens (`503.3 → 473.8`).
  - **2,048-token unprefilled Base control (`64` coding prompts, `effort="none"`):** reaches `90.62%` `HumanEval+` pass@1, **but** still leaks thinking on `100.0%` of prompts and burns **`730.8` avg tokens** (`4.6×` longer than `Attn-Only v6b`'s `158.7` tok at `93.75%`, `4.9×` longer than `Loop-Gate v6b`'s `148.6` tok at `95.31%`; the zero-training prefill policy uses a comparable `139.3` tok at `95.31%`).
  - **Causal gate-zeroing finding:** Zeroing ONLY the `144` `*_message_gate` `lora_B` tensors inside `Loop-Gate v6b` at inference keeps `100.0%` `none` compliance and scores **`109/128` (`85.16%`)** (`+3.12 pp` vs full `Loop-Gate v6b`, `p = 0.388`; `+0.78 pp` vs `Attn-Only v6b`, `p = 1.000`; `+5.47 pp` vs prefill policy, `p = 0.143`). This shows the learned gate deltas were dispensable at inference on this suite while attention LoRA carries the routing switch. (Note: `base_prefill_policy`'s `100.0%` `none` compliance is assumed from its forced `<|message_model|><|content_text|>` prefix without re-parsing for late thinking tags.)

### 2. Full 3-Seed `HumanEval+` (164 tasks, `effort="none"`, 512 tok, `99.39%` canonical sanity) & `effort="medium"` Non-Regression Suites

- **`HumanEval+` (`effort="none"`, seeds `42, 43, 44`, `T=0.2`, `0` AST hacks):**
  - Unprefilled Base (`GB10`): `41.26% ± 2.74%` (`100.0%` leak, `447.7` tok)
  - *Forced-prefix Base oracle (1 seed, `s42`, zero training):* **`87.20%`** (`0.0%` leak, `133.3` tok)
  - **`Attn-Only v6b` (`15.43M` params):** **`88.82% ± 1.04%`** (`92.07%` HumanEval, `0.20%` leak `1/492`, `142.7` tok)
  - **`Loop-Gate v6b` (`29.88M` params):** **`86.18% ± 0.29%`** (`88.82%` HumanEval, `0.00%` leak `0/492`, `143.7` tok)
- **Separate `effort="medium"` checks (greedy `T=0.0`, no detected regression vs Base; all diffs within paired sampling noise):**
  - `LiveCodeBench v6` (`test6.jsonl`, Jan–Apr 2025, `1536` tok, up to 25 private tests/task): Base (H200) `30.86%` (`54/175`, `63.4%` `no_code`) vs `Loop-Gate v6b` (GB10) `32.00%` (`56/175`, `+5 / -3`, `p = 0.727`, `100.0%` think); `easy+medium` (95): Base `55.79%`, `Attn-Only v6b` `55.79%`, `Loop-Gate v6b` `57.89%` (`+3 / -1` vs AO, `p = 0.625`).
  - `GSM8K` (`0..63`): Base `92.19%` (`59/64`) vs `Attn-Only v6b` `96.88%` (`62/64`) & `Loop-Gate v6b` `96.88%` (`62/64`, `+3 / -0`, `p = 0.250`), both `100.0%` think (vs single-mode `v4`'s `54.69%` think bleed).
  - `MATH-500` (`0..63`): Base `70.31%` (`45/64`), `Attn-Only v6b` `70.31%` (`45/64`), `Loop-Gate v6b` `70.31%` (`45/64`, `+3 / -3`, `p = 1.000`), all `100.0%` think (vs `v4`'s `48.44%` think bleed).

### 3. Appendix Highlights (Full Artifacts in `projects/inkling-anti-hack/results/` & `demo/index.html`)
- **GRPO Diagnostics (`v1–v5b`):** Identified `~2,000×` `prob_weighted` gradient attenuation (`v1`, `100%` leak) and GRPO token-1 advantage cancellation (`v5a`, `ΔP = 0.00%`).
- **7-Model 3-Pass `SP-Lens` & 9-Model Exact `<|message_model|>` Mode Probe:** Distinguishes single-mode collapse (`v4` lower transport norm `63.27 → 60.97`) from dual-mode bifurcation (`Loop-Gate v6b` `0.25% → 99.60%`, `Attn-Only v6b` `1.99% → 99.83%`).
- **Blackwell Decode Systems:** `8.79×` batched MoE `grouped_mm` decode fix on GB10 (`6.5 → 56.9 tok/s`, bit-exact) and `6.49×` geomean / `31.11×` peak SWA Fused Triton Split-KV Decode on Modal B200.

## How to reproduce

```bash
# 1. Train Dual-Mode Attn-Only v6b (loads directly from HuggingFace dataset)
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
python scripts/training/sft.py \
  projects/inkling-anti-hack/configs/inkling2-mini-attn-only-v6b-twin-sft.yaml \
  --report_to=none

# 2. Run the exact 5-policy Paired Two-Mode & Causal Gate-Zeroing Evaluation
python projects/inkling-anti-hack/eval/paired_two_mode_eval.py \
  --model thinkingmachines/Inkling-2-Mini \
  --adapter-repo ajinkyamulay/inkling2-mini-loop-gate-grpo \
  --attn-only-subfolder attn_only_v6b \
  --n-code 64 --n-math 64 --math-offset 64 \
  --batch-size 32 --max-prefill-tokens 14000 \
  --out /tmp/paired_two_mode.json
```

Needs `1` GPU (`GB10`, recorded `31,505.4s` ≈ `525` minutes for all 5 policies + 2,048-tok control). Both `Attn-Only v6b` (`subfolder="attn_only_v6b"`) and `Loop-Gate v6b` (root) are in `ajinkyamulay/inkling2-mini-loop-gate-grpo`; single-mode `v4` is preserved in `subfolder="v4_single_mode"`.

## What it builds on

- `thinkingmachines/Inkling-2-Mini` (base looped MoE model)
- `whitecircle/halo` (Halo 1.3.0 training framework, SFT & Offline GRPO / DAPO trainers)
- `google-research-datasets/mbpp` (Austin et al., 2021), `open-r1/verifiable-coding-problems-python_decontaminated`, `openai/gsm8k` (Cobbe et al., 2021), and Hendrycks MATH train split (`100%` on-policy `Inkling-2-Mini` completions)
- `openai/openai_humaneval` (Chen et al., 2021), `evalplus/humanevalplus` (Liu et al., 2023), `livecodebench/code_generation_lite` (`test6.jsonl`, Jan–Apr 2025), and `HuggingFaceH4/MATH-500`
- Tuned Lens / `SP-Lens` closed-form linear probing methodology

## Limits

- The zero-training forced-prefix policy already achieves `87.20%` (1-seed `HumanEval+`) and `79.69%` (`128`-prompt paired suite); our adapters deliver native learned effort control without serving-side prefix hacks and edge past the prefill policy by `+4.69 pp` (`p = 0.286`), rather than creating `+45 pp` of new coding intelligence.
- On our causal gate-zeroing test, zeroing the `144` loop-gate deltas in `Loop-Gate v6b` improved paired accuracy (`82.03% → 85.16%`, `p = 0.388`) with identical `100.0%` `none` compliance; `Attn-Only v6b` (`15.43M` params) is therefore the cleaner, stronger adapter at `r=32`.
- Secondary `effort="medium"` differences (`LiveCodeBench v6` `56 vs 54`, `GSM8K 0..63` `62 vs 59`, `MATH-500 0..63` `45 vs 45`) are not statistically significant and demonstrate non-regression rather than a proven reasoning leap. `LiveCodeBench v6` caps private tests at `25` per task and `63.4%` of tasks hit the `1,536`-token cap on both Base (H200) and `Loop-Gate v6b` (GB10).
- Training dataset `v6b_twin_mode_sft.jsonl` (`358` weighted rows, including duplicated twin pairs) has `0` exact and `0` 13-gram matches against `HumanEval`, `LiveCodeBench v6`, and `MATH-500`, and `0` exact matches on `GSM8K` test (`1` 13-gram wording match at `gsm8k_632`, outside both `0..63` and `64..127` eval slices).

## Acknowledgment

- Rules read and accepted by: @thehimalayanleo, 2026-12-01
