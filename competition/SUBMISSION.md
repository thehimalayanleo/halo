# Submission

## Track

- Track: `ft-inkling` · Model: `thinkingmachines/Inkling-2-Mini`
- Best-use tracks: `modal`
- Team lead: `@thehimalayanleo` · Public fork branch: `work`

## What changed and why

With `358` weighted, prompt-text-audited, `100%` on-policy twin-paired SFT rows in Halo 1.3.0 (`ajinkyamulay/inkling2-mini-mbpp-anti-hack`, rev `47ac2e1b`), we teach `thinkingmachines/Inkling-2-Mini` native `reasoning_effort` control that matches a serving-side prefill policy without serving-side prefix hacks.

On unprefilled `reasoning_effort="none"`, `Inkling-2-Mini` emits `<|content_thinking|>` on `100%` of prompts, while naive single-mode zero-CoT RL (`v4` Offline GRPO, preserved in `v4_single_mode/`) suppresses thinking at `none` but bleeds suppression into `effort="medium"` (`16.8%–54.7%`). Pairing identical prompts across `effort="none"` and `effort="medium"` in Halo SFT trains two dual-mode adapters (`ajinkyamulay/inkling2-mini-loop-gate-grpo`, rev `429ecda2`): **`Attn-Only v6b`** (`120` attention linears, `15.43M` params, `subfolder="attn_only_v6b"`) and **`Loop-Gate v6b`** (`264` linears including `144` inter-pass message gates, `29.88M` params, root).

## Result

### 1. Primary Paired Two-Mode Suite (`128` Identical Prompts, `paired_two_mode_gb10.json`)

Evaluated on `1× NVIDIA GB10` (`T=0.0`, `seed=42`) across `64` `HumanEval+` (`0..63`) + `64` fresh `GSM8K` (`64..127`) under **both** `effort="none"` (`512` tok) and `effort="medium"` (`1024` tok):

| Policy / Adapter | **Both Correct & Compliant** | Raw Both Correct | `none` Comp | `medium` Acc |
|---|---:|---:|---:|---:|
| Base `Inkling-2-Mini` (unprefilled) | `0.00%` (`0/128`) | `62.50%` | `0.0%` | `84.38%` |
| *Base + Serving-Side Prefill Policy (zero training)* | *`79.69%` (`102/128`)* | *`79.69%`* | *`100.0%` (`0/128` parsed leaks)* | *`84.38%`* |
| **Dual-Mode `Attn-Only v6b` (`15.43M` params)** | **`84.38%` (`108/128`)** | **`85.16%`** | **`100.0%`** | **`87.50%`** (`-29.5` tok) |
| Dual-Mode `Loop-Gate v6b` (`29.88M` params) | `82.03%` (`105/128`) | `82.81%` | `100.0%` | `86.72%` |
| **Causal Ablation: `Loop-Gate v6b` (144 Gates Zeroed)** | **`85.16%` (`109/128`)** | **`85.94%`** | **`100.0%`** | **`87.50%`** |

- `Attn-Only v6b` vs Serving-Side Prefill Policy: **`+4.69 pp`** (95% CI `[-2.34, +11.72]`, McNemar `p = 0.286`); vs unprefilled Base: **`+84.38 pp`** (`p < 1e-6`; raw both-correct `+22.66 pp`, `p < 1e-6`).
- **2,048-tok unprefilled Base control (`64` coding prompts, `effort="none"`):** `90.62%` pass@1, `100%` thinking leak, `730.8` avg tok (`4.6×` longer than `Attn-Only v6b`'s `158.7` tok at `93.75%`; prefill uses `139.3` tok).
- **Causal inference-time gate-zeroing:** Zeroing the `144` `*_message_gate` `lora_B` tensors in `Loop-Gate v6b` preserves `100.0%` `none` compliance and scores `109/128` (`85.16%`; vs full LG `p = 0.388`; vs `Attn-Only v6b` `+0.78 pp`, `p = 1.000`; vs prefill `+5.47 pp`, `p = 0.143`), showing learned gate deltas were dispensable at inference on this suite while attention LoRA carries the routing switch.

### 2. Secondary Suites (`HumanEval+` 3-Seed & `effort="medium"` Checks)

- **`HumanEval+` 3-seed (`164` tasks, `effort="none"`, `512` tok, `T=0.2`, `99.39%` canonical sanity):** Base `41.26%` → `Attn-Only v6b` **`88.82%`** (`0.20%` leak), `Loop-Gate v6b` **`86.18%`** (`0/492` leaks); 1-seed forced-prefix oracle `87.20%`.
- **No detected regression on `effort="medium"`:** `LiveCodeBench v6` (`test6.jsonl`, `1536` tok, up to 25 private tests): Base (H200) `30.86%` (`54/175`) vs `Loop-Gate v6b` (GB10) `32.00%` (`56/175`, `p = 0.727`); `GSM8K 0..63`: `59/64 → 62/64` (`p = 0.250`); `MATH-500 0..63`: `45/64 → 45/64` (`p = 1.000`). Exact `<|message_model|>` mode-routing `ΔP`: Base `0.00%` → `Loop-Gate v6b` `99.35%` (`0.25% → 99.60%`, `Attn-Only v6b` `1.99% → 99.83%`).

## How to reproduce

```bash
# Train Dual-Mode Attn-Only v6b
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
python scripts/training/sft.py projects/inkling-anti-hack/configs/inkling2-mini-attn-only-v6b-twin-sft.yaml --report_to=none

# Evaluate all 5 policies (or pass --policies base,base_prefill_policy,attn_only_v6b)
python projects/inkling-anti-hack/eval/paired_two_mode_eval.py \
  --model thinkingmachines/Inkling-2-Mini \
  --adapter-repo ajinkyamulay/inkling2-mini-loop-gate-grpo \
  --adapter-revision 429ecda233d7dd970ea0c0d9fe5527dd848bf809 \
  --attn-only-subfolder attn_only_v6b --seed 42 \
  --n-code 64 --n-math 64 --math-offset 64 \
  --batch-size 32 --max-prefill-tokens 14000 --out /tmp/paired_two_mode.json
```

Needs `1` GPU (`GB10`, `525` min for all 5 policies + 2,048-tok control).

## What it builds on

- `thinkingmachines/Inkling-2-Mini`, `whitecircle/halo` (Halo 1.3.0), `mbpp`, `open-r1/verifiable-coding-problems-python_decontaminated`, `openai/gsm8k`, Hendrycks MATH, `openai_humaneval`/`humanevalplus`, `livecodebench/code_generation_lite`, `MATH-500`, and Tuned Lens / `SP-Lens`.

## Limits

- The zero-training prefill policy already achieves `79.69%` (`102/128`) paired and `87.20%` (1-seed `HumanEval+`); our `+4.69 pp` paired edge (`p = 0.286`) is within sampling noise.
- Secondary `effort="medium"` differences are within single-seed noise and establish no detected regression on the tested slices (`LiveCodeBench v6` has `111/175` = `63.4%` no-code rows on both models, with `116/175` base and `117/175` loop-gate hitting the `1,536`-tok cap; Base ran on H200, Loop-Gate v6b on GB10).
- Prompt-text audit on `v6b_twin_mode_sft.jsonl` (`358` weighted rows) found `0` exact / `0` 13-gram matches against `HumanEval`, `LiveCodeBench v6`, and `MATH-500`, and `0` exact matches on `GSM8K` test (`1` 13-gram match at `gsm8k_632`, outside evaluated slices).

## Acknowledgment

- Rules read and accepted by: @thehimalayanleo, 2026-12-01
