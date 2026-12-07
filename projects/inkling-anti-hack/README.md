# Inkling-2-Mini: Learned Dual-Mode Reasoning-Effort Control (`ft-inkling`)

Dual-mode Twin-Paired SFT in **White Circle Halo 1.3.0** for `thinkingmachines/Inkling-2-Mini` (`24` text layers, layers `6–17` looped `×3`, `128`-expert MoE), teaching a native `reasoning_effort` switch (`none` direct answers vs `medium` visible reasoning) with zero serving-side prefix hacks — accompanied by a direct causal gate-zeroing ablation, 9-model exact mode-routing probe, 7-model 3-pass `SP-Lens`, and Blackwell decode benchmarks.

- **HF Adapter Repo (`ajinkyamulay/inkling2-mini-loop-gate-grpo`):**
  - `subfolder="attn_only_v6b"` (**Best Overall Dual-Mode Adapter**): `Attn-Only v6b` (`120` attention linears, `15.43M` params, Twin-Paired SFT) — **`84.38%`** paired two-mode accuracy & compliance, **`88.82% ± 1.04%`** 3-seed `HumanEval+`.
  - Root: `Loop-Gate v6b` (`264` text-tower linears = `120` attn + `144` inter-pass `q/k/v/mlp_message_gate`, `29.88M` params, `0` vision leaks, Twin-Paired SFT) — `82.03%` paired two-mode (`85.16%` when its `144` gate deltas are zeroed at inference), `86.18% ± 0.29%` 3-seed `HumanEval+` (`0/492` leaks).
  - `subfolder="v4_single_mode"`: Earlier single-mode Offline GRPO `v4` (`ckpt-90`, `14.94M` params) — shows why single-mode zero-CoT RL bleeds thinking suppression into `effort="medium"`.
  - *(Note: the repo slug retains `grpo` from earlier Offline GRPO iterations; both `v6b` adapters are Twin-Paired **SFT**.)*
- **HF Dataset Repo (`ajinkyamulay/inkling2-mini-mbpp-anti-hack`):** `v6b_twin_mode_sft` (default, `358` weighted 100% on-policy Coding + Math rows; `0` exact and `0` 13-gram overlap with `HumanEval`, `LiveCodeBench v6`, and `MATH-500`), plus `v5b_mode_contrastive_grpo`, `openr1_verified_tasks`, `guarded`, `visible_only`, `onpolicy_sft`, and `tasks`.
- **Interactive Zero-CDN Dashboard:** Open [`demo/index.html`](demo/index.html) (rebuilt via `python3 projects/inkling-anti-hack/demo/build_demo_data.py`).

## 1. Primary Paired Two-Mode & Causal Gate-Zeroing Evaluation (`128` Identical Prompts)

Evaluated on identical `1× NVIDIA GB10` hardware (`greedy`, `T=0.0`, [`paired_two_mode_gb10.json`](results/paired_two_mode_gb10.json)) across `64` `HumanEval+` (`0..63`) + `64` fresh `GSM8K` (`64..127`) under **both** `reasoning_effort="none"` (`512` tok) and `reasoning_effort="medium"` (`1024` tok):

| Policy / Adapter | **Both Correct & Compliant** | `none` Acc / Comp / Tok | `medium` Acc / Comp / Tok | Coding Both (64) | Math Both (64) |
|---|---:|---:|---:|---:|---:|
| Base `Inkling-2-Mini` (unprefilled) | `0.00%` (`62.50%` raw) | `63.28%` / `0.0%` / `374.4` | `84.38%` / `100.0%` / `503.3` | `0.00%` | `0.00%` |
| *Base + Serving-Side Prefill Policy (zero training)* | *`79.69%`* | *`91.41%` / `100.0%` / `144.8`* | *`84.38%` / `100.0%` / `503.3`* | *`78.12%`* | *`81.25%`* |
| **Dual-Mode `Attn-Only v6b` (`15.43M` params)** | **`84.38%`** (`+4.69 pp` vs prefill) | **`92.97%` / `100.0%` / `150.5`** | **`87.50%` / `99.2%` / `473.8`** | **`79.69%`** | **`89.06%`** |
| Dual-Mode `Loop-Gate v6b` (`29.88M` params) | `82.03%` (`+2.34 pp` vs prefill) | `92.19%` / `100.0%` / `149.8` | `86.72%` / `99.2%` / `474.5` | `79.69%` | `84.38%` |
| **Causal Ablation: `Loop-Gate v6b` (144 Gates Zeroed)** | **`85.16%`** (`+3.12 pp` vs full LG) | **`94.53%` / `100.0%` / `154.0`** | **`87.50%` / `99.2%` / `470.4`** | **`79.69%`** | **`90.62%`** |

- **Longer-budget control (`base_none_2048tok`, `64` coding prompts, `effort="none"`):** `90.62%` `HumanEval+` pass@1, **`100.0%` thinking leak**, **`730.8` avg tokens** (`4.9×` longer than `Loop-Gate v6b`'s `148.6` tok at `95.31%` and `Attn-Only v6b`'s `158.7` tok at `93.75%`).
- **Paired McNemar & 10k Bootstrap 95% CIs:** `Attn-Only v6b` vs unprefilled Base `+84.38 pp` (`p < 1e-6`, 95% CI `[+78.1, +90.6]`); vs Serving-Side Prefill Policy `+4.69 pp` (`p = 0.286`, 95% CI `[-2.3, +11.7]`).

## 2. Secondary Multi-Axis Suites (`HumanEval+` 3-seed, `LiveCodeBench v6`, `GSM8K`, `MATH-500`)

| Model | `HumanEval+` (`none`, 3-seed, 164) | HE+ Leak | `LiveCodeBench v6` All-175 / E+M 95 (`medium`) | `GSM8K` 0..63 (`medium`) | `MATH-500` 0..63 (`medium`) | `medium` Think Rate |
|---|---:|---:|---:|---:|---:|---:|
| Base `Inkling-2-Mini` | `41.26% ± 2.74%` | `100.00%` | `30.86%` / `55.79%` | `92.19%` | `70.31%` | `100.0%` |
| *Base + Forced `<\|content_text\|>` Oracle (1 seed)* | *`87.20%`* | *`0.00%`* | — | — | — | — |
| Single-Mode `v4` (`ckpt-90`) | `85.16% ± 1.88%` | `2.24%` | — / `60.00%` (`4.21%` gap) | `98.44%` | `73.44%` | **`16.8%–54.7%` (bleed)** |
| **Dual-Mode `Attn-Only v6b` (`15.43M`)** | **`88.82% ± 1.04%`** | `0.20%` (`1/492`) | — / `55.79%` | `96.88%` | `70.31%` | `100.0%` |
| Dual-Mode `Loop-Gate v6b` (`29.88M`) | `86.18% ± 0.29%` | **`0.00%` (`0/492`)** | `32.00%` / `57.89%` | `96.88%` | `70.31%` | `100.0%` |

## Quickstart Commands

```bash
# 1. Train Dual-Mode Attn-Only v6b (loads directly from HuggingFace dataset)
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
python scripts/training/sft.py \
  projects/inkling-anti-hack/configs/inkling2-mini-attn-only-v6b-twin-sft.yaml \
  --report_to=none

# 2. Run the 5-Policy Paired Two-Mode & Causal Gate-Zeroing Evaluation
python projects/inkling-anti-hack/eval/paired_two_mode_eval.py \
  --model thinkingmachines/Inkling-2-Mini \
  --adapter-repo ajinkyamulay/inkling2-mini-loop-gate-grpo \
  --attn-only-subfolder attn_only_v6b \
  --n-code 64 --n-math 64 --math-offset 64 \
  --batch-size 32 --max-prefill-tokens 14000 \
  --out /tmp/paired_two_mode.json
```
