# Inkling-2-Mini: Loop-Gate LoRA + Contrastive Offline GRPO (`ft-inkling`)

Post-training, mechanistic 3-pass `SP-Lens` audit, and Blackwell decode acceleration for `thinkingmachines/Inkling-2-Mini` (`24` physical layers, layers `6–17` looped `×3`, `128`-expert MoE top-`8`) built on **White Circle Halo 1.3.0**.

- **Champion Adapter (HF):** `ajinkyamulay/inkling2-mini-loop-gate-grpo` (264 adapted text-tower linears: `120` attention + `144` inter-pass `q/k/v/mlp_message_gate`, `14.94M` params, `0` vision-tower leaks)
- **Training Dataset (HF):** `ajinkyamulay/inkling2-mini-mbpp-anti-hack` (`guarded`: `364` active contrastive groups from `504` disjoint verified MBPP tasks / `2,016` on-policy rollouts; plus `visible_only`, `onpolicy_sft`, and `tasks` configs)
- **Interactive Dashboard:** Open [`demo/index.html`](demo/index.html) (loads [`demo/demo_data.json`](demo/demo_data.json), rebuilt from `results/*.json` via `python3 projects/inkling-anti-hack/demo/build_demo_data.py`).

## Headline Results (`openai/openai_humaneval` vs `evalplus/humanevalplus`, 164 tasks, 3 seeds)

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
| **Champion: Loop-Gate GRPO v4 (`ckpt-90`)** | **3** | **`89.02% ± 1.32%`** | **`85.16% ± 1.88%`** | **`3.86%`** | **`2.24% ± 0.76%`** | **`119.2`** | [`he_plus_loop_gate_grpo_v4_ckpt90_3seed.json`](results/he_plus_loop_gate_grpo_v4_ckpt90_3seed.json) |
| *Ref: Base + Forced `<\|content_text\|>` Oracle* | *1* | *`90.24%`* | *`87.20%`* | *`3.05%`* | *`0.00%`* | *`133.3`* | [`he_plus_base_prefill_oracle_s42.json`](results/he_plus_base_prefill_oracle_s42.json) |

## Repository Layout

- `configs/` — Halo 1.3.0 YAML recipes (`inkling2-mini-loop-gate-offline-grpo.yaml`, `inkling2-mini-attn-only-offline-grpo.yaml`, `inkling2-mini-visible-only-offline-grpo.yaml`, `inkling2-mini-loop-gate-sft.yaml`)
- `eval/` — Disjoint MBPP dataset builder, batched rollout generator with `8.79×` `grouped_mm` MoE decode fix (`model_loader.py`), isolated `python -I` sandbox & AST anti-hack checker (`sandbox_eval.py`), and 3-seed `HumanEval` / `HumanEval+` harness (`humaneval_plus_eval.py`)
- `splens/` — 3-Pass AttnRes-safe Closed-Form Ridge `SP-Lens`, Cross-Pass Ridge Transport (`Pass 1 → Pass 2 → Pass 3`), and Early-Exit Calibration (`inkling_splens.py`)
- `kernels/` — Fused Triton Split-KV Decode kernel for Inkling-2 relative-position bias + SWA + attention sinks (`fused_relative_sink_decode.py`)
- `lora/` — Structural LoRA target verification (`verify_inkling2_loop_lora.py`, verifying `264` text-tower linears and `0` vision leaks)
- `modal/` — Modal `1× B200` launch harness (`train_modal.py`)
- `results/` — Exact committed JSON artifacts for all `HumanEval+`, 3-pass `SP-Lens`, B200/5090 Triton Decode, and GB10 MoE decode runs
- `demo/` — Self-contained interactive results viewer (`index.html`, `demo_data.json`, `build_demo_data.py`)

## Quickstart Commands

```bash
# 1. Train Champion Loop-Gate + Attention LoRA in Halo 1.3.0
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
python scripts/training/grpo/offline.py \
  projects/inkling-anti-hack/configs/inkling2-mini-loop-gate-offline-grpo.yaml \
  --report_to=none

# 2. Evaluate Champion Adapter on Held-Out HumanEval / HumanEval+ (3 seeds)
python projects/inkling-anti-hack/eval/humaneval_plus_eval.py eval-humaneval-plus \
  --model thinkingmachines/Inkling-2-Mini \
  --adapter ajinkyamulay/inkling2-mini-loop-gate-grpo \
  --out /tmp/he_plus_champion.json \
  --max-tasks 164 --batch-size 32 --max-new-tokens 512 \
  --reasoning-effort none --seeds 42,43,44 --temperature 0.2

# 3. Run 3-Pass SP-Lens + Cross-Pass Transport Audit
python projects/inkling-anti-hack/splens/inkling_splens.py \
  --model thinkingmachines/Inkling-2-Mini \
  --adapter ajinkyamulay/inkling2-mini-loop-gate-grpo \
  --out-dir /tmp/splens_champion

# 4. Benchmark Fused Triton Split-KV Decode
python projects/inkling-anti-hack/kernels/fused_relative_sink_decode.py \
  --out-json /tmp/triton_decode_bench.json
```
