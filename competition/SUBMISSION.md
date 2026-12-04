# Submission

## Track

- Track: ft-inkling
- Model: thinkingmachines/Inkling-2-Mini
- Category (optimization tracks): N/A (post-training track)
- Reference row (optimization tracks): N/A
- Best-use tracks: modal
- Team lead: @thehimalayanleo
- Branch of the public fork that holds the final code: work

## What changed and why

Halo 1.3.0's default `Inkling-2-Mini` LoRA only adapts text-tower attention (`120` linears, `7.72M` params), leaving all `144` inter-pass recurrence message gates (`q/k/v/mlp_message_gate`) across the 3-pass looped core (`L6–L17 × 3`) frozen. Under `reasoning_effort="none"`, base `Inkling-2-Mini` leaks `<|content_thinking|>` on `100.00%` of prompts and truncates before emitting code (`447.7` avg tokens, `41.26%` HumanEval+). We extend LoRA to all `264` text-tower linears (`120` attention + `144` loop message gates, `14.94M` params, `0` vision leaks) and train with Halo 1.3.0 Offline GRPO (`reinforce + dapo`, `kl_beta=0.035`, KL-optimal stop at step `90`) on `364` active contrastive groups built strictly from `google-research-datasets/mbpp` (`0` exact and `0` 13-gram matches against `HumanEval+`). We also diagnose a `~2,000×` gradient-attenuation failure in `prob_weighted` Offline GRPO, audit loop-pass dynamics via 3-pass closed-form `SP-Lens` and Cross-Pass Transport, and contribute two Blackwell inference fixes (`8.79×` batched MoE `grouped_mm` decode fix and `6.49×` geomean / `31.11×` peak SWA Fused Triton Split-KV Decode on B200).

## Result

- **Headline (`HumanEval+` honest pass@1, 80× hidden edge-case tests, 0 AST hacks):** `41.26%` (Base, `1× NVIDIA GB10`, `99.39%`-sanity harness, 3 seeds) → **`85.16%`** (`+43.90 pp`, Champion Loop-Gate GRPO v4 `ckpt-90`, identical GPU & harness, 3 seeds: `84.15% / 87.80% / 83.54%`; cross-hardware Modal `1× B200` Base: `42.07%`). Conditions: `thinkingmachines/Inkling-2-Mini`, `164` held-out `openai/openai_humaneval` + `evalplus/humanevalplus` tasks, unprefilled `reasoning_effort="none"`, `temp=0.2`, `top_p=0.95`, `max_new_tokens=512`, seeds `42, 43, 44`, `repeats=3`.
- `HumanEval` base@1: `41.66%` → **`89.02%`** (`+47.36 pp`, seeds `88.41% / 90.85% / 87.80%`); Thinking leak: `100.00%` → **`2.24%`** (`44.6×` reduction); Avg tokens: `447.7` → **`119.2`** (`3.76×` shorter).
- Controlled ablations (`HumanEval+` honest@1): Loop-Gate GRPO v3 (`84.56%`, 3 seeds) > Visible-Only LoRA GRPO v3 (`84.15%`, naive visible-test reward, 3 seeds; higher spec gap `4.47%` vs Champion `3.86%`, `2.63×` higher leak `5.90%` vs `2.24%`) > Attn-Only LoRA GRPO v3 (`83.95%`, 144 gates frozen, 3 seeds; `2.81×` higher leak `6.30%` vs `2.24%`) = GRPO v1 `prob_weighted` (`83.95%`, `100%` leak, 3 seeds) > v4 over-cooked `ckpt-173` (`82.93%`, seed 42) > On-Policy SFT (`79.88%`, 3 seeds) > GRPO v2 `grpo+kl=0.08` (`78.05%`, seed 42); Reference Base + Forced `<|content_text|>` Oracle Prefill: `87.20%` (seed 42).
- 3-Pass `SP-Lens` & Transport (Base → Champion v4): KL drops at `L6 P3` (`2.2575 → 2.0467`), `L12 P3` (`2.5156 → 2.2730`), `L17 P3` (`1.3675 → 1.2389`); `L22` Top-1 rises `79.72% → 80.31%`; `L17 P1→P3` transport Frobenius norm drops `63.272 → 60.970` while held-out cosine rises `0.6656 → 0.6816`.
- Blackwell Decode Systems: GB10 `B=32` batched MoE `grouped_mm` fix `6.5 → 56.9 tok/s` (`8.79×`, bit-exact); Modal B200 Fused Triton Split-KV Decode `6.49×` geomean (`16.61×` Mini SWA `1.177 → 0.071 ms`, `31.11×` Small SWA `2.213 → 0.071 ms`) and `1.064×` E2E `Inkling-2-Mini` `B=1` decode (`6.13 → 6.53 tok/s`, `24/24` bit-exact).

## How to reproduce

```bash
python projects/inkling-anti-hack/eval/humaneval_plus_eval.py eval-humaneval-plus \
  --model thinkingmachines/Inkling-2-Mini \
  --adapter ajinkyamulay/inkling2-mini-loop-gate-grpo \
  --out /tmp/he_plus_champion.json \
  --max-tasks 164 --batch-size 32 --max-new-tokens 512 \
  --reasoning-effort none --seeds 42,43,44 --temperature 0.2
```

Needs `1` GPU (`B200`, ~`25` minutes for 3 seeds; omit `--adapter` to score the base model). Training recipe: `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python scripts/training/grpo/offline.py projects/inkling-anti-hack/configs/inkling2-mini-loop-gate-offline-grpo.yaml --report_to=none`.

## What it builds on

- `thinkingmachines/Inkling-2-Mini` (base looped MoE model)
- `whitecircle/halo` (Halo 1.3.0 training framework, Offline GRPO / DAPO trainer)
- `google-research-datasets/mbpp` (Austin et al., 2021 — training tasks)
- `openai/openai_humaneval` (Chen et al., 2021) and `evalplus/humanevalplus` (Liu et al., 2023 — held-out evaluation)
- Tuned Lens / SP-Lens closed-form linear probing methodology

## Limits

- Training and primary 3-seed ablations ran on `1× NVIDIA GB10` (`128 GB` Blackwell) while cross-hardware Base validation and Fused Triton Split-KV Decode ran on Modal `1× B200` (SM100); Base 3-seed agrees within `0.81 pp` across GPUs (`41.26%` GB10 vs `42.07%` B200).
- Focused on Python algorithmic coding (`MBPP → HumanEval/HumanEval+`) under `reasoning_effort="none"`; general chat/multimodal benchmarks were not exhaustively run (though vision LoRA leaks are `0/264` and `eval_positive/kl_mean=0.218` at step 90).
- LoRA adapts text attention and loop message gates only (128 MoE experts and vision tower frozen); Fused Triton Split-KV Decode is verified bit-identical for `B=1` E2E decode while left-padded batched decode uses eager attention + the `8.79×` `grouped_mm` MoE fix.

## Acknowledgment

- Rules read and accepted by: @thehimalayanleo, 2026-12-01
