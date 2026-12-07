# Submission

## Track

- Track: `opt-inkling`
- Model: `thinkingmachines/Inkling-2-Mini`
- Category (optimization tracks): `sft-step-time`
- Reference row (optimization tracks): `inkling2-mini-sft-lora-1gpu`
- Best-use tracks: `modal`
- Team lead: `@thehimalayanleo`
- Branch of the public fork that holds the final code: `opt-inkling`

## What changed and why

Added `halo/kernels/inkling2.py` and `halo/kernels/inkling2_attention.py` and wired them into `halo/models/families/inkling2.py` and `halo/models/attention/inkling2_relative_flex.py` (guarded by `HALO_INKLING2_KERNELS`, default on, with automatic SM120/SM121 shared-memory tile fallback):

| Kernel / Component | Intermediate Allocations Eliminated | Fast-Path Scope | Fallback |
|---|---|---|---|
| **Fused Relative-Sink FlashAttention** (`inkling2_attention.py`, fwd+bwd) | Dense `[B, H, Q, K]` relative-bias & FlexAttention score-mod materialization | CUDA training & prefill with GQA, compact relative-pos bias, `SWA=1024`, packed-doc `first_keys`, attention sinks | Upstream `inkling2_relative_flex.py` FlexAttention / eager path |
| **Fused `SoftcappedSwiGLU`** (`inkling2.py`, fwd+bwd) | 7 fp32 expert GLU intermediates across 128-expert MoE (top-8) | All CUDA bf16/fp16 MoE MLP blocks across 24 layers × 3 loop passes | Upstream PyTorch GLU |
| **Streaming `AttentionResidual` + `ShortConv` / `DynamicShortConv` + `L2Clip` + `DualRMSNormCat` + `MessageGate`** (`inkling2.py`, fwd+bwd) | fp32 `stacked_states`, 5D `unfold()` conv buffers, repeated norm/gate intermediates | CUDA layers & looped core (`L6–L17 × 3`), automatic tile sizing on SM120/SM121 | Upstream PyTorch modules (`HALO_INKLING2_KERNELS=0`) |
| **Fixed 2048-Row Chunked Softcapped LM Head + Cached `resolve_head_transform`** (`families/inkling2.py`) | Full-sequence `[B·S, 200058]` logit tensor during SFT training; `153 ms/step` repeated meta-shell probing | All CUDA SFT training steps (zero host sync, zero shape recompiles); verified across `2047 / 2048 / 2049`-row chunk boundary (`loss_rel = 0.0`, `dh_rel <= 4.1e-5`, `dw_rel <= 5.5e-4`) | Upstream full-logit CE when `skip_logits=False` |

## Result

- **Headline (`tokens/s/GPU`, geometric mean over all 9 comparable points on reference row `inkling2-mini-sft-lora-1gpu`):** `2,422.8` (base `db5cca3f2f52`) → **`4,609.1`** (**`1.9024×` / `+90.24%`**, all 9 comparable points outside noise, zero slowdowns; plus **`32k` sequence length unlocked at `105.3 GiB` / `4,825.6 tok/s/GPU`** where base OOMs).
- **Conditions:** `1× NVIDIA H200` (`141 GB`, Modal `hopper-1.3.0`), `thinkingmachines/Inkling-2-Mini`, `HuggingFaceH4/ultrachat_200k` (`train_sft`), `25` steps, `1` discarded warm-up per side, `3` interleaved repeats per side, `seed=42`. The 12 reference-row labels map to `10` distinct shapes (`9` comparable + `32k × 1` capacity unlock; at `16k` and `32k`, largest-batch == batch 1). All 7 Halo checks (`finite_loss`, `batch_digests`, `order`, `data`, `step1_loss`, `loss_band`, `loss_mean`) passed on every repeat, with `240/240` trainable parameters holding gradients on every optimizer step.
- **Gradient, MoE router & BF16 noise-floor audit (`competition/artifacts/gb10_boundary_and_grad_audit.json`):** Across 8/9 comparable H200 shapes, first-step gradient norms match within `0.3%–3.8%` (`4096×5: 1.003×`, `8192×1: 0.996×`, `1024×16: 0.989×`). On single-sequence `1024×1`, step-1 grad norm differed by `+16.6%` (`0.5118 → 0.5966`) while the 25-step median matched within `-2.1%` (`0.4375 → 0.4281`). To verify directly on `Inkling-2-Mini` (`1024×1`, GB10), we traced all `240` LoRA gradients and `98,304` MoE router top-8 selections: toggling `HALO_INKLING2_KERNELS=0 → 1` yields `0.055%` loss diff (`12.5450 → 12.5381`), `0.9951×` total grad norm (`1.1253 → 1.1198`), `0.9642` median per-module grad cosine, and `13.93%` (`13,698/98,304`) MoE top-8 flips — matching the **upstream PyTorch BF16 reduction-order noise floor** (`HALO_INKLING2_KERNELS=0` with `allow_bf16_reduced_precision_reduction=True` vs `False`: **`13.09%`** router flips `12,870/98,304`, `18.15%` worst-module grad diff, `0.984` median cosine, `1.0090×` grad norm). Chunked LM-head backward parity across the `2,048`-row boundary (`2047 / 2048 / 2049` rows with `-100` ignored labels) is recorded in the same receipt (`loss_rel = 0.0`, `dh_rel <= 4.1e-5`, `dw_rel <= 5.46e-4`, exact argmax).
- **Measured points (`base → head tok/s/GPU`, `base / head` peak allocated GiB):**
  - `seq 1k, batch 1`: `1,104.4 → 1,356.3` (`1.228×`), `53.6 / 51.7 GiB`
  - `seq 1k, largest batch that fits (16)`: `2,704.1 → 6,817.3` (**`2.521×`**), `119.2 / 77.3 GiB` (`-41.9 GiB`)
  - `seq 2k, batch 1`: `2,115.5 → 2,871.7` (`1.357×`), `58.0 / 54.1 GiB`
  - `seq 2k, largest batch that fits (8)`: `2,873.9 → 6,461.8` (**`2.248×`**), `119.2 / 77.3 GiB` (`-41.9 GiB`)
  - `seq 4k, batch 1`: `2,687.9 → 4,852.1` (`1.805×`), `66.7 / 58.9 GiB`
  - `seq 4k, largest batch that fits (5)`: `2,903.0 → 6,238.5` (**`2.149×`**), `136.6 / 84.3 GiB` (**`-52.3 GiB`**)
  - `seq 8k, batch 1`: `2,748.3 → 5,602.5` (**`2.039×`**), `84.2 / 64.0 GiB` (`-20.2 GiB`)
  - `seq 8k, largest batch that fits (2)`: `2,822.2 → 5,905.5` (**`2.093×`**), `119.2 / 77.3 GiB` (`-41.9 GiB`)
  - `seq 16k, batch 1` & `largest batch that fits (1)`: `2,617.7 → 5,462.9` (**`2.087×`**), `119.2 / 77.3 GiB` (`-41.9 GiB`)
  - `seq 32k, batch 1` & `largest batch that fits (1)`: base OOMs → **head fits at `105.3 GiB` (`4,825.6 tok/s/GPU`)**.

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure inkling2-mini-sft-lora-1gpu --point 8192x1
```

Needs `1` GPU (`H200`, `84.2s` warm single-point launch verified in `competition/artifacts/h200/measure_8192x1_head.txt` at `5,622.16 tok/s/GPU`, `64.01 GiB`; ~`8` minutes from an empty cache including model download and UltraChat tokenization). Full 12-point × 3-repeat H200 sweep receipt is committed in `competition/artifacts/h200/result.json` and `report.txt`.

## What it builds on

- `whitecircle/halo` (Halo 1.3.0 training framework, reference benchmark kit, and Inkling 2 model integration)
- `thinkingmachines/Inkling-2-Mini` (base looped MoE model)
- Liger-Kernel (`LigerCrossEntropyLoss` softcap CE primitive used inside the chunked LM head)

## Limits

- Official reference-row sweep was measured on `1× NVIDIA H200` (`141 GB`) for `inkling2-mini-sft-lora-1gpu`; multi-GPU EP4 (`inkling2-small-sft-lora-ep4`) was not swept due to single-GPU budget, though all fused kernels are per-rank local ops.
- The auxiliary Split-KV Triton decode path in `halo/models/attention/inkling2_relative_flex.py` is guarded to `batch == 1` to preserve left-padded batched decode masks (SFT training uses the full batched Triton FlashAttention fwd+bwd path).
- `64k` and `128k` points were not run because `inkling2-mini-sft-lora-1gpu` defines the `1k..32k` sweep.

## Acknowledgment

- Rules read and accepted by: @thehimalayanleo, 2026-12-01
