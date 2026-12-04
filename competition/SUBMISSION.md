# Submission

## Track

- Track: opt-inkling
- Model: thinkingmachines/Inkling-2-Mini
- Category (optimization tracks): sft-step-time
- Reference row (optimization tracks): inkling2-mini-sft-lora-1gpu
- Best-use tracks: modal
- Team lead: @thehimalayanleo
- Branch of the public fork that holds the final code: opt-inkling

## What changed and why

Added `halo/kernels/inkling2.py` and `halo/kernels/inkling2_attention.py` and wired them into `halo/models/families/inkling2.py` and `halo/models/attention/inkling2_relative_flex.py` (guarded by `HALO_INKLING2_KERNELS`, default on, with automatic SM120/SM121 shared-memory tile fallback):
1. **Fused Triton Relative-Sink FlashAttention (fwd+bwd):** replaces compiled FlexAttention with tiled Triton kernels that fuse GQA, compact relative-position bias, sliding window (`1024`), packed-document `first_keys`, and exact attention sinks with zero dense bias materialization.
2. **Fused SoftcappedSwiGLU, AttentionResidual, ShortConv, DynamicShortConv, L2Clip, DualRMSNormCat, and MessageGate/SigmoidMul (fwd+bwd):** eliminates intermediate fp32 expert GLU activations, fp32 `stacked_states`, and 5D `unfold()` buffers across all 24 layers and 3 loop passes.
3. **Fixed 2048-Row Chunked Softcapped LM Head + Cached `resolve_head_transform`:** avoids full-sequence `[B·S, 200058]` logit materialization across SFT training with zero host sync or shape recompiles, and removes repeated `153 ms/step` meta-shell probing.

## Result

- **Headline (`tokens/s/GPU`, geometric mean over all 9 points both sides fit on reference row `inkling2-mini-sft-lora-1gpu`):** `2,422.8` (base `db5cca3f2f52`) → **`4,609.1`** (**`1.9024×` / `+90.24%`**, all 9 points outside noise, zero slowdowns).
- **Conditions:** `1× NVIDIA H200` (`141 GB`, Modal `hopper-1.3.0`), `thinkingmachines/Inkling-2-Mini`, `HuggingFaceH4/ultrachat_200k` (`train_sft`), `25` steps, `1` discarded warm-up per side, `3` interleaved repeats per side, `seed=42`. All 7 Halo checks (`finite_loss`, `batch_digests`, `order`, `data`, `step1_loss`, `loss_band`, `loss_mean`) and `240/240` optimizer steps passed on every repeat.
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

Needs `1` GPU (`H200`, ~`8` minutes from an empty cache including model download and data build; warm launch verified at `5,622.16 tok/s/GPU`, `64.01 GiB`, `84.2s`).

## What it builds on

- `whitecircle/halo` (Halo 1.3.0 training framework, reference benchmark kit, and Inkling 2 model integration)
- `thinkingmachines/Inkling-2-Mini` (base looped MoE model)
- Liger-Kernel (`LigerCrossEntropyLoss` softcap CE primitive used inside the chunked LM head)

## Limits

- Official 12-point sweep was measured on `1× NVIDIA H200` (`141 GB`) for `inkling2-mini-sft-lora-1gpu`; multi-GPU EP4 (`inkling2-small-sft-lora-ep4`) was not swept due to single-GPU budget (though all fused kernels are rank-local ops).
- Split-KV Triton decode is guarded to `batch == 1` to preserve left-padded batched decode masks; `64k` and `128k` points were not run because `inkling2-mini-sft-lora-1gpu` defines the `1k..32k` sweep.

## Acknowledgment

- Rules read and accepted by: @thehimalayanleo, 2026-12-01
