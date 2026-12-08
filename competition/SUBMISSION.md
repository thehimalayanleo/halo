# Submission

## Track

- Track: `opt-inkling`
- Model: `thinkingmachines/Inkling-2-Mini`
- Category: `sft-step-time` · Reference row: `inkling2-mini-sft-lora-1gpu`
- Best-use tracks: `modal`
- Team lead: `@thehimalayanleo` · Public fork branch: `opt-inkling`

## What changed and why

Added `halo/kernels/inkling2.py` and `halo/kernels/inkling2_attention.py`, wired into `halo/models/families/inkling2.py` and `halo/models/attention/inkling2_relative_flex.py` (guarded by `HALO_INKLING2_KERNELS`, default on, with automatic SM120/SM121 shared-memory tile fallback):

| Kernel / Component | Overhead / Buffers Eliminated | Fast-Path Scope | Fallback |
|---|---|---|---|
| **Fused Relative-Sink FlashAttention** (`inkling2_attention.py`, fwd+bwd) | FlexAttention `create_block_mask` / Inductor score-mod overhead while reading compact `[B, H, Q, rel_extent]` bias on the fly | CUDA training & prefill with GQA, compact relative-pos bias, `SWA=1024`, packed-doc `first_keys`, attention sinks | Upstream `inkling2_relative_flex.py` FlexAttention / eager |
| **Fused `SoftcappedSwiGLU`** (`inkling2.py`, fwd+bwd) | 7 fp32 expert GLU intermediates across 128-expert MoE (top-8) | CUDA bf16/fp16 MoE MLP blocks across 24 layers × 3 loop passes | Upstream PyTorch GLU |
| **Streaming `AttentionResidual`, `ShortConv`, `DynamicShortConv`, `L2Clip`, `DualRMSNormCat`, `MessageGate`** (`inkling2.py`, fwd+bwd) | fp32 `stacked_states`, 5D `unfold()` conv buffers, repeated norm/gate intermediates | CUDA layers & looped core (`L6–L17 × 3`), automatic tile sizing on SM120/SM121 | Upstream PyTorch (`HALO_INKLING2_KERNELS=0`) |
| **Fixed 2048-Row Chunked Softcapped LM Head + Cached `resolve_head_transform`** (`families/inkling2.py`) | Full `[B·S, 200058]` logit tensor during SFT; repeated per-step head metadata probing | CUDA SFT training (zero host sync, zero shape recompiles); `2047/2048/2049`-row boundary parity (`loss_rel = 0.0`, `dh_rel <= 4.1e-5`, `dw_rel <= 5.46e-4`, exact correct-token count) | Upstream full-logit CE when `skip_logits=False` |

*(Note: Official H200 sweep was measured at `2f2609e0`. Post-sweep commits add only the `attention_mask is None` guard on the non-SFT cached-decode path, load-time warm-up of `<512` tiles + `SoftcappedSwiGLU`, and GPU test registration in `tests/gpu/manifest.py`, leaving all SFT training kernels unchanged.)*

## Result

- **Headline (`tokens/s/GPU`, geomean over 9 comparable points on `inkling2-mini-sft-lora-1gpu`):** `2,422.8` (base `db5cca3f2f52`) → **`4,609.1`** (**`1.9024×` / `+90.24%`**, all 9 comparable points outside noise, zero slowdowns; **`32k × 1` unlocked at `105.3 GiB` / `4,825.6 tok/s/GPU`** where base OOMs).
- **Conditions:** `1× NVIDIA H200` (`141 GB`, Modal `hopper-1.3.0`), `HuggingFaceH4/ultrachat_200k` (`train_sft`), `25` steps, `1` warm-up + `3` interleaved repeats/side, `seed=42`. The 12 reference labels resolve to `10` distinct shapes (`9` comparable + `32k × 1`). All 7 Halo checks passed on every repeat, with `240/240` trainable parameters holding gradients per step.
- **Gradient & MoE router diagnostic:** On 8/9 H200 shapes, step-1 grad norms match within `0.3%–3.8%` (`4096×5: 1.003×`, `8192×1: 0.996×`, `1024×16: 0.989×`). On `1024×1`, H200 step-1 grad norm differed by `+16.56%` (`0.5118 → 0.5966`, repeatable across 3 repeats; 25-step median `0.4375 → 0.4281`, `-2.1%`). A separate GB10 `1024×1` diagnostic (`competition/artifacts/gb10_boundary_and_grad_audit.json`, base loss `12.5450` vs H200 `1.27436`) observed `13.93%` (`13,698/98,304`) MoE top-8 flips and `27.41%` worst-module rel grad error when toggling `HALO_INKLING2_KERNELS=0→1`, compared to `13.09%` (`12,870/98,304`) flips and `18.15%` worst-module rel error under PyTorch's BF16 reduction-mode toggle at `HALO_INKLING2_KERNELS=0`.
- **Measured points (`base → head tok/s/GPU`, `base / head` peak GiB):**
  - `1k × 1`: `1,104.4 → 1,356.3` (`1.228×`), `53.6 / 51.7` · `1k × 16`: `2,704.1 → 6,817.3` (**`2.521×`**), `119.2 / 77.3`
  - `2k × 1`: `2,115.5 → 2,871.7` (`1.357×`), `58.0 / 54.1` · `2k × 8`: `2,873.9 → 6,461.8` (**`2.248×`**), `119.2 / 77.3`
  - `4k × 1`: `2,687.9 → 4,852.1` (`1.805×`), `66.7 / 58.9` · `4k × 5`: `2,903.0 → 6,238.5` (**`2.149×`**), `136.6 / 84.3` (**`-52.3 GiB`**)
  - `8k × 1`: `2,748.3 → 5,602.5` (**`2.039×`**), `84.2 / 64.0` · `8k × 2`: `2,822.2 → 5,905.5` (**`2.093×`**), `119.2 / 77.3`
  - `16k × 1` (also largest): `2,617.7 → 5,462.9` (**`2.087×`**), `119.2 / 77.3` · `32k × 1`: base OOM → **`4,825.6` / `105.3 GiB`**

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure inkling2-mini-sft-lora-1gpu --point 8192x1
```

Needs `1× H200` (`84.2s` single-point head launch in `competition/artifacts/h200/measure_8192x1_head.txt` at `5,622.16 tok/s/GPU`, `64.01 GiB`; full 12-point × 3-repeat base-vs-head receipt in `competition/artifacts/h200/result.json` and `report.txt`).

## What it builds on

- `whitecircle/halo` (Halo 1.3.0, reference benchmark kit, Inkling 2 integration), `thinkingmachines/Inkling-2-Mini`, and Liger-Kernel (`LigerCrossEntropyLoss`).

## Limits

- Measured on `1× H200` (`inkling2-mini-sft-lora-1gpu`); multi-GPU EP4 and `64k`/`128k` points were not run.
- Auxiliary Split-KV Triton decode is guarded to `batch == 1` and `attention_mask is None` to preserve padded decode masks.
- The H200 `1024×1` step-1 grad-norm outlier (`+16.56%`) was not re-traced on the identical H200 first batch; only GB10 `1024×1` per-module/router diagnostics are recorded.

## Acknowledgment

- Rules read and accepted by: @thehimalayanleo, 2026-12-01
