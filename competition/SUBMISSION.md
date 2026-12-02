# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: opt-inkling
- Model: thinkingmachines/Inkling-2-Mini
- Category (optimization tracks): sft-step-time
- Reference row (optimization tracks): inkling2-mini-sft-lora-1gpu
- Best-use tracks: modal
- Team lead: @thehimalayanleo
- Branch of the public fork that holds the final code: opt-inkling

## What changed and why

Added `halo/kernels/inkling2.py` and wired four fused Triton kernels into `halo/models/families/inkling2.py` and `halo/models/attention/inkling2_relative_flex.py` (`HALO_INKLING2_KERNELS`, default on):
1. **Fused SoftcappedSwiGLU (fwd+bwd):** fuses `c_g * tanh(g/c_g) * sigmoid(g) * c_u * tanh(u/c_u)` in fp32 registers (10.3x faster and 17.0x less peak VRAM on RTX 5090 kernel bench; eliminates the expert GLU OOM).
2. **Streaming Block & Message AttentionResidual (fwd+bwd):** fuses RMSNorm, block-attention scores, weighted combine, and analytical backward without materializing fp32 `stacked_states` (2.1x faster, 6.6x less peak VRAM on RTX 5090 kernel bench).
3. **Packed DynamicShortConvolution (fwd+bwd):** replaces 5D fp32 `unfold().flip()` on packed rows with a 4-tap Triton kernel (6.0x faster on RTX 5090 kernel bench).
4. **Split-KV Fused Relative-Sink Decode:** replaces eager fallback on `q_len == 1` KV-cache decode steps (20.3x geomean speedup on RTX 5090 kernel bench).

## Result

End-to-end `compare.py run inkling2-mini-sft-lora-1gpu --base db5cca3f2f529557a50dc9c76d116469dfbbdb32` measurement on Modal B200/H200 pending. Kernel-level fwd+bwd parity verified in `tests/gpu/kernels/test_inkling2_fused_kernels.py`.

## How to reproduce

```bash
# the one command from run.command in submission.yaml
```

<!-- GPUs it needs, the GPU type you measured on, and how many minutes it takes. -->

## What it builds on

<!-- Anyone else's published work you reused, with links, or "nothing". The same entries as builds_on. -->

## Limits

<!-- Where it does not help, what it costs, what you did not test. -->

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @thehimalayanleo, 2026-12-01
