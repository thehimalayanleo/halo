# Inkling-2-Mini SFT on one H200

**Track** `opt-inkling` · **Category** `sft-step-time` · **Public fork branch** `opt-inkling`

Team lead: @thehimalayanleo

## Private follow-up in progress

The result below belongs to the earlier 2f2609e0 sweep. The new branch tests measured storage budgets with two-call exchanges, CUDA decoder graphs, smaller activation storage and a fused FP32 LoRA path. We credit [AdelZakirov’s team](https://huggingface.co/spaces/pilgrim008/inkling-2-mini-lora-sft-4x-faster) for publicly describing selective checkpointing, graph capture, attention replay, rebuilding relative logits and splitting distant keys. Our independent implementation seeds online softmax with the shifted causal result from [FlashAttention-3](https://github.com/Dao-AILab/flash-attention).

## What changed and why

The base run exhausted memory at 32k. We bounded the output head to 2,048 rows of logits at a time and accumulated the softcapped loss and correct-token count across chunks. The head reuses the model's resolved output transform. A Triton attention kernel reads Halo's existing compact relative bias and accounts for the learned sink during attention. Other kernels fuse the expert activation, residuals, convolutions, clipping, normalization and message gates to reduce temporary storage.

## Result

The Halo reference sweep on `thinkingmachines/Inkling-2-Mini` measured **2,422.8 to 4,609.1 tokens/s/GPU (1.9024×)** across nine comparable shapes. Throughput increased at every comparable point. At 4k × 5, peak allocation fell from 136.6 to 84.3 GiB. At 32k × 1, the optimized run reached **4,825.6 tokens/s/GPU at 105.3 GiB**. The base ran out of memory, so that shape contributes no speedup to the mean.

| Sequence | Batch 1, base → optimized | Largest fitting base batch, base → optimized |
|---|---:|---:|
| 1k | 1,104.4 → 1,356.3 | 16 × · 2,704.1 → 6,817.3 |
| 2k | 2,115.5 → 2,871.7 | 8 × · 2,873.9 → 6,461.8 |
| 4k | 2,687.9 → 4,852.1 | 5 × · 2,903.0 → 6,238.5 |
| 8k | 2,748.3 → 5,602.5 | 2 × · 2,822.2 → 5,905.5 |
| 16k | 2,617.7 → 5,462.9 | Same as batch 1 |
| 32k | OOM → 4,825.6 | No base fit |

## Reproduction and platforms used

Modal ran the sweep on one H200 using Halo 1.3.0, UltraChat `train_sft`, seed 42, 25 steps, one discarded warm-up per side and three interleaved repeats. [Full report](artifacts/h200/report.txt) and [raw results](artifacts/h200/result.json) compare `db5cca3f` with `2f2609e0`. The current branch restores eager KV-cache decode, expands warm-up and invalidates cached document boundaries when positions change.

A separate [8k × 1 check](artifacts/brev) on the Brev H200 measured 2,723.4 → 5,618.9 tokens/s/GPU and 84.2 → 64.0 GiB. The reference kit, data and batch hashes matched. These two single launches include startup effects.

```bash
python scripts/benchmarks/reference/compare.py measure inkling2-mini-sft-lora-1gpu --point 8192x1
```

## Do the slowest repeats still win?

Matching the slowest optimized repeat against the fastest base repeat at every shape gives **1.8864×** geometrically, with a minimum of 1.2062×. All nine observed ranges are disjoint. This descriptive stress test uses the existing launches. The reference score remains 1.9024×.

At 1k × 1, the first gradient norm rose 16.56%, while the median gradient norm fell 2.15% and mean loss rose 0.033%. The maximum absolute relative change in mean loss across shapes was 0.062%. The initial gradient discrepancy remains unexplained. Run `python competition/repeat_audit.py` to rebuild the [per-shape diagnostics](artifacts/h200/repeat_audit.json).

## Mask safety

Reusing a position or padding buffer could reuse an obsolete FlexAttention block mask. We now check both version counters and bypass reuse for inference tensors. An isolated CPU comparison against dense masks on PyTorch 2.11.0 reproduced the issue in 16/16 cases and passed all 16 after the fix, with both eager and compiled mask building. This covers two lengths, full and sliding attention, changes to each buffer and both inference settings. On an RTX 5090 the [decode and convolution checks](artifacts/rtx5090/README.md) went from 5/12 to 12/12. All nine GPU kernel checks passed. The H200 measurements predate these fixes.

## Limits and prior work

All seven reference checks passed. The separate [GB10 routing audit](artifacts/gb10_boundary_and_grad_audit.json) used different inputs and cannot establish the cause. No multi-GPU or longer-context claim. The implementation builds on White Circle Halo, Thinking Machines Inkling-2-Mini and Liger cross-entropy.

## Follow-up on the frozen head

After the H200 sweep we skipped ignored labels at the final projection and reused BF16 logits for gradients. On an RTX 5090 the [reduced 25-step LoRA test](artifacts/head5090) was faster in 65 of 72 timed pairs across three seeds (1.0264× pooled). The new head still needs a full H200 sweep.

## Acknowledgment

- Rules read and accepted by: @thehimalayanleo, 2026-12-01
