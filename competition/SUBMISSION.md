# Inkling-2-Mini attention LoRA on one H200

**Track** `opt-inkling` · **Category** `sft-step-time` · **Planned public branch** `opt-inkling`

Team lead: @thehimalayanleo · Model `thinkingmachines/Inkling-2-Mini`

## Result

The [reference row](artifacts/hb_compact_h200/report.txt) measured **3.066980×** (2,428.6 to 7,448.5 tokens/s/GPU) across nine matched shapes on one NVIDIA Brev H200. The kit used 25 steps, three interleaved repeats per side and seed 42. All seven checks passed on every matched repeat. Stock ran out of memory at 32K. The candidate ran at 6,375.5 tokens/s/GPU there, excluded from the ratio.

## Mechanism

Profile bytes and elapsed time per loop call → retain calls by saved time per byte → exchange sets of up to two calls → replay small, fully resident decoders with new input and position tensors. We rebuild frozen messages, specialize strides in the attention kernels and compute the routing derivative on the narrow side of the down projection. This changes BF16 rounding. On larger shapes the backward pass can reuse attention outputs and log normalizers inside a checkpoint. FlashAttention-3 supplies a shifted causal result outside the bias band. A Triton kernel incorporates that result into online softmax. Other kernels fuse LoRA updates, gate gradients and frozen norms. The head projects only supervised positions.

## Limits and verification

The code spends more activation memory to avoid recomputation. The largest mean loss difference was 0.443%. The largest first-step gradient norm difference was +4.48% at 16384x1. Comparing each slowest candidate repeat to each fastest stock repeat gives [a descriptive stress ratio](artifacts/hb_compact_h200/repeat_audit.json) of 3.057822×. No multi-GPU performance claim.

## Reproduction

Run in the Halo Hopper 1.3.0 image at `365638019af6` with a writable cache and output directory. The command below measures 8K. Use the [full run instructions](artifacts/hb_compact_h200/README.md) to regenerate the aggregate.

```bash
env HALO_INKLING2_RETENTION=1 HALO_INKLING2_GRAPH=1 HALO_INKLING2_ATTENTION_REPLAY=1 HALO_INKLING2_DISTANT_KEYS=1 HALO_INKLING2_LORA=1 HALO_INKLING2_MESSAGE_REPLAY=1 HALO_INKLING2_COMPACT_EXPERTS=1 python scripts/benchmarks/reference/compare.py measure inkling2-mini-sft-lora-1gpu --point 8192x1
```

Built on White Circle Halo, Thinking Machines Inkling-2-Mini, UltraChat, FlashAttention-3 and Liger. [AdelZakirov’s team](https://huggingface.co/spaces/pilgrim008/inkling-2-mini-lora-sft-4x-faster) published the checkpoint scheduling, graph capture, attention replay, distant-key split, bias rematerialization, message replay and SwiGLU routing derivative ideas. We implemented these independently and used two-call exchanges inspired by our Humming Bird selection work.

The optional FP8 projection experiments credit [Newjordan](https://github.com/newjordan/halo/blob/dbf7de10eb0229553a602025ebcbf5b490d199c8/competition/SUBMISSION.md) for the concept. Our own implementation can enable the frozen input gradient separately. Neither switch contributed to the result above.

## Acknowledgment

- Rules read and accepted by: @thehimalayanleo, 2026-12-01
