# Inkling-2-Mini attention LoRA on one H200

**Track** `opt-inkling` · **Category** `sft-step-time` · **Public branch** `opt-inkling`

Team lead: @thehimalayanleo · Model `thinkingmachines/Inkling-2-Mini`

[Public writeup](https://huggingface.co/spaces/ajinkyamulay/halo-opt-inkling)

## Result

The [reference row](artifacts/hb_vjp_h200/report.txt) measured **3.189123×** (2,429.5 to 7,748.1 tokens/s/GPU) across nine matched shapes on one NVIDIA Brev H200. The kit used 25 steps, three interleaved repeats per side and seed 42. All seven checks passed on every matched repeat. Stock ran out of memory at 32K. The candidate ran at 6,591.2 tokens/s/GPU there, excluded from the ratio.

## Mechanism

Profile bytes and elapsed time per loop call → retain calls by saved time per byte → exchange sets of up to two calls → replay small, fully resident decoders with new input and position tensors. We rebuild frozen messages, specialize strides in the attention kernels and compute the routing derivative on the narrow side of the down projection. This changes BF16 rounding. Our residual derivative reuses forward logits to avoid a second hidden-width reduction. Only the frozen attention input derivative can use FP8. Expert matrices and trainable LoRA updates stay in BF16. On larger shapes the backward pass can reuse attention outputs and log normalizers inside a checkpoint. FlashAttention-3 supplies a shifted causal result outside the bias band. A Triton kernel incorporates that result into online softmax. Other kernels fuse LoRA updates, gate gradients and frozen norms. The head projects only supervised positions.

## Limits and verification

The code spends more activation memory to avoid recomputation. The largest mean loss difference was 0.143%. The largest first-step gradient norm difference was +4.35% at 16384x1. Comparing each slowest candidate repeat to each fastest stock repeat gives [a descriptive stress ratio](artifacts/hb_vjp_h200/repeat_audit.json) of 3.178355×. The separate 32-prompt audit found a 72.28° worst initial gradient angle to stock. After 16 updates, held-out loss differed by only 0.0115%. This does not establish equivalent training.

## Reproduction

Run in the Halo Hopper 1.3.0 image at `7fa0cb820759` with a writable cache and output directory. The command below measures 8K. Use the [full run instructions](artifacts/hb_vjp_h200/README.md) to regenerate the aggregate.

```bash
env HALO_INKLING2_RETENTION=1 HALO_INKLING2_GRAPH=1 HALO_INKLING2_ATTENTION_REPLAY=1 HALO_INKLING2_DISTANT_KEYS=1 HALO_INKLING2_LORA=1 HALO_INKLING2_MESSAGE_REPLAY=1 HALO_INKLING2_COMPACT_EXPERTS=1 HALO_INKLING2_REUSE_DOTS=1 HALO_INKLING2_SCALED_VJP=1 python scripts/benchmarks/reference/compare.py measure inkling2-mini-sft-lora-1gpu --point 8192x1
```

Built on White Circle Halo, Thinking Machines Inkling-2-Mini, UltraChat, FlashAttention-3 and Liger. [AdelZakirov’s team](https://huggingface.co/spaces/pilgrim008/inkling-2-mini-lora-sft-4x-faster) published the checkpoint scheduling, graph capture, attention replay, distant-key split, bias rematerialization, message replay and SwiGLU routing derivative ideas. We implemented these independently and used two-call exchanges inspired by our Humming Bird selection work.

The FP8 concept builds on [Newjordan](https://github.com/newjordan/halo/blob/dbf7de10eb0229553a602025ebcbf5b490d199c8/competition/SUBMISSION.md). [Pranav Karra](https://huggingface.co/spaces/pranavkarra/halo-opt-inkling-writeup) inspired our separate [gradient audit](artifacts/hb_vjp_h200/quality/README.md). We wrote these experimental changes independently.

## Acknowledgment

- Rules read and accepted by: @thehimalayanleo, 2026-12-01
