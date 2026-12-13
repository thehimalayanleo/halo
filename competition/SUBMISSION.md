# Inkling-2-Mini attention LoRA on one H200

**Track** `opt-inkling` · **Category** `sft-step-time` · **Planned public branch** `opt-inkling`

Team lead: @thehimalayanleo

## Result

The [reference row](artifacts/hb_h200/report.txt) measured **2.940370×** (2,425.7 to 7,132.3 tokens/s/GPU) across nine matched shapes on one NVIDIA Brev H200. The kit used 25 steps, three interleaved repeats per side and seed 42. All seven checks passed on every matched repeat. Stock ran out of memory at 32K. The candidate ran at 6,272.2 tokens/s/GPU there, excluded from the ratio.

## Mechanism

Profile bytes and elapsed time per loop call → retain calls by saved time per byte → exchange sets of up to two calls → replay the decoder with new input and position tensors if the whole decoder fits. On larger shapes the backward pass can reuse attention outputs and log normalizers inside a checkpoint. FlashAttention-3 supplies a shifted causal result outside the bias band. A Triton kernel incorporates that result into online softmax. Other kernels fuse LoRA updates, gate gradients and frozen norms. The head projects only supervised positions.

## Limits and verification

The code spends more activation memory to avoid recomputation. The largest mean loss difference was 0.443%. The largest first-step gradient norm difference was +4.46% at 16384x1. Comparing each slowest candidate repeat to each fastest stock repeat gives [a descriptive stress ratio](artifacts/hb_h200/repeat_audit.json) of 2.932895×. No multi-GPU performance claim.

## Reproduction

Run in the Halo Hopper 1.3.0 image at `444d1b625cd6` with a writable cache and output directory. The command below measures 8K. Use the [full run instructions](artifacts/hb_h200/README.md) to regenerate the aggregate.

```bash
env HALO_INKLING2_RETENTION=1 HALO_INKLING2_GRAPH=1 HALO_INKLING2_ATTENTION_REPLAY=1 HALO_INKLING2_DISTANT_KEYS=1 HALO_INKLING2_LORA=1 python scripts/benchmarks/reference/compare.py measure inkling2-mini-sft-lora-1gpu --point 8192x1
```

Built on White Circle Halo, Thinking Machines Inkling-2-Mini, UltraChat, FlashAttention-3 and Liger. [AdelZakirov’s team](https://huggingface.co/spaces/pilgrim008/inkling-2-mini-lora-sft-4x-faster) published the checkpoint scheduling, graph capture, attention replay, distant-key split, bias rematerialization, message replay and SwiGLU route derivative ideas. We implemented these independently and used two-call exchanges inspired by our Humming Bird selection work.

## Acknowledgment

- Rules read and accepted by: @thehimalayanleo, 2026-12-01
