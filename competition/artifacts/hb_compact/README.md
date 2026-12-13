# Inkling 2 Mini | Frozen experts and checkpoint memory

Private experiment on December 13, 2026. The last complete Halo H200 result is [2.940370×](../hb_h200/README.md). This experiment measures one expert block on an RTX 5090 with PyTorch 2.14.0+cu130. It cannot change the competition score.

## What changed

The earlier Humming Bird planner chooses a set of layer calls by measured time per byte, then exchanges up to two calls. Here the budget credits the minimum observed checkpoint storage of the same layer type only where already charged. A checkpoint can keep two shared source tensors and rebuild four loop messages. An isolated CPU example checked the three calls and their derivatives. The planner and message integration still need full-model validation.

For a frozen expert with hidden activation h and down matrix D, the route derivative equals the inner product of h and the gradient projected through D transpose. This lets backward discard the expanded expert output. The checkpoint reuses the combined result from that invocation only. The indexed Triton path builds tile offsets on the GPU and gathers the rows needed for each multiply. The rank, learned directions, token data and number of active experts stay unchanged. The sparse selection idea applies to scheduling only.

```text
Current tokens and route scores
  → sort all eight assignments per token
  → map row tiles to 128 experts on the GPU
  → gather into the gate projection
  → softcapped SwiGLU and frozen down projection
  → combine and save one result for this checkpoint
  → recompute the gate when needed
  → differentiate the route and both gates in one kernel
  → check output, input gradient and routing gradient
```

## Evidence

Each time in milliseconds covers the expert block forward and backward including Halo's counting sort. Input route selection, the router projection, attention, LoRA and optimizer are outside the measurement. The runner extracted the relevant functions and provided a single-rank wrapper. Synthetic BF16 weights have dimensions 128 × 2304 × 2304 and 128 × 1152 × 2304. The baseline is the previous packed implementation with PyTorch grouped matrix multiplication. Four input sets per shape alternate ordinary and skewed expert loads. Each mode used two discarded pairs then ten alternating timed pairs. Medians use CUDA events. Live memory is the allocation delta after forward, including the output. A positive saving applies to each call kept resident. GPU peak use across the full decoder remains unmeasured.

| Tokens | Resident ms | Ratio | Checkpoint ms | Ratio | Resident MiB saved | Max output error | Max error across outputs and gradients |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1,024 | 7.07 → 7.07 | 1.000× | 10.61 → 10.60 | 1.001× | 0.0 | 0.000% | 0.000% |
| 2,048 | 8.28 → 8.28 | 1.000× | 12.23 → 12.25 | 0.998× | 0.0 | 0.000% | 0.000% |
| 4,096 | 11.64 → 8.26 | 1.410× | 17.17 → 10.53 | 1.632× | 144.0 | 0.293% | 0.520% |
| 8,192 | 16.83 → 14.66 | 1.149× | 24.98 → 18.64 | 1.340× | 288.0 | 0.000% | 0.493% |
| 16,384 | 30.27 → 26.70 | 1.134× | 45.02 → 34.43 | 1.307× | 576.0 | 0.000% | 0.488% |
| 20,480 | 45.44 → 32.81 | 1.385× | 66.95 → 42.22 | 1.586× | 720.0 | 0.000% | 0.488% |

Relative errors use L2 norms. The original acceptance limits were 0.50% for outputs and 1.20% for gradients. An early 1,024-token indexed trial failed at 0.533% output difference. The final guard keeps the existing implementation below 4,096 total tokens. The 1,024 and 2,048 controls therefore compare the same path. The indexed implementation passed six fresh 4,096-token CUDA graph replays with identical output and gradients versus its own eager execution. An additional extracted GPU regression test compared three route distributions, including the case with 120 empty experts. A CUDA memcheck run covered one skewed checkpoint example. Native grouped matrix multiplication had failed capture on this 5090. The earlier H200 capture remains a separate observation.

[Raw paired times](timings.json) and [validation log](checks.txt) cover the final guarded experiment. The 5090 timings cannot predict the H200 ranking. Hardware, matrix multiplication libraries and the fraction of each step spent in experts differ.

## H200 validation still required

The new paths are off by default. Test the previous environment first, then add `HALO_INKLING2_MESSAGE_REPLAY=1`, then `HALO_INKLING2_COMPACT_EXPERTS=1`, then `HALO_INKLING2_INDEXED_EXPERTS=1`. Use the same batches and distinguish the effect of each toggle. Check every adapter gradient, the loss trajectory, peak allocation and fallback behaviour before a full stock comparison. Keep all nine matched shapes, the 32K capacity check and all three interleaved repeats. No preview belongs in the manifest.

The checkpoint exchanges build on our Humming Bird and SVD-OMP scheduling work. The [AdelZakirov team report](https://huggingface.co/spaces/pilgrim008/inkling-2-mini-lora-sft-4x-faster) described message recomputation, grouped expert projections and SwiGLU routing derivatives. This implementation uses our own fused kernels and a shared prefix of row tile counts for both projections and their adjoints.
