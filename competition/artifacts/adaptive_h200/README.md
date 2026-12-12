# Frozen expert replay on one H200

**Private Halo research | December 12, 2026 | Inkling-2-Mini**

**Decision.** Keep the existing opt-inkling release separate. On this H200, retaining frozen expert graphs made 39 of 40 paired training updates faster. The median throughput ratio was highest at 4,096 tokens (1.0924×). Across ten shapes, the geometric mean of the ratios was 1.0377×. All 40 timed updates produced exactly matching losses, token accuracies, gradient norms, clipped gradients and updated adapter parameters. The largest memory increase was at 8,192 × 1, from 63.74 to 112.42 GiB. This is a tradeoff for dedicated GPUs with spare memory.

## What happens during training

```text
                      Inkling attention LoRA
                                 |
              choose a layout for the standalone trainer
                 /                                  \
        <64 GiB available                       >=64 GiB available
        packed weights                           resident BF16
        decode on demand                         Halo EP on one GPU
                 \                                  /
                  frozen deterministic expert call
                              |
           reentrant checkpoint with spare memory?
                 /                           \
             yes                              no
     retain local derivative graph       ordinary recomputation
      in this frame and call only               |
                 \                           /
                    apply incoming gradient
                              |
                 update the attention adapter
                              |
                 reload and check predictions
```

The production change is the resident path, applied to Halo's Inkling-2-Mini and Qwen3 MoE expert layers. The standalone training demo also supports packed weights. Each retained invocation runs its original computation on a detached input that can receive gradients. When the checkpoint needs the same invocation again, a small autograd function supplies the saved output and applies its local derivative to the incoming gradient. The graph lives inside one checkpoint frame. This matters because twelve of Inkling's layers run three times each.

## Full-model diagnostic

The control and candidate both use the compact frozen output head, the same 24 layers, 48 expert calls, rank-16 attention LoRA and 7,716,864 trainable parameters. Only retention changes. Numbers below show four measured update pairs per shape after two warm-up pairs. Timing includes the forward pass, backward pass, clipping and fused AdamW. Peak means maximum allocated GPU memory seen in a measured step. The ratio is median control time divided by median candidate time.

| Sequence × batch | Retained / 48 | Control ms | Replay ms | Ratio | Peak GiB, control / replay |
|---|---:|---:|---:|---:|---:|
| 1024x1 | 48 | 695.4 | 679.4 | 1.0236× | 51.28 / 57.43 |
| 8192x1 | 48 | 1568.2 | 1444.0 | 1.0860× | 63.74 / 112.42 |
| 2048x1 | 48 | 688.2 | 680.6 | 1.0112× | 53.06 / 65.40 |
| 4096x1 | 48 | 867.3 | 794.0 | 1.0924× | 56.62 / 80.96 |
| 16384x1 | 21 | 2994.5 | 2897.8 | 1.0334× | 77.98 / 122.53 |
| 4096x5 | 15 | 3722.2 | 3635.5 | 1.0239× | 85.10 / 124.88 |
| 1024x16 | 21 | 2822.9 | 2722.9 | 1.0367× | 77.98 / 122.53 |
| 2048x8 | 21 | 2962.0 | 2864.4 | 1.0341× | 77.98 / 122.53 |
| 8192x2 | 21 | 3105.8 | 3005.4 | 1.0334× | 77.98 / 122.53 |
| 32768x1 | 4 | 5916.1 | 5882.6 | 1.0057× | 106.46 / 123.43 |

One 16K update was 0.6% slower. The 32K improvement is small enough that timing noise remains a plausible explanation. Summing all timed steps gives a 1.0290× ratio. These repeated, overlapping windows do not establish a general speed or quality guarantee.

**Input checks.** A pilot stopped on a zero gradient. Windows now require at least 128 supervised next-token targets. The minimum observed was 142. A separate attempt reached a Halo guard against multiple packed rows with internal document resets. The complete run used a single packed row or one right-padded dialogue per batch row, leaving Halo's boundary checks in place. Both incomplete attempts were excluded.

## Training with two memory budgets

Each run starts a fresh adapter, trains on 26 distinct UltraChat dialogues and evaluates on the next eight. Each dialogue contributes a 1,024-position window. Both adapters reproduced their own teacher-forced results exactly after a save, clearing parameters and reloading. The two layouts have different hashes and slightly different predictions. The cross-layout comparison does not establish numerical equivalence.

| Layout | Peak allocation | Median update after first | Held-out loss | Held-out token accuracy |
|---|---:|---:|---:|---:|
| Packed, H200 allocator capped at 32 GiB | 25.74 GiB | 680.4 ms | 1.1412 → 0.9784 | 70.79% → 72.29% |
| Resident BF16, H200 | 57.35 GiB | 666.7 ms | 1.1418 → 0.9775 | 70.74% → 72.22% |

The held-out sample contains 6,781 supervised next-token predictions. It does not test generated answers. The packed run uses the H200's compute and bandwidth under a PyTorch allocation limit. The earlier physical 5090 test remains a separate experiment.

## Scope and safety checks

All 11 Inkling GPU kernel checks passed. The two layer classes matched the control in all 12 guard cases. Only the eligible case used retained graphs. Forced low headroom, a trainable router, non-reentrant checkpointing, evaluation and a mocked two-rank world used the original computation. An eight-layer random Qwen3 MoE model matched all logits and attention gradients at lengths 63, 128 and 511. This establishes a transfer check only. Distributed operation and production Qwen3 speed remain unmeasured.

The guard estimates headroom from the allocator limit, current allocation, token count and an allowance for the sorted expert call. It assumes a dedicated GPU. Competing processes can consume memory outside that estimate. The path supports first-order gradients. The layout selector is confined to the standalone 1,024-token training demo.

## Halo reference comparison

**At 8,192 × 1, Halo measured 2.2827× the stock throughput.** Its unchanged reference driver ran one discarded warm-up for each version and three interleaved launches per version on the same GPU. Every launch had 25 training updates. Steps 6 through 25 supplied 163,840 tokens per measurement. The data, batch digests, order, finite loss, first loss, loss band and mean loss checks all passed. Mean loss was 0.850937 for stock and 0.850798 for the candidate.

| Version | Three timed launches, tokens/s/GPU | Median | Peak allocated |
|---|---|---:|---:|
| Stock Halo db5cca3f | 2,739.13 / 2,733.24 / 2,733.51 | 2,733.51 | 84.21 GiB |
| Candidate ee0425c6 | 6,241.56 / 6,239.92 / 6,227.47 | 6,239.92 | 112.02 GiB |

This reference comparison includes the earlier Inkling optimizations, compact output head and new expert path together. The candidate required 27.81 GiB more peak allocation than stock. Only one reference point was run. Halo's result records the other points as missing. The ten diagnostic shapes above isolate expert replay and use a different workload.

**Compared with the protected release.** We also ran one separate Halo `measure` launch per checkout with the same batch and dataset digests, 25 updates each. The release (d1860ea8) measured 5,614.70 tokens/s at 64.01 GiB. The candidate (ee0425c6) measured 6,228.37 at 112.02 GiB, a 10.93% throughput improvement for an extra 48.02 GiB. The release ran first. This single pair provides a diagnostic, with no repeat-based noise estimate. The loss at step 25 differed by 0.000014. Only the comparison isolating replay above matched gradients and updates exactly.

## Provenance

The private branch is `opt-adaptive-h200`. The tested code is `ee0425c64da16a6669e86d4d690881bc2da1b6da`. The protected release stays at `d1860ea8`. The historical full reference ratio of 1.9024× was measured at `2f2609e0`. Ratios from the different controls cannot be multiplied.

Brev NVIDIA H200, driver 580.196.07, public Halo Hopper 1.3.0 image with digest `sha256:aaeab65bf047504335f83964f88e41575e0d7d4b7e3562392b68f297701425c5`, torch 2.11.0+cu130, Transformers 5.24.1, PEFT 0.22.0. See REPRODUCE.md in the evidence folder for the data, commands and limitations. From that directory run `python3 audit.py` to check the saved diagnostics on CPU.
