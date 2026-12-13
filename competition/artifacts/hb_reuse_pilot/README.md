# Private residual pilot

These data do not replace the full submission run. The new path defaults to off. The 3.066980× reference sweep in the sibling hb_compact_h200 directory uses the unchanged path.

Preserve all weights and routes → reuse logits and weight derivatives in RMS backward → test the same batches and gradients → compare alternating launches → retain failed checks.

The new coefficient is r² times (w·dw + logits·dz) divided by the width, with r the inverse RMS. This avoids reducing another full hidden vector. The reordered FP32 calculation can change later training updates. The measured experiment uses frozen queries, width 2304, and one or four queries. Run the official driver in the same environment as the full sweep with HALO_INKLING2_REUSE_DOTS=1 added on both sides. Use commit b61b128caff0ac9b2200c319ffd903252f6d9953 for the experiment and separate output directories.

| Folder | Control | Points | Outcome |
|---|---|---|---|
| dots | 365638019af66e183f91b0e28899173e4e1330aa | 1024x1,2048x1,4096x1,8192x1,4096x5,16384x1 | 1.037077× raw. Mean loss failed at 2048x1 |
| stock3 | db5cca3f2f529557a50dc9c76d116469dfbbdb32 | 1024x1,2048x1,4096x1 | 3.363587× across this subset. All checks passed |

Both jobs used three interleaved repeats per side, 25 steps, seed 42 and the unmodified kit. Mean loss at 2K was 0.87818604 on the optimized control and 0.87379201 with reuse. The difference exceeded the limit by about 0.0000031. The direct stock test uses a different control and does not reverse that verdict. Reproduce both audits with python3 audit_dots.py dots and python3 audit_dots.py stock3. The former exits nonzero for the recorded failure.

The profile screen is an estimate from the previous optimized control. Run frontier_analysis.py with NumPy and the adjacent hb_compact_h200/full folder available. The timing model does not change the competition result.
