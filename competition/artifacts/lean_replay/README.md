# Lower memory use for frozen Inkling experts

A grouped matrix multiply normally saves both operands for its backward pass. If the weights are frozen, the input gradient needs only the weights and offsets. Releasing the two unused activation tensors saves **432 MiB per retained call at 8K**. This measurement uses the real Inkling expert layer with random weights on one RTX 5090. It isolates autograd storage from the separate H200 sweep at ee0425c6.

```text
Sorted tokens A × expert weights B
               |
       which gradients?
      /        |         \\
   dA only   dB only    both
   save B    save A     save A and B
      \\        |         /
        keep offsets
               |
     same grouped backward
```

Inkling routes each token to eight experts. The discarded BF16 matrices have 2,304 and 1,152 columns. For a retained call the predicted saving is 2 × 8 × (2,304 + 1,152) bytes per token. Every timed pair matched the prediction to within 0.1 MiB and had exactly equal outputs and input gradients. At 8K, 48 retained calls would save 20.25 GiB of activation storage. That is a projection. It excludes other allocations and changes in the number of admitted calls.

| Tokens | Calls | Control → new live MiB | Saved MiB | Control → new median ms |
|---:|---:|---:|---:|---:|
| 1,024 | 1 | 132.4 → 78.4 | 54 | 9.47 → 9.46 |
| 2,048 | 1 | 263.7 → 155.7 | 108 | 11.20 → 11.29 |
| 4,096 | 1 | 526.2 → 310.2 | 216 | 13.47 → 13.44 |
| 8,192 | 1 | 1,051.3 → 619.3 | 432 | 19.51 → 19.45 |
| 16,384 | 1 | 2,101.4 → 1,237.4 | 864 | 45.92 → 46.10 |
| 20,480 | 1 | 2,626.5 → 1,546.5 | 1,080 | 64.24 → 64.25 |
| 32,768 | 1 | 4,201.8 → 2,473.8 | 1,728 | 64.60 → 64.64 |
| 8,192 | 8 | 8,698.3 → 5,242.3 | 3,456 | 153.33 → 153.28 |

At eight calls, incremental peak memory fell from 8,986.6 to 5,603.1 MiB. The test reuses one frozen block with residual connections. It forces retention on both sides to isolate the change. Timings start after garbage collection and synchronization, include checkpointed forward and backward, and end after CUDA synchronization. Orders alternate on fresh random inputs. Two warm-up pairs precede ten timed pairs per row. Live memory is allocated bytes above the pre-forward baseline, measured after the forward. The timing differences are small and mixed.

The first pilot caught memory being reclaimed inside the measurement. The second included first-call allocations in the warm-up. The final run uses a non-recording predicate, collects garbage before measuring and applies the memory threshold to timed pairs. All pairs, including warm-ups, check numerical equality. Ten CPU tests and seven GPU checks for grouped GEMM passed in the local 5090 environment. The 5090 used PyTorch 2.11.0+cu128 and Transformers 5.24.1.

## Reproduce

From the lean branch root with the Halo dependencies on one supported CUDA device, run the following. The control module comes from the known H200 commit.

```bash
root=$PWD
d="$root/competition/artifacts/lean_replay"
scratch=$(mktemp -d)
git show ee0425c64da16a6669e86d4d690881bc2da1b6da:halo/kernels/grouped_mm.py > "$scratch/control.py"
python -m pytest -q -m cpu tests/cpu/kernels/test_grouped_mm_backward.py tests/cpu/kernels/test_supports_grouped_mm.py
torchrun --standalone --nproc_per_node=1 tests/gpu/kernels/test_grouped_mm_empty_groups.py
export PYTHONPATH="$root:$scratch:$root/competition/artifacts/frozen_replay"
export PYTORCH_ALLOC_CONF=expandable_segments:True
cd "$scratch"
python "$d/lean.py"
cd "$d" && python verify.py
```

The final command audits the archived JSON on CPU. The fresh block measurements are in the scratch directory.

## Full model on H200

The [two-shape comparison](h200/README.md) measured 20.25 GiB less peak memory at 8K and 6.98 GiB less at 16K. All recorded losses and gradient norms matched at both shapes.
