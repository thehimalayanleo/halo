## A separate way to reduce expert memory

**The new version saved 20.25 GiB at 8K and 6.98 GiB at 16K.** In this two-shape comparison on Inkling-2-Mini, the control is the full-sweep candidate `ee0425c6`. The new code at `ac4fe7a9` changes the tensors retained by grouped matrix multiplication. When the weights are frozen, computing the input gradient needs the weights and offsets. Releasing the input activations frees memory. At 8K the measured saving agrees with 432 MiB across each of 48 retained calls. The number of retained calls can change with memory pressure, so the savings need not scale linearly.

| Shape | Control GiB | New GiB | Saved GiB | Control tok/s | New tok/s | Change |
|---|---:|---:|---:|---:|---:|---:|
| 8K × 1 | 112.02 | 91.77 | 20.25 | 6,242.4 | 6,239.2 | −0.05% |
| 16K × 1 | 121.87 | 114.89 | 6.98 | 5,751.9 | 5,841.8 | +1.56% |

Only the 16K throughput change exceeded the 1% noise margin. There the slowest new run beat the fastest control by 1.51%. At both shapes, the recorded losses and gradient norms matched exactly at all 25 steps across all six timed launches. These scalar checks cannot establish equality of every gradient element. Both versions updated 240 parameter tensors per step and passed all seven checks at each shape. The full 2.0668× result remains attached to the control. The new branch has two measured shapes.

```text
Clean ee0425c6 and ac4fe7a9 → same H200 and Hopper 1.3.0 image
  → discard one warm-up per side → 2 shapes × 2 versions × 3 repeats
  → compare batches, losses, gradient norms, peak allocations and throughput
```

From a clean checkout at ac4fe7a914cecb94523eeb049176aafe7d571438 with both revisions available, run inside the Halo container with dedicated writable cache and results mounts.

```bash
export OMP_NUM_THREADS=4 HF_HOME=/cache/hf HALO_IN_CONTAINER=1 HALO_DATA_ROOT=/cache/data
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
python scripts/benchmarks/reference/compare.py run inkling2-mini-sft-lora-1gpu --base ee0425c64da16a6669e86d4d690881bc2da1b6da --repeats 3 --points 8192x1,16384x1 --root /cache/independent --out /results/lean
```

Run `python3 verify.py` inside the follow-up evidence folder to audit the saved data. The [private branch](https://github.com/thehimalayanleo/halo-private/tree/opt-lean-replay/competition/artifacts/lean_replay) includes the 5090 component tests and the two H200 measurements.

### Regression checks

The initial run found two failures because the new module was missing from Halo's import table. Registering it beside the existing frozen bank module fixed both. The test still checks every import. No model code or benchmark changed after timing. The full rerun passed 898 tests and 4,158 subtests with 41 warnings. Four tokenizer tests skipped because the required Qwen and GPT-OSS files were absent from the local cache. On the full-sweep branch the separate import and documentation rerun passed 39 tests and 897 subtests.

```bash
python -m pytest -q -m cpu tests/cpu/conventions tests/cpu/kernels/test_grouped_mm_backward.py tests/cpu/kernels/test_supports_grouped_mm.py tests/cpu/models/test_inkling2*.py --tb=short
```
