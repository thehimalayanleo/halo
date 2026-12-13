# Private benchmark evidence

Measured commit `444d1b625cd669d49041e44d35c7d090936c63cc` on one Brev H200, using `public.ecr.aws/whitecircle/halo:hopper-1.3.0`, the image digest in `image.txt`, `OMP_NUM_THREADS=4` and `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`. Use a fresh writable cache at /cache/final and a writable /results mount.

```bash
env HALO_INKLING2_RETENTION=1 HALO_INKLING2_GRAPH=1 HALO_INKLING2_ATTENTION_REPLAY=1 HALO_INKLING2_DISTANT_KEYS=1 HALO_INKLING2_LORA=1 python scripts/benchmarks/reference/compare.py run inkling2-mini-sft-lora-1gpu --base db5cca3f2f529557a50dc9c76d116469dfbbdb32 --repeats 3 --points all --root /cache/final --out /results/full
python scripts/benchmarks/reference/compare.py report /results/full
```

Capacity search → two warm-up launches → interleaved stock and candidate repeats → kit checks → independent audit.

From this directory, run `python validate_runs.py` to cross-check the manifest source, logs, steps and recorded data and regenerate `repeats.csv`. Each timed launch has its own outcome. All successful launches have a recording. The stock source archive does not include a Git directory, so its recorded commit field can be null. The driver identifies both trees in `full/result.json`.

The standalone diagnostics are separate from scoring. `verify-1024.json` uses the benchmark loader and fixed weights across eight distinct batches. The reference mode disables the accelerated family kernels. Direct begins with a profiling step. Fused adds the guarded rank-16 projection. Capture uses the same fused path with a decoder graph. The 4K transitions in `fallback.json` test graph reuse and recovery after returning to eager execution. `suite5.json` records the GPU kernel checks.
