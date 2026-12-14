# Private benchmark evidence

Measured commit `7fa0cb82075944baae4c391cd16f86aac2fc66f4` on one Brev H200, using `public.ecr.aws/whitecircle/halo:hopper-1.3.0`, the image digest in `image.txt`, `OMP_NUM_THREADS=4` and `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`. Use a fresh writable cache at /cache/final and a writable /results mount.

```bash
env HALO_INKLING2_RETENTION=1 HALO_INKLING2_GRAPH=1 HALO_INKLING2_ATTENTION_REPLAY=1 HALO_INKLING2_DISTANT_KEYS=1 HALO_INKLING2_LORA=1 HALO_INKLING2_MESSAGE_REPLAY=1 HALO_INKLING2_COMPACT_EXPERTS=1 HALO_INKLING2_REUSE_DOTS=1 HALO_INKLING2_SCALED_VJP=1 python scripts/benchmarks/reference/compare.py run inkling2-mini-sft-lora-1gpu --base db5cca3f2f529557a50dc9c76d116469dfbbdb32 --repeats 3 --points all --root /cache/final --out /results/full
python scripts/benchmarks/reference/compare.py report /results/full
```

Capacity search → two warm-up launches → interleaved stock and candidate repeats → kit checks → independent audit.

From this directory, run `python validate_runs.py` to cross-check the manifest source, logs, steps and recorded data and regenerate `repeats.csv`. Each timed launch has its own outcome. All successful launches have a recording. The stock source archive does not include a Git directory, so its recorded commit field can be null. The driver identifies both trees in `full/result.json`.

The four-shape pilot in `precision.json` compares fixed-weight losses, timings and gradients to the compact predecessor. Recompute with `python select_pilot.py` and `python angle_summary.py`. Forward FP8 failed the pilot. The separate [held-out study](quality/README.md) compares to stock. The two verify files are 8K smoke tests and are excluded from scoring.
