# Private benchmark evidence

Measured commit `365638019af66e183f91b0e28899173e4e1330aa` on one Brev H200, using `public.ecr.aws/whitecircle/halo:hopper-1.3.0`, the image digest in `image.txt`, `OMP_NUM_THREADS=4` and `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`. Use a fresh writable cache at /cache/final and a writable /results mount.

```bash
env HALO_INKLING2_RETENTION=1 HALO_INKLING2_GRAPH=1 HALO_INKLING2_ATTENTION_REPLAY=1 HALO_INKLING2_DISTANT_KEYS=1 HALO_INKLING2_LORA=1 HALO_INKLING2_MESSAGE_REPLAY=1 HALO_INKLING2_COMPACT_EXPERTS=1 python scripts/benchmarks/reference/compare.py run inkling2-mini-sft-lora-1gpu --base db5cca3f2f529557a50dc9c76d116469dfbbdb32 --repeats 3 --points all --root /cache/final --out /results/full
python scripts/benchmarks/reference/compare.py report /results/full
```

Capacity search → two warm-up launches → interleaved stock and candidate repeats → kit checks → independent audit.

From this directory, run `python validate_runs.py` to cross-check the manifest source, logs, steps and recorded data and regenerate `repeats.csv`. Each timed launch has its own outcome. All successful launches have a recording. The stock source archive does not include a Git directory, so its recorded commit field can be null. The driver identifies both trees in `full/result.json`.

The pilot files are separate from scoring. `pilot.json` compares independently updated adapters. `fixed.json` restores the same weights for each forward and gradient comparison. `short2.json` tests the specialized expert projections on short inputs and compact routing on larger shapes before attention specialization. `band2.json` records fresh-input kernel tests, with the stride-only variant labeled s. `indexed.json` and `stride.json` contain kernel checks. `verify-stock.json` and `verify-verified.json` are independent 8K smoke tests using the manifest command. Additional strides can require extra compilation.

The audit also checks every optimizer step for all 240 adapter tensors, reconstructs throughput from steady tokens and elapsed time, and compares canonical row order across measured launches. The isolated indexed path is disabled in the measured command. The timing probes use matched adapter weights except for the first pilot, where each mode followed its own updates.
