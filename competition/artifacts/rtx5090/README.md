# Inkling 2 boundary checks on one RTX 5090

The prior private revision 817b93be passed 5/12 checks. The updated code passed all 12 and all nine tests in the fused GPU suite. All 122 Inkling 2 CPU tests also passed, including exact comparisons of logits on reused and fresh position buffers for both tiny text families. These are local diagnostics. The H200 score still belongs to 2f2609e0.

## Why the output changed

A masked single-token decode can enter eager attention with logits indexed by distance. Eager attention adds scores in key order. At 13 and 19 cached keys with extent 16, those dimensions disagreed. At 16 keys the shapes agreed and the answer silently differed by up to 0.375 in the BF16 test. Cached decode now follows the upstream eager path. That also removes the unused split-KV kernels from this training entry.

Convolutions reused old boundaries when the same position tensor acquired a new document. The update checks the tensor version, and skips caching on inference tensors. The fused single-row path detects a restart once per version and reads positions directly. It avoids constructing an index list for each convolution lag.

```text
Position buffer → check version → identify document starts
                                        ↓
           Single row, fused → pass positions to convolution
           Fallback → compute crossing taps for this version
                                        ↓
         Change positions in place → compare to fresh positions
```

## Timing scope

Each pair used fresh BF16 hidden states, an independent random output gradient and two identical copies of the positions. The same 2,304-channel width-four convolution ran in alternating order with synchronization on both sides of the timed region. We discarded two warm-ups, timed 12 pairs for each shape and checked exact equality of output, input gradient, weight gradient and bias gradient at the end of each block. Units in the JSON files are microseconds. Each factor is the previous median divided by the revised median.

| Length | Fresh plain | Fresh packed | Shared plain | Shared packed |
|---|---:|---:|---:|---:|
| 1,024 | 1.378× | 1.408× | 0.997× | 0.998× |
| 4,096 | 1.329× | 1.355× | 0.994× | 1.028× |
| 8,192 | 1.260× | 1.236× | 1.019× | 1.013× |

The geometric mean is 1.326× for a single call with fresh positions and 1.008× for 24 calls sharing positions. Three shared cases slowed down slightly. Neither test measures full training throughput. The comparison isolates the Python dispatch above a common fused convolution implementation.

## Replay

Use the Halo source root, with Python 3.12, PyTorch 2.11.0+cu128, Triton 3.6.0, Transformers 5.24.1, Liger 0.8.4 and PEFT 0.22.0. Use a fresh scratch directory. The standalone checks were run in an isolated package environment on the 5090 host. The official benchmark uses the Hopper image and one H200. To reproduce the previous boundary failures use the current check script with the prior Halo source on PYTHONPATH. A failing check writes the record before raising.

```sh
export PYTHONPATH="$PWD" PYTHONHASHSEED=42
root="$PWD"
scratch=$(mktemp -d)
python -m pytest -q tests/cpu/models/test_inkling2*.py
python -m torch.distributed.run --standalone --nproc_per_node=1 tests/gpu/kernels/test_inkling2_fused_kernels.py "$scratch/kernels.json"
python competition/check_inkling2_boundaries.py "$scratch/after.json"
mkdir -p "$scratch/baseline_copy/models/families"
git show 817b93be:halo/models/families/inkling2.py > "$scratch/baseline_copy/models/families/inkling2.py"
cd "$scratch"
python "$root/competition/compare_inkling2_conv.py"
python "$root/competition/compare_inkling2_conv.py" --shared
```
