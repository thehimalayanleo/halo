# Faster completion-only training on Inkling

**Decision.** Keep the compact frozen output head for a new H200 comparison. On one RTX 5090, the change won 65 of 72 timed updates on a reduced model. It took 8.695 s in total versus 8.925 s, a 1.0264× throughput ratio. The earlier H200 result of 1.9024× belongs to a different comparison at commit `2f2609e0`. Do not multiply the ratios.

## Where the work disappears

```text
All tokens → transformer → shift labels → frozen CUDA BF16 head?
                                            │
                         no → existing chunked loss
                                            │ yes
                                            ↓
                    select supervised rows in sequence order
                         ↓                          ↓
                    empty set                 ≤ 2,048 at once
                         ↓                          ↓
                    zero sum               projection + Liger CE
                         ↓                          ↓
                    zero gradient          scatter hidden gradients
                         └─────────────┬────────────┘
                                       ↓
                    original denominator and optimizer update
```

An ignored label contributes zero direct gradient at the output. Its context can still affect later tokens through attention. Only the last projection skips rows. For each retained row, Liger reuses BF16 logits for their gradients and accumulates losses in FP32. Trainable output weights follow the previous implementation. Mask discovery and bounds validation can synchronize the GPU. The timings include those costs.

## Independent LoRA training runs

A random 8-layer Inkling Loop text model, width 128, keeps the full 200,058-class head. It runs BF16, attention LoRA rank 16, alpha 32, reentrant checkpointing, gradient clipping at 1 and fused AdamW at 0.0001. Each pair starts from equal weights and uses separate optimizer states, alternating execution order. Reported step times cover forward, backward, clipping and the update, with CUDA synchronization. They exclude input preparation. We omit step 1 from timing and mean loss, and check loss on all 25 steps.

| Seed | Old median ms | New median ms | Speed ratio | Faster updates | Mean loss change |
|---|---:|---:|---:|---:|---:|
| 42 | 123.47 | 120.08 | 1.0282× | 20/24 | −0.000116% |
| 43 | 123.48 | 119.33 | 1.0347× | 22/24 | −0.000187% |
| 44 | 123.44 | 119.60 | 1.0321× | 23/24 | +0.000204% |

The first 100 UltraChat train_sft dialogues, rendered with Inkling's template, yielded 198 full 512-token windows with assistant targets. Each seed sampled 100 windows without replacement in batches of four. The same windows can occur across seeds. Assistant tokens accounted for 80.04% of the 147,456 timed positions after the label shift. These windows use template assistant masks and discard partial tails. They differ from the reference kit's packing and sampling.

The largest relative loss difference across 75 updates was 0.00639%. The LoRA parameters diverged slightly, with final L2 distances of 0.0090 to 0.0115. This checks short-run stability on a small model. It cannot establish trained answer quality, long-run equivalence or a full-size H200 speedup. See [trajectory.json](trajectory.json) and [counts.json](counts.json).

## Isolated output head with checkpoint weights

The BF16 unembedding matrix comes from Inkling-2-Mini. Inputs are random width-2,304 hidden states, with real token targets and masks from the first 4, 16 or 64 windows. Each result uses two warm-up pairs and six timed pairs with alternating order. Peak extra memory counts CUDA allocations above live inputs in decimal GB. Timings include gradient computation.

| Positions | Supervised | Old → new ms | Speed ratio | Peak extra GB |
|---:|---:|---:|---:|---:|
| 2,048 | 1,504 | 27.89 → 18.98 | 1.470× | 2.47 → 0.63 |
| 8,192 | 6,651 | 112.39 → 82.56 | 1.361× | 4.95 → 0.89 |
| 32,768 | 27,124 | 450.15 → 335.30 | 1.343× | 5.07 → 1.00 |

Correct counts agreed. The worst relative hidden-gradient error was 0.143% and the largest relative loss error was below 0.00002% in [unembed.json](unembed.json). The 32,768 positions combine 64 windows and do not represent one long attention pass.

## What else we tried

At 8,192 synthetic positions with half supervised, [skipping rows and freeing tensors earlier](compact.json) yielded 1.897×, [adding the fused BF16 path](frozen.json) gave 2.148× and [aligning row strides with a direct kernel call](aligned.json) gave 2.096×. We kept the faster Liger implementation. With every label supervised it still reached 1.132×. These are separate paired experiments against the same parent. The two rejected prototypes are retained as measurements only.

The [matched synthetic updates](step.json) held optimizer and parameter state equal within each pair. At 4,096 positions and half supervised, medians improved from 94.51 to 84.38 ms. That test omits checkpointing. All [11 GPU checks](kernels.json) passed, including trainable and frozen heads on text and vision-language models, invalid labels, and zero, one, 2,047, 2,048 and 2,049 retained rows. The maximum relative parameter-gradient error against upstream on the tiny frozen text and VLM cases was 2.21%, within the test's 3% tolerance.

## Reproduce

Run from the candidate checkout on a dedicated CUDA machine with Halo dependencies, PyTorch 2.11.0+cu128, Transformers 5.24.1, PEFT 0.22.0 and Liger 0.8.4. Set INKLING_FILE to the absolute path of the original single safetensors file at revision fcd43a4241eb71e9f56f5f4d4bb125438cc613d9. Use a scratch directory to keep the recorded JSON intact. The expected tokenized sample hash guards against upstream drift.

```bash
set -eu
root=$PWD
scratch=$(mktemp -d)
git show d1860ea85077236e2cfd1d2e504e583befacbe47:halo/models/families/inkling2.py > "$scratch/old.py"
cp halo/models/families/inkling2.py "$scratch/frozen.py"
cp competition/artifacts/head5090/*.py "$scratch/"
cd "$scratch"
export PYTHONPATH="$scratch:$root" PYTORCH_ALLOC_CONF=expandable_segments:True PYTHONHASHSEED=42
url=https://huggingface.co/thinkingmachines/Inkling-2-Mini/resolve/fcd43a4241eb71e9f56f5f4d4bb125438cc613d9
for file in tokenizer.json chat_template.jinja; do curl -fsSL "$url/$file" -o "$file"; done
curl -fsSL 'https://datasets-server.huggingface.co/rows?dataset=HuggingFaceH4%2Fultrachat_200k&config=default&split=train_sft&offset=0&length=100' -o chat.json
python sample.py
python measure.py
python measure.py "$INKLING_FILE"
python step.py
python trajectory.py
python -m torch.distributed.run --standalone --nproc_per_node=1 "$root/tests/gpu/kernels/test_inkling2_fused_kernels.py" "$scratch/kernels.json"
```

## Promotion criterion

Run the original H200 Halo reference sweep against the declared base. Require all loss and data checks to pass, then compare with the prior branch on the same hardware. The strongest test for this candidate is a separate paired H200 comparison against d1860ea8. Only a fresh measurement can replace the H200 result.
