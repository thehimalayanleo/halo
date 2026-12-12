# Train Inkling-2-Mini on a single 32 GB GPU

**The question** was whether a frozen expert must run its forward computation twice when gradient checkpointing is on. On a single RTX 5090, we avoided the second execution on all 48 calls at 1,024 tokens. The full checkpoint fit on the card. The same LoRA update went from **966.8 to 802.7 ms** with a stronger packed-weight control, a **1.2045× throughput ratio**. Peak allocated memory went from **24.01 to 25.83 GiB**. One separate run trained the same adapter from scratch in 26 updates and reproduced its SHA-256.

This is a private research harness based on Halo d75893d1. It runs independently of the competition entry point. No reference kit files are changed. The comparison measures the effect of retaining expert activations inside this packed trainer. It does not measure a gain over stock Halo, a new H200 score, or a ranking.

## Mechanism

```text
Full pinned checkpoint → packed NVFP4 / MXFP8 experts on GPU
                                    ↓
                  restore one projection in BF16
                                    ↓
                forward through the frozen expert
                                    ↓
          training + reentrant frame + space available?
                     /                         \
                    yes                         no
                     ↓                           ↓
         retain local derivative graph      ordinary checkpoint
                     ↓                           ↓
         use graph with incoming gradient   recompute on backward
                     \                         /
                      ↓                       ↓
                  attention LoRA gradients → AdamW
```

Every invocation gets its own Halo recompute slot, including the three passes through the middle twelve layers. In the retained path the original pass runs with a detached differentiable input. A small autograd bridge applies the saved vector-Jacobian product to the incoming gradient when the checkpoint replays. Each slot is consumed within that frame. No expert output is reused across different calls or examples. The original weights remain frozen. Every token keeps its original context and top-eight routing.

The two reusable expansion buffers hold BF16 weights for gate/up and down. The packed matrix multiplication saves the packed source and offsets for backward. It never depends on the current contents of a shared scratch tensor. At the admission decision, CUDA allocated memory must be below 26 GiB. This is a threshold for accepting a new retained call, **not a peak memory cap**. It leaves room for later layers and temporary allocations. At 4 × 512 only 28 of 48 calls were retained. The prototype assumes one process, one GPU, a single CUDA stream, frozen deterministic experts and first-order gradients. It has no distributed or concurrent-stream guarantee.

## Full-model measurements

One GeForce RTX 5090. All 24 layers, 48 calls, 128 experts per layer, width 2,304. The base is thinkingmachines/Inkling-2-Mini at fcd43a4241eb71e9f56f5f4d4bb125438cc613d9. Halo provides the Inkling patches, attention, routing sort, gather, unpermute and scoped checkpointing. The independent trainer uses PEFT attention LoRA with rank 16, alpha 32 and zero dropout, 7,716,864 trainable parameters, seed 42, clipping at 1 and fused AdamW with learning rate 0.0001. It uses direct training calls, outside Halo's reference Trainer. Weight conversion was checked against Transformers on four experts for each of layers 0, 11 and 23 in both projections. The full comparison shares the decoder on both sides.

| Batch × sequence | Timed pairs | Retained calls | Median control → candidate | Throughput | Max allocated GiB |
|---|---:|---:|---:|---:|---:|
| 1 × 1,024 | 25 | 48 | 966.8 → 802.7 ms | 1.2045× | 24.01 → 25.83 |
| 1 × 512 | 6 | 48 | 914.1 → 701.6 ms | 1.3028× | 21.25 → 23.12 |
| 2 × 512 | 6 | 48 | 1,039.8 → 785.6 ms | 1.3235× | 22.12 → 25.82 |
| 4 × 512 | 6 | 28 | 1,382.7 → 1,203.6 ms | 1.1488× | 23.85 → 28.32 |

The 1,024-token control keeps each recomputed projection's private BF16 buffer until its immediate backward, saving a second decode. The three 512-token controls expand weights again for backward. Compare within each row. Each pair starts from the same model parameters, optimizer state and CUDA RNG. The order alternates. One update per shape warms up both paths. CUDA-synchronized times cover forward, backward, gradient clipping and optimizer update. They exclude data preparation, restoration and measurement checks. All 43 timed pairs had identical loss, token accuracy, gradient norm, clipped adapter gradients and updated adapter weights.

[Raw 1,024-token comparisons](long_steps.json) · [512-token comparisons](full.json) · [Independent training](train.json) · [Separate resident BF16 block test](block.json). The block test uses random weights at real expert dimensions with 6 timed pairs and 2 warm-ups per size. It matched forward values and input gradients exactly, and ran 1.43× to 1.49× faster across seven sizes. The unbounded single-block test does not predict the memory use of retaining every layer.

## Adapter check

The first 100 dialogues from HuggingFaceH4/ultrachat_200k train_sft at revision 8049631c405ae6576f93f445c6b8166f76f5505a produced 66 distinct eligible dialogues. We used their first 1,024 positions with the pinned template's assistant mask. Dialogues 1 to 26 supplied one warm-up update and 25 timed updates. The next eight formed a small held-out check with 6,781 supervised tokens. Token-weighted loss fell from 1.1404 to 0.9777. Teacher-forced token accuracy rose from 70.68% to 72.10%. These checks do not measure generated answer quality. This is a separate adapter from the fine-tuning entry.

After saving, we zeroed all trainable parameters, restored them and recovered identical metrics for each of the eight dialogues. The [round trip](roundtrip.json) also matched the independent training run's byte-identical adapter. The independent run peaked at 25.69 GiB. Its 26 synchronized updates took 20.96 s in total excluding model load, data preparation, evaluation and saving.

## Reproduce on a dedicated GPU

Use a clean checkout of this branch with Halo dependencies. The tested versions were PyTorch 2.11.0+cu128, Triton 3.6.0, Transformers 5.24.1, PEFT 0.22.0, Liger 0.8.4 and Python 3.12. Run from the repository root in an empty scratch directory, with INKLING_FILE set to the absolute path of the pinned model-00001-of-00001.safetensors. Only the standalone training command is needed to produce the adapter. Run each comparison in its own scratch directory to preserve the outputs.

```bash
set -eu
root=$PWD
src="$root/competition/artifacts/frozen_replay"
scratch=$(mktemp -d)
cd "$scratch"
export PYTHONPATH="$root" PYTORCH_ALLOC_CONF=expandable_segments:True PYTHONHASHSEED=42 HF_HUB_OFFLINE=1
ln -s "$INKLING_FILE" model-00001-of-00001.safetensors
url=https://huggingface.co/thinkingmachines/Inkling-2-Mini/resolve/fcd43a4241eb71e9f56f5f4d4bb125438cc613d9
for f in config.json tokenizer.json chat_template.jinja; do curl -fsSL "$url/$f" -o "$f"; done
curl -fsSL 'https://datasets-server.huggingface.co/rows?dataset=HuggingFaceH4%2Fultrachat_200k&config=default&split=train_sft&offset=0&length=100' -o chat.json
python "$src/long_sample.py"
python "$src/full.py" --train
```

For the 25-pair control replace the last command with `python "$src/full.py" --long`. For the other shapes use `python "$src/sample.py"` then `python "$src/full.py"`. For the resident-weight block test use `python "$src/profile_moe.py"`. Compare the tokenized data digests against counts.json and long_meta.json. Run `python verify.py` from the archived evidence directory for the CPU audit. The adapter SHA-256 is 4db10a020360dc9c8ca82548f3ec510e705634fdd7dee66750b133d1cafd737a. Reproduction on different software or GPUs can change timing and rounding.

## Competition decision

Retain the release branch until an H200 rerun validates the resident BF16 variant under the original recipe. Use the frame-local retention logic on the frozen single-rank MoE path, budget from measured free memory, and evaluate all nine comparable shapes plus the 32K capacity point. Test the shortest sequences first. The historical 1.9024× H200 comparison was recorded at 2f2609e0. Multiplying that result by this local ratio would be invalid.
