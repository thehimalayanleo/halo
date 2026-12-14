# Independent gradient check

Pranav Karra's [published comparison](https://huggingface.co/spaces/pranavkarra/halo-opt-inkling-writeup/blob/d4b5b7afaa62ef6acc945dfa026817cf554e4e99/WRITEUP.md) prompted us to test individual gradients and loss after a short training trajectory. Our experiment compares different paths, hardware and examples. We use BF16 experts in every arm.

Initialize the same 240 adapter tensors → compare unclipped gradients on 32 held-out prompts → run 16 single-example AdamW updates → evaluate the same 32 prompts again → compare the full parameter change and token-weighted losses to stock.

We take the first qualifying examples from 40 UltraChat train_sft rows starting at 100000 and 64 test_sft rows starting at 200. Keep at most 1,024 tokens per prompt and require at least 96 assistant labels. Pad with the end token and ignore padded labels. Assert unique prompt IDs and identical tensor hashes. The holdout plays no role in the update rule. Each run uses the Halo training path with checkpoints, rank 16, seed 42, learning rate 0.0001 and clipping at 1. The before angle measures implementation drift. After training, the models have followed different updates, so that angle includes training trajectory differences. The cumulative update is the final adapter vector minus the initial vector. A small mean loss difference alone says little about individual updates or convergence.

The pilot is separate. It uses 40 paired training batches, compressed and uncompressed projection paths and the same adapter weights on each step. Its reference is our prior optimized build.

## Files and replay

For each split download JSON from the Hugging Face datasets server at `https://datasets-server.huggingface.co/rows?dataset=HuggingFaceH4%2Fultrachat_200k&config=default&split=train_sft&offset=100000&length=40` and `https://datasets-server.huggingface.co/rows?dataset=HuggingFaceH4%2Fultrachat_200k&config=default&split=test_sft&offset=200&length=64`. Save as train.json and heldout.json. Each output records the actual token and label digests so a split revision can be detected.

Set up ~/halo-run with two clean Git checkouts named stock and verified at the revisions in runquality.sh. Place angle.py and the two JSON inputs under probes. Put launch.sh, quick.txt and runquality.sh in ~/halo-run. Create empty cache and results directories, then put the absolute path of the Hugging Face cache containing the pinned model snapshot in a one-line file named hfdir. Run `bash runquality.sh stock candidate residual compact` from ~/halo-run on one H200 with the benchmark image. Recompute the diagnostics in the parent evidence directory with angle_summary.py. The raw tensors are transient, only numerical diagnostics and hashes are archived.

The earlier fixed-weight pilot used separate input conversations. Its source files precision.py and speed_bf.py are included for inspection. Its chat.json and transient tensors are excluded here.
