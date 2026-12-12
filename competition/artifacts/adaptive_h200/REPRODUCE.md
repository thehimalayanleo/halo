# Replay experiments on one H200

Use the public Halo Hopper 1.3.0 image with one GPU, a clean checkout at /workspace, a writable cache at /cache and a fresh output folder at /results. Put the scripts from this folder and the public sample in a separate directory mounted at /probes. Keep all generated data outside the checkout. The model is thinkingmachines/Inkling-2-Mini at fcd43a4241eb71e9f56f5f4d4bb125438cc613d9. Use HF_HOME=/cache/hf throughout. The download needs no credentials.

## Data

From the host, download the public first 100 UltraChat train_sft records as chat.json beside the scripts. The experiment used HuggingFaceH4/ultrachat_200k at revision 8049631c405ae6576f93f445c6b8166f76f5505a. The live rows endpoint can change. Check the hash before interpreting a new result as the same sample.

```bash
curl -fsSL 'https://datasets-server.huggingface.co/rows?dataset=HuggingFaceH4%2Fultrachat_200k&config=default&split=train_sft&offset=0&length=100' -o chat.json
echo 'd5fdd9f8a66aea4016adf07ce1dd9aa1a3c548111e98a8ce63e2d909e0ade143  chat.json' | sha256sum -c -
```

## Runs

Inside the image, run the commands individually. Use a fresh container for the reference driver. The experiments do not patch its code or supply its data. The pinned reference kit constructs its own training set. For the historical candidate, check out ee0425c64da16a6669e86d4d690881bc2da1b6da before running the reference driver. The scripts here run outside that tree.

```bash
cd /workspace
export OMP_NUM_THREADS=4 PYTHONPATH=/workspace PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export HF_HOME=/cache/hf HALO_IN_CONTAINER=1 HALO_DATA_ROOT=/cache/data
python -c 'from huggingface_hub import snapshot_download; snapshot_download("thinkingmachines/Inkling-2-Mini", revision="fcd43a4241eb71e9f56f5f4d4bb125438cc613d9")'
python /probes/guard.py
torchrun --standalone --nproc_per_node=1 tests/gpu/kernels/test_inkling2_fused_kernels.py /results/kernels.json
python /probes/resident.py
python /probes/transfer.py
bash /probes/fit.sh packed --cap-gib 32
bash /probes/fit.sh resident
cd /results && python /probes/audit.py
```

The layout selector in train.py serves only the 1,024-token demo. For this demo it uses the packed trainer below 64 GiB and requires at least 29 GiB. The 32 GiB cap applies to PyTorch's allocator on an H200. Physical memory, bandwidth and CUDA context costs still belong to that H200. The scripts save newly trained adapters under /cache/fit-packed and /cache/fit-resident. Each test reloads its own weights and re-evaluates the same eight unseen dialogues. A test of teacher-forced predictions cannot establish free-generation accuracy.

## Control

Both sides of resident.py use the compact output head. The control calls the underlying Halo expert class directly. The candidate calls its normal forward. Each pair starts from the same trainable weights, AdamW state, and CUDA RNG. Order alternates. The check compares loss, token accuracy, gradient norm, every clipped gradient and every updated trainable weight. Timers include forward, backward, gradient clipping and AdamW. They exclude state snapshots and comparison. Two warm-up pairs per shape are excluded. For a single row, each window must contain at least 128 supervised next-token targets. Otherwise the start advances 512 tokens until it does. Inputs are overlapping windows from one tokenized stream, so the pairs are timing repetitions. Sequence positions reset at dialogue boundaries, with the first incomplete window rebased. Multi-row batches use individual dialogues, longest first among those with at least 128 supervised targets in their first 1,024 tokens. Each update advances one dialogue. The suffix is truncated or right-padded with the end-of-text token, with padding excluded from loss. The fixed batches include 32K and the largest comparable shapes from the earlier sweep.

The two-family guard exercises one layer twice in separate checkpoint frames. The world-size test supplies a mocked world size of two. It checks dispatch only. The Qwen3 transfer test uses a random, small model. Neither test establishes distributed or production Qwen3 speed.

## Reference comparison

```bash
cd /workspace
python scripts/benchmarks/reference/compare.py run inkling2-mini-sft-lora-1gpu --base db5cca3f2f529557a50dc9c76d116469dfbbdb32 --points 8192x1 --root /cache/root-8k --out /results/ref-8k
```

Only a whole row with all required controls can replace the submitted headline. A single reference point is a diagnostic.

In the saved evidence directory, run `python3 verify_reference.py` to check the six timed recordings against the reference result. The two warm-up recordings are included separately. To reproduce the additional single-launch checks, use separate fresh containers and clean checkouts at d1860ea85077236e2cfd1d2e504e583befacbe47 and ee0425c64da16a6669e86d4d690881bc2da1b6da, in that order. Keep the same data root. Change the output directory to /results/candidate-check on the second run.

```bash
python scripts/benchmarks/reference/compare.py measure inkling2-mini-sft-lora-1gpu --point 8192x1 --root /cache/root-8k --out /results/release-check
```
