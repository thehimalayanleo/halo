"""Modal B200/H200 launcher for Inkling-2-Mini anti-reward-hacking Offline GRPO.

Prerequisites:
    uv tool install modal && modal setup
    modal secret create huggingface-secret HF_TOKEN=hf_...
    modal secret create whitecircle-secret WHITECIRCLE_API_KEY=wcus-...

Usage:
    modal run projects/inkling-anti-hack/modal/train_modal.py --mode smoke
    modal run projects/inkling-anti-hack/modal/train_modal.py --mode train \
        --dataset-path /mnt/halo/data/scored_guarded.jsonl \
        --hub-model-id thehimalayanleo/inkling2-mini-anti-hack
"""

from __future__ import annotations

from pathlib import Path

import modal

REPO_ROOT = Path(__file__).resolve().parents[3]

app = modal.App("halo-inkling2-mini-anti-hack")

image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:blackwell-1.3.0")
    .entrypoint([])
    .run_commands(
        "pip install --upgrade 'typing_extensions>=4.14' 'aiohttp>=3.12' 'whitehalo==1.3.0'"
    )
    .env(
        {
            "HALO_IN_CONTAINER": "1",
            "PYTHONPATH": "/workspace",
            "CUDA_DEVICE_MAX_CONNECTIONS": "1",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "HF_HOME": "/mnt/halo/hf",
            "HF_DATASETS_CACHE": "/mnt/halo/hf/datasets",
            "TMPDIR": "/mnt/halo/tmp",
            "HALO_DATA_ROOT": "/mnt/halo",
        }
    )
    .add_local_dir(
        str(REPO_ROOT / "projects" / "inkling-anti-hack"),
        remote_path="/workspace/projects/inkling-anti-hack",
    )
)

volume = modal.Volume.from_name("halo-inkling-runs", create_if_missing=True, version=2)


@app.function(
    image=image,
    gpu="B200",
    volumes={"/mnt/halo": volume},
    secrets=[
        modal.Secret.from_name("huggingface-secret"),
        modal.Secret.from_name("whitecircle-secret"),
    ],
    timeout=4 * 3600,
)
def run_offline_grpo(
    dataset_path: str = "/mnt/halo/data/scored_guarded.jsonl",
    output_dir: str = "/mnt/halo/checkpoints/inkling2-mini-anti-hack",
    max_steps: int = -1,
    hub_model_id: str | None = None,
) -> int:
    import os
    import subprocess

    for subdir in ("hf", "hf/datasets", "tmp", "data", "checkpoints"):
        (Path("/mnt/halo") / subdir).mkdir(parents=True, exist_ok=True)

    os.chdir("/workspace")
    cmd = [
        "python",
        "scripts/training/grpo/offline.py",
        "projects/inkling-anti-hack/configs/inkling2-mini-offline-grpo.yaml",
        f"--dataset={dataset_path}",
        f"--output_dir={output_dir}",
        "--report_to=none",
    ]
    if max_steps > 0:
        cmd.append(f"--max_steps={max_steps}")
    if hub_model_id:
        cmd.extend(["--push_to_hub=true", f"--hub_model_id={hub_model_id}", "--hub_private_repo=true"])

    print("Running:", " ".join(cmd), flush=True)
    proc = subprocess.run(cmd, check=False)
    volume.commit()
    return proc.returncode


@app.local_entrypoint()
def main(
    mode: str = "smoke",
    dataset_path: str = "/mnt/halo/data/scored_guarded.jsonl",
    output_dir: str = "/mnt/halo/checkpoints/inkling2-mini-anti-hack",
    hub_model_id: str = "",
) -> None:
    steps = 10 if mode == "smoke" else -1
    rc = run_offline_grpo.remote(
        dataset_path=dataset_path,
        output_dir=output_dir,
        max_steps=steps,
        hub_model_id=hub_model_id or None,
    )
    if rc != 0:
        raise SystemExit(rc)
