"""Modal B200/H200 launcher for Inkling-2-Mini Loop-Gate LoRA (SFT + Offline GRPO) & SP-Lens.

No WhiteCircle API key required — runs directly on Modal using Halo 1.3.0 (Dec 2 update with
Inkling-2 thinking + tool-call support and H100/H200 backward fix).

Prerequisites:
    uv tool install modal && modal setup
    modal secret create huggingface-secret HF_TOKEN=hf_...

Usage:
    # 1. Prepare 427 MBPP train tasks on Modal Volume
    modal run projects/inkling-anti-hack/modal/train_modal.py --stage prepare-mbpp
    # 2. Loop-Gate + Attention LoRA SFT warmup on Inkling-2-Mini (1x B200 or H200)
    modal run projects/inkling-anti-hack/modal/train_modal.py --stage sft --max-steps 50
    # 3. Loop-Gate + Attention LoRA Offline GRPO on Inkling-2-Mini
    modal run projects/inkling-anti-hack/modal/train_modal.py --stage grpo --hub-model-id thehimalayanleo/inkling2-mini-splens-lora
    # 4. Fit 3-pass SP-Lens + benchmark Triton fused decode + evaluate HumanEval vs HumanEval+
    modal run projects/inkling-anti-hack/modal/train_modal.py --stage eval-splens
"""

from __future__ import annotations

from pathlib import Path

import modal

REPO_ROOT = Path(__file__).resolve().parents[3]

app = modal.App("halo-inkling2-mini-splens-lora")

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
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=4 * 3600,
)
def run_stage(
    stage: str = "sft",
    dataset_path: str = "/mnt/halo/data/mbpp_sft_train.jsonl",
    output_dir: str = "/mnt/halo/checkpoints/inkling2-mini-loop-gate",
    max_steps: int = -1,
    hub_model_id: str | None = None,
) -> int:
    import os
    import subprocess

    for subdir in ("hf", "hf/datasets", "tmp", "data", "checkpoints", "results"):
        (Path("/mnt/halo") / subdir).mkdir(parents=True, exist_ok=True)
    os.chdir("/workspace")

    if stage == "prepare-mbpp":
        cmd = [
            "python",
            "projects/inkling-anti-hack/eval/humaneval_plus_eval.py",
            "prepare-mbpp",
            "--out-dir",
            "/mnt/halo/data",
        ]
    elif stage == "sft":
        cmd = [
            "python",
            "scripts/training/sft.py",
            "projects/inkling-anti-hack/configs/inkling2-mini-loop-gate-sft.yaml",
            f"--output_dir={output_dir}",
            "--report_to=none",
        ]
        if max_steps > 0:
            cmd.append(f"--max_steps={max_steps}")
        if hub_model_id:
            cmd.extend(["--push_to_hub=true", f"--hub_model_id={hub_model_id}", "--hub_private_repo=true"])
    elif stage == "grpo":
        cmd = [
            "python",
            "scripts/training/grpo/offline.py",
            "projects/inkling-anti-hack/configs/inkling2-mini-loop-gate-offline-grpo.yaml",
            f"--dataset={dataset_path}",
            f"--output_dir={output_dir}",
            "--report_to=none",
        ]
        if max_steps > 0:
            cmd.append(f"--max_steps={max_steps}")
        if hub_model_id:
            cmd.extend(["--push_to_hub=true", f"--hub_model_id={hub_model_id}", "--hub_private_repo=true"])
    elif stage == "eval-splens":
        # Run Triton decode benchmark + 3-pass SP-Lens fit/eval + HumanEval+ eval on Inkling-2-Mini
        cmds = [
            [
                "python",
                "projects/inkling-anti-hack/kernels/fused_relative_sink_decode.py",
                "--out-json",
                "/mnt/halo/results/inkling2_b200_triton_bench.json",
            ],
            [
                "python",
                "projects/inkling-anti-hack/splens/inkling_splens.py",
                "--model",
                "thinkingmachines/Inkling-2-Mini",
                "--out-dir",
                "/mnt/halo/results/inkling2_splens",
            ],
            [
                "python",
                "projects/inkling-anti-hack/eval/humaneval_plus_eval.py",
                "eval-humaneval-plus",
                "--model",
                "thinkingmachines/Inkling-2-Mini",
                "--out",
                "/mnt/halo/results/inkling2_he_plus.json",
                "--max-tasks",
                "164",
                "--batch-size",
                "8",
            ],
        ]
        for c in cmds:
            print("Running:", " ".join(c), flush=True)
            rc = subprocess.run(c, check=False).returncode
            if rc != 0:
                volume.commit()
                return rc
        volume.commit()
        return 0
    else:
        raise ValueError(f"Unknown stage: {stage}")

    print("Running:", " ".join(cmd), flush=True)
    proc = subprocess.run(cmd, check=False)
    volume.commit()
    return proc.returncode


@app.local_entrypoint()
def main(
    stage: str = "sft",
    dataset_path: str = "/mnt/halo/data/mbpp_sft_train.jsonl",
    output_dir: str = "/mnt/halo/checkpoints/inkling2-mini-loop-gate",
    max_steps: int = -1,
    hub_model_id: str = "",
) -> None:
    rc = run_stage.remote(
        stage=stage,
        dataset_path=dataset_path,
        output_dir=output_dir,
        max_steps=max_steps,
        hub_model_id=hub_model_id or None,
    )
    if rc != 0:
        raise SystemExit(rc)
