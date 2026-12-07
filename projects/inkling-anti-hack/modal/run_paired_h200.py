"""Fast 1x NVIDIA H200 Modal runner for the Paired Two-Mode & Causal Gate-Zeroing Evaluation.

Reuses cached `thinkingmachines/Inkling-2-Mini` weights on `halo-opt-inkling` (/mnt/hf-cache/hf)
and writes the complete JSON receipt to `halo-inkling-runs` (/mnt/halo/results/paired_two_mode_h200.json)
while returning the summary + full JSON directly to the caller.
"""

from __future__ import annotations

import os
from pathlib import Path

import modal

_HERE = Path(__file__).resolve()
REPO_ROOT = _HERE.parents[3] if len(_HERE.parents) > 3 else Path("/workspace")

app = modal.App("halo-inkling2-mini-paired-eval-h200")

image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.0")
    .entrypoint([])
    .env(
        {
            "HALO_IN_CONTAINER": "1",
            "PYTHONPATH": "/workspace",
            "CUDA_DEVICE_MAX_CONNECTIONS": "1",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "HF_HOME": "/mnt/hf-cache/hf",
            "HF_DATASETS_CACHE": "/mnt/halo/hf_datasets",
            "TMPDIR": "/mnt/halo/tmp",
            "HALO_DATA_ROOT": "/mnt/halo",
        }
    )
)
if modal.is_local():
    image = image.add_local_dir(
        str(REPO_ROOT),
        remote_path="/workspace",
        ignore=[".git", "__pycache__", "*.pyc", ".venv", "checkpoints", ".pytest_cache"],
    )

hf_cache_vol = modal.Volume.from_name("halo-opt-inkling", version=2)
runs_vol = modal.Volume.from_name("halo-inkling-runs", create_if_missing=True, version=2)


def _local_hf_secrets() -> list[modal.Secret]:
    tok = ""
    if modal.is_local():
        tok = os.environ.get("HF_TOKEN", "").strip()
        if not tok:
            p = Path.home() / ".cache" / "huggingface" / "token"
            if p.exists():
                tok = p.read_text(encoding="utf-8").strip()
    return [modal.Secret.from_dict({"HF_TOKEN": tok})]


SECRETS = _local_hf_secrets()


@app.function(
    image=image,
    gpu="H200",
    timeout=2700,
    secrets=SECRETS,
    volumes={"/mnt/hf-cache": hf_cache_vol, "/mnt/halo": runs_vol},
)
def run_paired_eval(n_code: int = 64, n_math: int = 64, batch_size: int = 64) -> str:
    import subprocess

    out_path = "/mnt/halo/results/paired_two_mode_h200.json"
    cmd = [
        "python",
        "projects/inkling-anti-hack/eval/paired_two_mode_eval.py",
        "--model",
        "thinkingmachines/Inkling-2-Mini",
        "--adapter-repo",
        "ajinkyamulay/inkling2-mini-loop-gate-grpo",
        "--attn-only-subfolder",
        "attn_only_v6b",
        "--n-code",
        str(n_code),
        "--n-math",
        str(n_math),
        "--math-offset",
        "64",
        "--batch-size",
        str(batch_size),
        "--max-tokens-none",
        "512",
        "--max-tokens-medium",
        "1024",
        "--longer-budget-tokens",
        "2048",
        "--out",
        out_path,
    ]
    print(">>>", " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd="/workspace", check=True)
    runs_vol.commit()
    return Path(out_path).read_text(encoding="utf-8")


@app.local_entrypoint()
def main(
    n_code: int = 64,
    n_math: int = 64,
    batch_size: int = 64,
    local_out: str = "projects/inkling-anti-hack/results/paired_two_mode_h200.json",
) -> None:
    payload = run_paired_eval.remote(n_code=n_code, n_math=n_math, batch_size=batch_size)
    out = REPO_ROOT / local_out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(payload, encoding="utf-8")
    print(f"Saved paired two-mode H200 result locally -> {out} ({len(payload) / 1024:.1f} KiB)")
