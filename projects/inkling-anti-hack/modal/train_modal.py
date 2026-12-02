"""Modal B200 launcher for Inkling-2-Mini Loop-Gate LoRA (SFT + Offline GRPO), 3-Pass SP-Lens,
Fused Triton Split-KV Decode, and HumanEval vs. HumanEval+ (80x hidden tests) evaluation.

Mounts:
  - `halo-opt-inkling` at `/mnt/hf-cache` (reuses cached 52.8 GB Inkling-2-Mini weights with zero contention)
  - `halo-inkling-runs` at `/mnt/halo` (isolated volume for ft-inkling datasets, checkpoints, and results)

Usage:
    MODAL_IMAGE_BUILDER_VERSION=2025.06 uvx modal run projects/inkling-anti-hack/modal/train_modal.py --stage prepare-mbpp
    MODAL_IMAGE_BUILDER_VERSION=2025.06 uvx modal run projects/inkling-anti-hack/modal/train_modal.py --stage eval-baseline
    MODAL_IMAGE_BUILDER_VERSION=2025.06 uvx modal run projects/inkling-anti-hack/modal/train_modal.py --stage generate-rollouts
    MODAL_IMAGE_BUILDER_VERSION=2025.06 uvx modal run projects/inkling-anti-hack/modal/train_modal.py --stage grpo
    MODAL_IMAGE_BUILDER_VERSION=2025.06 uvx modal run projects/inkling-anti-hack/modal/train_modal.py --stage eval-adapter --adapter /mnt/halo/checkpoints/inkling2-mini-loop-gate-grpo
"""

from __future__ import annotations

from pathlib import Path

import modal

_HERE = Path(__file__).resolve()
REPO_ROOT = _HERE.parents[3] if len(_HERE.parents) > 3 else Path("/workspace")

app = modal.App("halo-inkling2-mini-ft-inkling")

image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:blackwell-1.3.0")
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


def _run(cmd: list[str]) -> int:
    import subprocess

    print("\n>>>", " ".join(cmd), flush=True)
    return subprocess.run(cmd, check=False).returncode


def _bench_e2e_triton_decode(out_json: Path) -> None:
    """Measure end-to-end Inkling-2-Mini B=1 KV-cache decode latency with vs without Triton Split-KV patch."""
    import json
    import sys
    import time
    import torch

    sys.path.insert(0, "/workspace/projects/inkling-anti-hack/eval")
    sys.path.insert(0, "/workspace/projects/inkling-anti-hack/kernels")
    import fused_relative_sink_decode as frsd
    import model_loader as ml

    model_id = "thinkingmachines/Inkling-2-Mini"
    model, tok, _ = ml.load_model_and_tokenizer(model_id, use_triton_decode=False)

    # Create a 2048-token coding context prompt so KV-cache decode actually exercises long-context attention
    base_code = (
        "def process_record(items, threshold):\n"
        "    out = []\n"
        "    for idx, val in enumerate(items):\n"
        "        if val > threshold:\n"
        "            out.append((idx, val * 2))\n"
        "    return out\n\n"
    )
    prompt_str = (base_code * 60) + "def solve_final(arr: list[int]) -> int:\n    "
    enc = tok([prompt_str], return_tensors="pt", truncation=True, max_length=2048).to("cuda")
    # Remove attention_mask for unpadded B=1 so attention_mask is None during decode
    input_ids = enc["input_ids"]
    prompt_len = int(input_ids.shape[1])

    def _measure(tag: str) -> dict:
        # Warmup (compiles flex prefill once + Triton decode once)
        with torch.inference_mode():
            _ = model.generate(
                input_ids=input_ids,
                max_new_tokens=16,
                min_new_tokens=16,
                do_sample=False,
                use_cache=True,
                pad_token_id=tok.pad_token_id,
                eos_token_id=None,
            )
        torch.cuda.synchronize()
        times = []
        tokens_list = []
        n_gen = 96
        for _ in range(3):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            with torch.inference_mode():
                out = model.generate(
                    input_ids=input_ids,
                    max_new_tokens=n_gen,
                    min_new_tokens=n_gen,
                    do_sample=False,
                    use_cache=True,
                    pad_token_id=tok.pad_token_id,
                    eos_token_id=None,
                )
            torch.cuda.synchronize()
            dt = time.perf_counter() - t0
            times.append(dt)
            tokens_list.append(out[0, prompt_len:].tolist())
        med_s = sorted(times)[1]
        return {
            "tag": tag,
            "prompt_tokens": prompt_len,
            "generated_tokens": n_gen,
            "median_seconds": round(med_s, 3),
            "tokens_per_second": round(n_gen / med_s, 2),
            "ms_per_token": round(1000.0 * med_s / n_gen, 2),
            "sample_tokens_prefix": tokens_list[0][:24],
        }

    eager_res = _measure("eager_decode")
    frsd.install_inkling2_fused_decode_patch()
    triton_res = _measure("triton_split_kv_decode")
    exact_match = eager_res["sample_tokens_prefix"] == triton_res["sample_tokens_prefix"]
    payload = {
        "model": model_id,
        "gpu": torch.cuda.get_device_name(0),
        "eager": eager_res,
        "triton": triton_res,
        "speedup": round(eager_res["median_seconds"] / max(triton_res["median_seconds"], 1e-6), 3),
        "greedy_token_prefix_match": exact_match,
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print("\n=== E2E INKLING-2-MINI DECODE BENCH ===", flush=True)
    print(json.dumps(payload, indent=2), flush=True)


@app.function(
    image=image,
    gpu="B200",
    volumes={"/mnt/hf-cache": hf_cache_vol, "/mnt/halo": runs_vol},
    secrets=[modal.Secret.from_name("huggingface")],
    timeout=6 * 3600,
)
def run_stage(
    stage: str = "eval-baseline",
    config_path: str = "",
    dataset_path: str = "/mnt/halo/data/mbpp_offline_grpo_guarded.jsonl",
    output_dir: str = "/mnt/halo/checkpoints/inkling2-mini-loop-gate-grpo",
    adapter: str = "",
    tag: str = "base",
    max_tasks: int = 164,
    batch_size: int = 32,
    num_generations: int = 4,
    num_think_negatives: int = 2,
    max_steps: int = -1,
    seeds: str = "42",
    temperature: float = 0.0,
    reasoning_effort: str = "none",
    prefill_text: bool = False,
    hub_model_id: str = "",
    hub_dataset_id: str = "",
) -> int:
    import json
    import os

    for subdir in ("hf_datasets", "tmp", "data", "checkpoints", "results"):
        (Path("/mnt/halo") / subdir).mkdir(parents=True, exist_ok=True)
    os.chdir("/workspace")

    if stage == "prepare-mbpp":
        rc = _run(
            [
                "python",
                "projects/inkling-anti-hack/eval/humaneval_plus_eval.py",
                "prepare-mbpp",
                "--out-dir",
                "/mnt/halo/data",
                "--subset",
                "full",
                "--reasoning-effort",
                reasoning_effort,
            ]
        )
        runs_vol.commit()
        return rc

    if stage in ("eval-baseline", "prepare-and-eval-baseline"):
        if stage == "prepare-and-eval-baseline":
            rc = _run(
                [
                    "python",
                    "projects/inkling-anti-hack/eval/humaneval_plus_eval.py",
                    "prepare-mbpp",
                    "--out-dir",
                    "/mnt/halo/data",
                    "--subset",
                    "full",
                    "--reasoning-effort",
                    reasoning_effort,
                ]
            )
            runs_vol.commit()
            if rc != 0:
                return rc

        # 1. Triton Split-KV micro-benchmark across Inkling-2-Mini & Small shapes on B200
        rc = _run(
            [
                "python",
                "projects/inkling-anti-hack/kernels/fused_relative_sink_decode.py",
                "--out-json",
                "/mnt/halo/results/inkling2_b200_triton_bench.json",
            ]
        )
        if rc != 0:
            runs_vol.commit()
            return rc

        # 2. End-to-end Inkling-2-Mini B=1 decode speedup (eager vs Triton Split-KV)
        _bench_e2e_triton_decode(Path("/mnt/halo/results/inkling2_b200_e2e_decode.json"))
        runs_vol.commit()

        # 3. 3-Pass SP-Lens + Cross-Pass Transport + Early Exit on REAL Inkling-2-Mini (base)
        rc = _run(
            [
                "python",
                "projects/inkling-anti-hack/splens/inkling_splens.py",
                "--model",
                "thinkingmachines/Inkling-2-Mini",
                "--out-dir",
                "/mnt/halo/results/splens_base",
            ]
        )
        if rc != 0:
            runs_vol.commit()
            return rc
        runs_vol.commit()

        # 4. HumanEval vs HumanEval+ (all 164 tasks, all requested seeds in a single model load)
        rc = _run(
            [
                "python",
                "projects/inkling-anti-hack/eval/humaneval_plus_eval.py",
                "eval-humaneval-plus",
                "--model",
                "thinkingmachines/Inkling-2-Mini",
                "--out",
                "/mnt/halo/results/he_plus_base.json",
                "--max-tasks",
                str(max_tasks),
                "--batch-size",
                str(batch_size),
                "--reasoning-effort",
                reasoning_effort,
                "--seeds",
                seeds,
                "--temperature",
                str(temperature),
            ]
        )
        runs_vol.commit()
        return rc

    if stage == "sft":
        cfg = config_path or "projects/inkling-anti-hack/configs/inkling2-mini-loop-gate-sft.yaml"
        cmd = [
            "python",
            "scripts/training/sft.py",
            cfg,
            f"--output_dir={output_dir}",
            "--report_to=none",
        ]
        if max_steps > 0:
            cmd.append(f"--max_steps={max_steps}")
        if hub_model_id:
            cmd.extend(["--push_to_hub=true", f"--hub_model_id={hub_model_id}", "--hub_private_repo=true"])
        rc = _run(cmd)
        runs_vol.commit()
        return rc

    if stage == "generate-rollouts":
        cmd = [
            "python",
            "projects/inkling-anti-hack/eval/humaneval_plus_eval.py",
            "generate-mbpp-rollouts",
            "--model",
            "thinkingmachines/Inkling-2-Mini",
            "--tasks",
            "/mnt/halo/data/mbpp_grpo_tasks.jsonl",
            "--out-dir",
            "/mnt/halo/data",
            "--max-tasks",
            str(max_tasks),
            "--batch-size",
            str(batch_size),
            "--num-generations",
            str(num_generations),
            "--num-think-negatives",
            str(num_think_negatives),
            "--reasoning-effort",
            reasoning_effort,
        ]
        if adapter:
            cmd.extend(["--adapter", adapter])
        rc = _run(cmd)
        runs_vol.commit()
        return rc

    if stage == "grpo":
        cfg = config_path or "projects/inkling-anti-hack/configs/inkling2-mini-loop-gate-offline-grpo.yaml"
        cmd = [
            "python",
            "scripts/training/grpo/offline.py",
            cfg,
            f"--dataset={dataset_path}",
            f"--output_dir={output_dir}",
            "--report_to=none",
        ]
        if max_steps > 0:
            cmd.append(f"--max_steps={max_steps}")
        if hub_model_id:
            cmd.extend(["--push_to_hub=true", f"--hub_model_id={hub_model_id}", "--hub_private_repo=true"])
        rc = _run(cmd)
        runs_vol.commit()
        return rc

    if stage == "eval-adapter":
        # Multi-seed HumanEval vs HumanEval+ (single model load) + 3-Pass SP-Lens on adapted Inkling-2-Mini
        cmd = [
            "python",
            "projects/inkling-anti-hack/eval/humaneval_plus_eval.py",
            "eval-humaneval-plus",
            "--model",
            "thinkingmachines/Inkling-2-Mini",
            "--out",
            f"/mnt/halo/results/he_plus_{tag}.json",
            "--max-tasks",
            str(max_tasks),
            "--batch-size",
            str(batch_size),
            "--reasoning-effort",
            reasoning_effort,
            "--seeds",
            seeds,
            "--temperature",
            str(temperature),
            "--skip-canonical-check",
        ]
        if adapter:
            cmd.extend(["--adapter", adapter])
        if prefill_text:
            cmd.append("--prefill-text")
        rc = _run(cmd)
        if rc != 0:
            runs_vol.commit()
            return rc
        if adapter:
            rc = _run(
                [
                    "python",
                    "projects/inkling-anti-hack/splens/inkling_splens.py",
                    "--model",
                    "thinkingmachines/Inkling-2-Mini",
                    "--adapter",
                    adapter,
                    "--out-dir",
                    f"/mnt/halo/results/splens_{tag}",
                ]
            )
            if rc != 0:
                runs_vol.commit()
                return rc
        runs_vol.commit()
        return 0

    if stage == "push-hf":
        from huggingface_hub import HfApi

        api = HfApi()
        if hub_model_id and adapter:
            api.create_repo(hub_model_id, repo_type="model", private=True, exist_ok=True)
            api.upload_folder(
                folder_path=adapter,
                repo_id=hub_model_id,
                repo_type="model",
                commit_message=f"Upload Inkling-2-Mini Loop-Gate LoRA adapter ({tag})",
            )
            print(f"Uploaded adapter {adapter} -> hf://{hub_model_id} (private)", flush=True)
        if hub_dataset_id:
            api.create_repo(hub_dataset_id, repo_type="dataset", private=True, exist_ok=True)
            for fname in (
                "mbpp_sft_train.jsonl",
                "mbpp_grpo_tasks.jsonl",
                "mbpp_offline_grpo_guarded.jsonl",
                "mbpp_offline_grpo_visible_only.jsonl",
                "mbpp_rollouts_summary.json",
            ):
                p = Path("/mnt/halo/data") / fname
                if p.exists():
                    api.upload_file(
                        path_or_fileobj=str(p),
                        path_in_repo=fname,
                        repo_id=hub_dataset_id,
                        repo_type="dataset",
                    )
            print(f"Uploaded MBPP training datasets -> hf://datasets/{hub_dataset_id} (private)", flush=True)
        return 0

    if stage == "dump-results":
        res_dir = Path("/mnt/halo/results")
        out = {}
        for p in sorted(res_dir.rglob("*.json")):
            data = json.loads(p.read_text(encoding="utf-8"))
            if isinstance(data, dict) and "details" in data:
                data = {k: v for k, v in data.items() if k != "details"}
            out[str(p.relative_to(res_dir))] = data
        print(json.dumps(out, indent=2), flush=True)
        return 0

    raise ValueError(f"Unknown stage: {stage}")


@app.local_entrypoint()
def main(
    stage: str = "eval-baseline",
    config_path: str = "",
    dataset_path: str = "/mnt/halo/data/mbpp_offline_grpo_guarded.jsonl",
    output_dir: str = "/mnt/halo/checkpoints/inkling2-mini-loop-gate-grpo",
    adapter: str = "",
    tag: str = "base",
    max_tasks: int = 164,
    batch_size: int = 32,
    num_generations: int = 4,
    num_think_negatives: int = 2,
    max_steps: int = -1,
    seeds: str = "42",
    temperature: float = 0.0,
    reasoning_effort: str = "none",
    prefill_text: bool = False,
    hub_model_id: str = "",
    hub_dataset_id: str = "",
) -> None:
    rc = run_stage.remote(
        stage=stage,
        config_path=config_path,
        dataset_path=dataset_path,
        output_dir=output_dir,
        adapter=adapter,
        tag=tag,
        max_tasks=max_tasks,
        batch_size=batch_size,
        num_generations=num_generations,
        num_think_negatives=num_think_negatives,
        max_steps=max_steps,
        seeds=seeds,
        temperature=temperature,
        reasoning_effort=reasoning_effort,
        prefill_text=prefill_text,
        hub_model_id=hub_model_id,
        hub_dataset_id=hub_dataset_id,
    )
    if rc != 0:
        raise SystemExit(rc)
