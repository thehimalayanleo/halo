"""Budget-optimized 1x NVIDIA H200 Modal runner for ft-inkling v5:
  - Burst 1B (~16-17 min, ~$1.25): High-batch (B=88) on-policy effort="medium" rollouts
    (Open-R1 hard coding + paired MBPP + disjoint MATH-train L3-5) + unified v5 dataset build.
  - Burst 2 (~24-27 min, ~$1.90): Train Champion Loop-Gate v5 (264 linears) + Controlled Attn-Only v5 (120 linears),
    run 4-model Dual-Mode 3-Pass Mechanistic Loop-Gate Probe, full 175-task LiveCodeBench v6 (Loop-Gate v5),
    HumanEval+ (effort="none"), and time-guarded GSM8K + MATH-500.

Reuses cached Inkling-2-Mini weights from `halo-opt-inkling` (/mnt/hf-cache/hf) and stores all
v5 datasets, checkpoints, and results durably on `halo-inkling-runs` (/mnt/halo).
"""

from __future__ import annotations

import os
from pathlib import Path

import modal

_HERE = Path(__file__).resolve()
REPO_ROOT = _HERE.parents[3] if len(_HERE.parents) > 3 else Path("/workspace")

app = modal.App("halo-inkling2-mini-ft-v5-h200")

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


def _run(cmd: list[str], cwd: str = "/workspace") -> None:
    import subprocess
    import time

    t0 = time.perf_counter()
    print(f"\n>>> {' '.join(cmd)}", flush=True)
    rc = subprocess.run(cmd, cwd=cwd, check=False).returncode
    dt = time.perf_counter() - t0
    print(f"<<< Finished rc={rc} in {dt:.1f}s", flush=True)
    if rc != 0:
        raise RuntimeError(f"Command failed (rc={rc}): {' '.join(cmd)}")


@app.function(
    image=image,
    gpu="H200",
    timeout=1320,  # 22 min hard cap (~$1.66 max; expected ~16-17 min = ~$1.25)
    volumes={"/mnt/hf-cache": hf_cache_vol, "/mnt/halo": runs_vol},
    secrets=SECRETS,
)
def run_burst1() -> dict:
    """Burst 1B: High-batch (B=88) effort='medium' rollouts + balanced dual-mode v5 dataset build."""
    import json
    import time
    from pathlib import Path

    t_start = time.perf_counter()
    res_dir = Path("/mnt/halo/results/v5")
    data_dir = Path("/mnt/halo/data/v5")
    res_dir.mkdir(parents=True, exist_ok=True)
    data_dir.mkdir(parents=True, exist_ok=True)

    pipe_py = "projects/inkling-anti-hack/eval/hard_coding_pipeline.py"
    audit_py = "projects/inkling-anti-hack/eval/audit_contamination.py"
    openr1_tasks = data_dir / "openr1_verified_tasks.jsonl"
    if not openr1_tasks.exists():
        raise FileNotFoundError(f"Missing {openr1_tasks} on halo-inkling-runs volume")

    # 1. Open-R1 hard competitive coding (66 balanced intro+interview x G=4 = 264 rollouts = 3 batches @ B=88, 896 tok -> ~8.5 min)
    openr1_jsonl = data_dir / "openr1_medium_offline_grpo.jsonl"
    if not openr1_jsonl.exists():
        _run([
            "python", pipe_py, "generate-hard-rollouts",
            "--tasks", str(openr1_tasks),
            "--out-dir", str(data_dir),
            "--max-tasks", "66",
            "--balance-difficulty",
            "--tasks-per-batch", "22",
            "--batch-size", "88",
            "--num-generations", "4",
            "--max-new-tokens", "896",
            "--temperature", "0.7",
            "--reasoning-effort", "medium",
            "--seed", "42",
        ])
        runs_vol.commit()

    # 2. Paired MBPP effort='medium' (44 tasks x G=4 = 176 rollouts = 2 batches @ B=88, 512 tok -> ~3.2 min)
    mbpp_med_jsonl = data_dir / "mbpp_medium_offline_grpo.jsonl"
    if not mbpp_med_jsonl.exists():
        _run([
            "python", pipe_py, "generate-mbpp-medium",
            "--tasks", "/mnt/halo/data/mbpp_grpo_tasks.jsonl",
            "--out-dir", str(data_dir),
            "--max-tasks", "44",
            "--batch-size", "88",
            "--num-generations", "4",
            "--max-new-tokens", "512",
            "--temperature", "0.7",
            "--reasoning-effort", "medium",
            "--seed", "42",
        ])
        runs_vol.commit()

    # 3. Disjoint MATH-train Level 3-5 (44 tasks x G=4 = 176 rollouts = 2 batches @ B=88, 896 tok -> ~5.5 min)
    math_train_jsonl = data_dir / "math_train_medium_offline_grpo.jsonl"
    if not math_train_jsonl.exists():
        _run([
            "python", pipe_py, "generate-math-train",
            "--out-dir", str(data_dir),
            "--max-tasks", "44",
            "--levels", "Level 3,Level 4,Level 5",
            "--batch-size", "88",
            "--num-generations", "4",
            "--max-new-tokens", "896",
            "--temperature", "0.7",
            "--reasoning-effort", "medium",
            "--seed", "42",
        ])
        runs_vol.commit()

    # 4. Merge into unified balanced Mode-Conditional v5 Offline GRPO JSONL (target ~50/50 none vs medium)
    v5_jsonl = data_dir / "v5_mode_conditional_offline_grpo.jsonl"
    _run([
        "python", pipe_py, "build-v5-dataset",
        "--mbpp-hf-dataset", "ajinkyamulay/inkling2-mini-mbpp-anti-hack",
        "--mbpp-hf-config", "guarded",
        "--mbpp-medium-jsonl", str(mbpp_med_jsonl),
        "--openr1-jsonl", str(openr1_jsonl),
        "--math-train-jsonl", str(math_train_jsonl),
        "--out", str(v5_jsonl),
        "--max-mbpp", "140",
        "--max-mbpp-medium", "60",
        "--max-openr1", "100",
        "--max-math-train", "60",
        "--seed", "42",
    ])

    # 5. Zero-contamination audit across ALL 4 held-out benchmarks (HumanEval, LiveCodeBench v6, GSM8K test, MATH-500)
    contam_out = res_dir / "v5_contamination_audit.json"
    _run([
        "python", audit_py,
        "--train-jsonl", str(v5_jsonl),
        "--out", str(contam_out),
        "--all-benchmarks",
    ])
    runs_vol.commit()

    elapsed_min = round((time.perf_counter() - t_start) / 60.0, 2)
    summary = {
        "burst": "burst1b",
        "elapsed_minutes": elapsed_min,
        "est_cost_usd": round(elapsed_min / 60.0 * 4.54, 2),
        "v5_dataset": json.loads(v5_jsonl.with_suffix(".summary.json").read_text(encoding="utf-8")),
        "contamination": json.loads(contam_out.read_text(encoding="utf-8")),
    }
    (res_dir / "burst1b_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    runs_vol.commit()
    print("\n=== BURST 1B COMPLETE ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)
    return summary


@app.function(
    image=image,
    gpu="H200",
    timeout=1500,  # 25.0 min hard cap ($1.89 max -> guarantees cumulative Modal <= $19.84 < $20.00!)
    volumes={"/mnt/hf-cache": hf_cache_vol, "/mnt/halo": runs_vol},
    secrets=SECRETS,
)
def run_burst2(max_steps: int = 56) -> dict:
    """Burst 2: Train Loop-Gate v5 + Attn-Only v5 ablation, 4-model mechanistic probe, and core multi-axis evals."""
    import json
    import time
    from pathlib import Path

    t_start = time.perf_counter()
    res_dir = Path("/mnt/halo/results/v5")
    res_dir.mkdir(parents=True, exist_ok=True)

    lg_cfg = "projects/inkling-anti-hack/configs/inkling2-mini-loop-gate-v5-mode-conditional.yaml"
    ao_cfg = "projects/inkling-anti-hack/configs/inkling2-mini-attn-only-v5-mode-conditional.yaml"
    lg_ckpt = Path(f"/mnt/halo/checkpoints/inkling2-mini-loop-gate-v5/checkpoint-{max_steps}")
    ao_ckpt = Path(f"/mnt/halo/checkpoints/inkling2-mini-attn-only-v5/checkpoint-{max_steps}")

    # 1. Train Champion Loop-Gate + Attn LoRA v5 (264 linears)
    if not lg_ckpt.exists():
        _run([
            "python", "scripts/training/grpo/offline.py", lg_cfg,
            f"--max_steps={max_steps}",
            "--report_to=none",
        ])
        runs_vol.commit()

    # 2. Train Controlled Ablation Attn-Only LoRA v5 (120 linears, 0 loop gates)
    if not ao_ckpt.exists():
        _run([
            "python", "scripts/training/grpo/offline.py", ao_cfg,
            f"--max_steps={max_steps}",
            "--report_to=none",
        ])
        runs_vol.commit()

    eval_py = "projects/inkling-anti-hack/eval/mode_and_hard_eval.py"
    he_py = "projects/inkling-anti-hack/eval/humaneval_plus_eval.py"
    probe_py = "projects/inkling-anti-hack/splens/mode_routing_probe.py"

    # 3. Axis 4: Dual-Mode 3-Pass Mechanistic Loop-Gate Routing Probe (~1.5 min total for all 4 models)
    probe_jobs = [
        ("mode_probe_base.json", ["python", probe_py, "--label", "base"]),
        ("mode_probe_v4.json", ["python", probe_py, "--adapter", "ajinkyamulay/inkling2-mini-loop-gate-grpo", "--label", "loop_gate_v4_single_mode"]),
        ("mode_probe_attn_only_v5.json", ["python", probe_py, "--adapter", str(ao_ckpt), "--label", "attn_only_v5"]),
        ("mode_probe_loop_gate_v5.json", ["python", probe_py, "--adapter", str(lg_ckpt), "--label", "loop_gate_v5"]),
    ]
    for fname, cmd in probe_jobs:
        out_p = res_dir / fname
        if not out_p.exists():
            _run(cmd + ["--out", str(out_p)])
            runs_vol.commit()

    # 4. Priority high-batch evals (strict budget guard so cumulative Modal stays < $20.00!)
    priority_jobs: list[tuple[str, float, list[str]]] = [
        # (filename, max_elapsed_min_to_start, command)
        # Axis 2: Full 175-task LiveCodeBench v6 (effort="medium", 1536 tok, B=60 = 3 batches) on Champion Loop-Gate v5
        ("lcb6_loop_gate_v5_medium.json", 14.5, ["python", eval_py, "eval-livecodebench", "--adapter", str(lg_ckpt), "--reasoning-effort", "medium", "--max-tasks", "175", "--batch-size", "60", "--max-new-tokens", "1536", "--temperature", "0.0"]),
        # Axis 1: HumanEval+ (effort="none", 512 tok, B=82 = 2 batches, ~2.2 min each)
        ("he_plus_loop_gate_v5_s42.json", 21.5, ["python", he_py, "eval-humaneval-plus", "--adapter", str(lg_ckpt), "--reasoning-effort", "none", "--seeds", "42", "--batch-size", "82", "--max-new-tokens", "512", "--temperature", "0.2"]),
        ("he_plus_attn_only_v5_s42.json", 22.0, ["python", he_py, "eval-humaneval-plus", "--adapter", str(ao_ckpt), "--reasoning-effort", "none", "--seeds", "42", "--batch-size", "82", "--max-new-tokens", "512", "--temperature", "0.2"]),
        # Axis 3: Quick single-batch GSM8K (96 tasks, B=96, 768 tok) & MATH-500 (80 tasks, B=80, 1024 tok) if time permits
        ("gsm8k_loop_gate_v5_medium.json", 22.5, ["python", eval_py, "eval-gsm8k", "--adapter", str(lg_ckpt), "--reasoning-effort", "medium", "--max-tasks", "96", "--batch-size", "96", "--max-new-tokens", "768", "--temperature", "0.0"]),
        ("math500_loop_gate_v5_medium.json", 22.0, ["python", eval_py, "eval-math500", "--adapter", str(lg_ckpt), "--reasoning-effort", "medium", "--max-tasks", "80", "--batch-size", "80", "--max-new-tokens", "1024", "--temperature", "0.0"]),
    ]

    ran_files = [f for f, _ in probe_jobs]
    for fname, cutoff_min, cmd in priority_jobs:
        out_p = res_dir / fname
        elapsed_now = (time.perf_counter() - t_start) / 60.0
        if out_p.exists():
            print(f"[SKIP existing] {out_p}", flush=True)
            ran_files.append(fname)
            continue
        if elapsed_now > cutoff_min:
            print(f"[BUDGET GUARD] Skipping {fname} (elapsed {elapsed_now:.1f}m > cutoff {cutoff_min:.1f}m)", flush=True)
            continue
        _run(cmd + ["--out", str(out_p)])
        runs_vol.commit()
        ran_files.append(fname)

    elapsed_min = round((time.perf_counter() - t_start) / 60.0, 2)
    summary: dict = {
        "burst": "burst2",
        "elapsed_minutes": elapsed_min,
        "est_cost_usd": round(elapsed_min / 60.0 * 4.54, 2),
    }
    for fname in ran_files:
        out_p = res_dir / fname
        if out_p.exists():
            d = json.loads(out_p.read_text(encoding="utf-8"))
            summary[fname] = {k: v for k, v in d.items() if k not in {"details", "tasks"}}
    (res_dir / "burst2_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    runs_vol.commit()
    print("\n=== BURST 2 COMPLETE ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)
    return summary


@app.local_entrypoint()
def main(stage: str = "burst1", max_steps: int = 56) -> None:
    if stage == "burst1":
        run_burst1.remote()
    elif stage == "burst2":
        run_burst2.remote(max_steps=max_steps)
    else:
        raise ValueError(f"Unknown stage: {stage} (expected 'burst1' or 'burst2')")
