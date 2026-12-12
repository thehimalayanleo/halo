"""Run two independent LoRA optimizers, with matched initialization and real text."""

import hashlib
import json
import statistics
import time
from pathlib import Path

import old
import torch
from peft import LoraConfig, get_peft_model

from halo.models.families import inkling2 as mod
from tests.common.tiny_models import TINY_MOE_FAMILIES, tiny_family_model


def build(seed):
    torch.manual_seed(seed)
    model = tiny_family_model(TINY_MOE_FAMILIES["inkling2_loop_text"], overrides={"vocab_size": 200058})
    model.to(device="cuda", dtype=torch.bfloat16).train()
    targets = r".*self_attn\.(q_proj|k_proj|v_proj|relative_position_bias|o_proj)\.linear"
    model = get_peft_model(model, LoraConfig(r=16, lora_alpha=32, target_modules=targets))
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": True})
    model.enable_input_require_grads()
    params = [p for p in model.parameters() if p.requires_grad]
    assert not model.lm_head.weight.requires_grad
    return (
        model,
        params,
        torch.optim.AdamW(params, lr=1e-4, weight_decay=0.0, fused=True),
    )


def train(state, head, ids, y):
    model, params, opt = state
    mod._ChunkedSoftcapLinearCE = head
    opt.zero_grad(set_to_none=True)
    torch.cuda.synchronize()
    start = time.perf_counter()
    out = model(input_ids=ids, labels=y, use_cache=False)
    out.loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(params, 1.0)
    opt.step()
    torch.cuda.synchronize()
    elapsed = 1000 * (time.perf_counter() - start)
    assert out.logits is None and norm.isfinite() and norm > 0
    return {
        "loss": float(out.loss.detach()),
        "grad_norm": float(norm),
        "ms": elapsed,
        "acc": float(out.token_accuracy),
    }


def main():
    raw = Path("sample.json").read_bytes()
    assert hashlib.sha256(raw).hexdigest() == json.loads(Path("counts.json").read_text())["digest"]
    data = torch.tensor(json.loads(raw), device="cuda")
    heads = [old._ChunkedSoftcapLinearCE, mod._ChunkedSoftcapLinearCE]
    output = {}
    for seed in (42, 43, 44):
        models = [build(seed), build(seed)]
        batches = torch.randperm(len(data), generator=torch.Generator().manual_seed(seed))[:100].reshape(25, 4)
        rows = []
        for i, idx in enumerate(batches):
            ids, mask = data[idx].unbind(1)
            ids = ids.contiguous()
            y = ids.masked_fill(~mask.bool(), -100)
            pair = {}
            for j in ((seed + i) % 2, 1 - (seed + i) % 2):
                pair[j] = train(models[j], heads[j], ids, y)
            a, b = pair[0], pair[1]
            rows.append({"old": a, "new": b, "valid": int((y[:, 1:] != -100).sum()), "idx": idx.tolist()})
        steps = rows[1:]

        def mean(k, steps=steps):
            return statistics.mean(r[k]["loss"] for r in steps)

        worst = max(abs(r["new"]["loss"] / r["old"]["loss"] - 1) for r in rows)
        change = mean("new") / mean("old") - 1
        delta = torch.cat(
            [(p.detach() - q.detach()).flatten().float() for p, q in zip(models[0][1], models[1][1], strict=True)]
        )
        output[str(seed)] = {
            "rows": rows,
            "loss_rel_max": worst,
            "loss_mean_change": change,
            "adapter_difference_l2": float(delta.norm()),
        }
        Path("trajectory.json").write_text(json.dumps(output, indent=2))
        assert worst < 0.01 and abs(change) < 0.005
        del models


if __name__ == "__main__":
    main()
