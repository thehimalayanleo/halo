"""Disjoint train and test conversations for Inkling gradient and update comparisons."""

import hashlib
import json
import math
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from halo.distributed.expert_parallel.moe_layer.layer import named_ep_layers
from halo.distributed.expert_parallel.parallelize import apply_ep_layers
from halo.models.attention.inkling2_relative_flex import register_inkling2_relative_flex
from halo.models.families.inkling2 import apply_inkling2_patches
from halo.models.gradient_checkpointing import enable_scoped_gradient_checkpointing
from peft import LoraConfig, get_peft_model
from tests.common.parallelism import single_process_ep_config
from transformers import AutoConfig, AutoTokenizer
from transformers import Inkling2LoopForConditionalGeneration

BASE = "thinkingmachines/Inkling-2-Mini"
REV = "fcd43a4241eb71e9f56f5f4d4bb125438cc613d9"


def build():
    torch.manual_seed(42)
    apply_inkling2_patches()
    register_inkling2_relative_flex()
    cfg = AutoConfig.from_pretrained(BASE, revision=REV, local_files_only=True)
    if hasattr(cfg, "quantization_config"):
        del cfg.quantization_config
    model, info = Inkling2LoopForConditionalGeneration.from_pretrained(
        BASE,
        revision=REV,
        local_files_only=True,
        config=cfg,
        dtype=torch.bfloat16,
        device_map="cuda",
        attn_implementation="inkling2_relative_flex",
        output_loading_info=True,
    )
    assert not any(
        info[k]
        for k in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")
    ), str(info)[:430]
    apply_ep_layers(
        model,
        single_process_ep_config(use_grouped_gemm=True, experts_fsdp_managed=False),
    )
    layers = [m for _, m in named_ep_layers(model)]
    targets = r".*language_model\.layers\.\d+\.self_attn\.(q_proj|k_proj|v_proj|relative_position_bias|o_proj)\.linear"
    model = get_peft_model(
        model, LoraConfig(r=16, lora_alpha=32, target_modules=targets)
    ).train()
    enable_scoped_gradient_checkpointing(
        model, gradient_checkpointing_kwargs={"use_reentrant": True}
    )
    model.enable_input_require_grads()
    with torch.no_grad():
        for p in model.parameters():
            if p.requires_grad:
                p.data = p.data.bfloat16()
    params = [p for p in model.parameters() if p.requires_grad]
    assert len(layers) == 24 and sum(p.numel() for p in params) == 7716864
    assert all(not p.requires_grad for m in layers for p in m.parameters())
    print("loaded", len(layers), torch.cuda.memory_allocated() / 2**30)  # noqa: T201
    return model, params, layers


arm = sys.argv[1]
root = Path("/results")
tape = root / "common_gradients"
tape.mkdir(exist_ok=True)
tok = AutoTokenizer.from_pretrained(BASE, revision=REV, local_files_only=True)
model, params, layers = build()
names = [n for n, p in model.named_parameters() if p.requires_grad]
assert len(names) == len(params) == 240


def digest(t):
    return hashlib.sha256(
        t.detach().contiguous().cpu().view(torch.uint8).numpy().tobytes()
    ).hexdigest()


def flatten():
    return torch.cat([p.detach().flatten() for p in params])


def batch(kind, num):
    rows = json.loads(Path("/probes/" + kind + ".json").read_text())["rows"]
    output = []
    for item in rows:
        assert not item["truncated_cells"]
        row = item["row"]
        enc = tok.apply_chat_template(
            row["messages"],
            tokenize=True,
            return_dict=True,
            return_assistant_tokens_mask=True,
        )
        x = torch.full(
            (1, 1024), tok.convert_tokens_to_ids("<|endoftext|>"), dtype=torch.long
        )
        y = torch.full_like(x, -100)
        length = min(1024, len(enc["input_ids"]))
        x[0, :length] = torch.tensor(enc["input_ids"][:length])
        y[0, :length] = x[0, :length].masked_fill(
            ~torch.tensor(enc["assistant_masks"][:length], dtype=torch.bool), -100
        )
        y[0, 0] = -100
        count = int((y != -100).sum())
        if count < 96:
            continue
        output.append(
            (
                dict(
                    input_ids=x.cuda(),
                    labels=y.cuda(),
                    position_ids=torch.arange(1024, device="cuda")[None, :],
                    use_cache=False,
                ),
                dict(row=item["row_idx"], n=count, digest=digest(torch.cat([x, y]))),
                row["prompt_id"],
            )
        )
        if len(output) == num:
            break
    assert len(output) == num
    return output


train = batch("train", 16)
held = batch("heldout", 32)
assert len(set(pid for _, _, pid in train + held)) == 48
start = flatten()
metadata = dict(
    initial=digest(start),
    order=hashlib.sha256(str(names).encode()).hexdigest(),
    train=[m for _, m, _ in train],
    held=[m for _, m, _ in held],
)
if arm != "stock":
    assert json.loads((root / "stock.json").read_text())["metadata"] == metadata


def compare(g, filename):
    file = tape / (filename + ".pt")
    if arm == "stock":
        torch.save(g.cpu(), file)
        return {}
    ref = torch.load(file, map_location="cuda", weights_only=True).float()
    g = g.float()
    cosine = float(F.cosine_similarity(ref, g, dim=0))
    return dict(
        cos=cosine,
        degrees=math.degrees(math.acos(max(-1, min(1, cosine)))),
        relative_l2=float((g - ref).norm() / ref.norm()),
        ratio=float(g.norm() / ref.norm()),
    )


def step(data):
    model.zero_grad(set_to_none=True)
    out = model(**data)
    out.loss.backward()
    g = torch.cat([p.grad.detach().flatten() for p in params])
    assert torch.isfinite(g).all() and g.norm() > 0 and torch.isfinite(out.loss)
    return float(out.loss.detach()), g


def heldout(stage):
    vals = []
    total = torch.zeros_like(start, dtype=torch.float32)
    for x, meta, _ in held:
        loss, g = step(x)
        total.add_(g, alpha=meta["n"])
        vals.append(
            dict(row=meta["row"], loss=loss, **compare(g, stage + str(meta["row"])))
        )
    return dict(
        rows=vals,
        weighted_loss=sum(
            v["loss"] * m["n"] for v, (_, m, _) in zip(vals, held, strict=True)
        )
        / sum(m["n"] for _, m, _ in held),
        aggregate=compare(total, stage + "weighted"),
    )


before = heldout("before")
assert digest(flatten()) == metadata["initial"]
print("initial", arm, before["weighted_loss"], flush=True)
opt = torch.optim.AdamW(params, lr=1e-4, weight_decay=0.0, fused=True)
updates = []
for i, (x, meta, _) in enumerate(train):
    loss, g = step(x)
    norm = float(torch.nn.utils.clip_grad_norm_(params, 1.0))
    opt.step()
    updates.append(dict(loss=loss, norm=norm))
assert all(int(opt.state[p]["step"]) == 16 for p in params)
delta = flatten().float() - start.float()
assert delta.norm() > 0
after = heldout("after")
report = dict(
    arm=arm,
    metadata=metadata,
    before=before,
    after=after,
    updates=updates,
    delta=compare(delta, "delta"),
)
(root / (arm + ".json")).write_text(
    json.dumps(report, indent=2, allow_nan=False) + "\n"
)
print(
    "complete",
    arm,
    before["weighted_loss"],
    after["weighted_loss"],
    report["delta"],
    flush=True,
)
