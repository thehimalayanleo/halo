"""Single-stream Inkling LoRA training on one 32 GiB CUDA device."""

import json
import statistics
import sys
import time
from pathlib import Path
from unittest.mock import patch

import torch
import torch.nn.functional as F
from expand import read_weights, unpack
from peft import LoraConfig, get_peft_model, get_peft_model_state_dict, set_peft_model_state_dict
from replay import wrap
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from transformers import AutoConfig, Inkling2LoopForConditionalGeneration
from transformers.models.inkling2_loop.modeling_inkling2_loop import Inkling2LoopExperts

from halo.kernels.moe_permute import MoEGatherPermute, MoEWeightedUnpermute
from halo.kernels.moe_route_sort import sort_routing_by_expert
from halo.models.attention.inkling2_relative_flex import register_inkling2_relative_flex
from halo.models.families.inkling2 import apply_inkling2_patches
from halo.models.gradient_checkpointing import active_recompute_scope, enable_scoped_gradient_checkpointing

TRAIN_ONLY = "--train" in sys.argv
STRONG = "--long" in sys.argv or TRAIN_ONLY


def load(device):
    cfg = AutoConfig.from_pretrained(".", local_files_only=True)
    if hasattr(cfg, "quantization_config"):
        del cfg.quantization_config
    orig = Inkling2LoopExperts.__init__

    def init(self, c):
        with torch.device("meta"):
            orig(self, c)
        del self.gate_up_proj, self.down_proj
        self.gate_up_proj = self.down_proj = torch.empty(0)

    with safe_open("model-00001-of-00001.safetensors", framework="pt") as f:
        state = {k: f.get_tensor(k) for k in f.keys() if ".mlp.experts." not in k}  # noqa: SIM118
        with patch.object(Inkling2LoopExperts, "__init__", init):
            model, info = Inkling2LoopForConditionalGeneration.from_pretrained(
                None,
                state_dict=state,
                config=cfg,
                dtype=torch.bfloat16,
                device_map=device,
                attn_implementation="inkling2_relative_flex",
                experts_implementation="grouped_mm",
                output_loading_info=True,
            )
        print("load", str(info)[:500], flush=True)  # noqa: T201
        assert (
            not info["missing_keys"]
            and not info["unexpected_keys"]
            and not info["mismatched_keys"]
            and not info["error_msgs"]
        )
        for i, layer in enumerate(model.model.language_model.layers):
            layer.mlp.experts.forward = expert_forward(layer.mlp.experts, read_weights(f, i))
    return model


class PackedLinear(torch.autograd.Function):
    """Each call restores its own BF16 weights on the current CUDA stream, including backward."""

    @staticmethod
    def forward(ctx, x, part, offs):
        ctx.part = part
        scope = active_recompute_scope()
        resident = None
        if STRONG and scope is not None and scope.is_recompute:
            # A recompute's backward follows immediately. A private weight buffer
            # eliminates a second decode without any dependence on scratch reuse.
            resident = torch.empty_like(part[4])
            part = (*part[:4], resident, part[5])
        ctx.save_for_backward(offs, resident)
        unpack(part)
        return F.grouped_mm(x, part[4].transpose(1, 2), offs=offs)

    @staticmethod
    def backward(ctx, dy):
        offs, resident = ctx.saved_tensors
        if resident is None:
            unpack(ctx.part)
            resident = ctx.part[4]
        return F.grouped_mm(dy.contiguous(), resident, offs=offs), None, None


def expert_forward(experts, parts):
    def run(x, indices, weights):
        idx, w, _, ends, inv = sort_routing_by_expert(indices, weights, experts.num_experts, None)
        h = MoEGatherPermute.apply(x, idx, inv)
        z = PackedLinear.apply(h, parts[0], ends)
        u = experts._apply_gate(z)
        y = PackedLinear.apply(u, parts[1], ends)
        return MoEWeightedUnpermute.apply(y, w.to(y.dtype), idx, inv)

    return run


def main():
    torch.manual_seed(42)
    apply_inkling2_patches()
    register_inkling2_relative_flex()
    model = load("cuda")
    layers = model.model.language_model.layers
    assert len(layers) == 24
    targets = r".*language_model\.layers\.\d+\.self_attn\.(q_proj|k_proj|v_proj|relative_position_bias|o_proj)\.linear"
    model = get_peft_model(model, LoraConfig(r=16, lora_alpha=32, target_modules=targets)).train()
    enable_scoped_gradient_checkpointing(model, gradient_checkpointing_kwargs={"use_reentrant": True})
    model.enable_input_require_grads()
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=1e-4, weight_decay=0.0, fused=True)
    print(  # noqa: T201
        "params",
        sum(p.numel() for p in params),
        "allocated GiB",
        torch.cuda.memory_allocated() / 2**30,
    )
    assert params and all(not p.requires_grad for m in layers for p in m.mlp.parameters())
    data = torch.tensor(
        json.loads(Path("long.json" if STRONG else "sample.json").read_text()),
        device="cuda",
    )
    counts = [0, 0]

    def room(x, m):
        return torch.cuda.memory_allocated() < 26 * 2**30

    hooks = [(m.mlp.forward, wrap(m.mlp, m.mlp.forward, room, counts)) for m in layers]

    def run(j, ids, y):
        for layer, pair in zip(layers, hooks, strict=True):
            layer.mlp.forward = pair[j]
        counts[:] = [0, 0]
        opt.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        out = model(input_ids=ids, labels=y, use_cache=False)
        out.loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        torch.cuda.synchronize()
        ms = 1000 * (time.perf_counter() - start)
        peak = torch.cuda.max_memory_allocated() / 2**30
        assert out.logits is None and norm.isfinite() and norm > 0
        assert counts[0] == counts[1] and (counts[0] > 0) == bool(j), counts
        summary = {
            "ms": ms,
            "loss": out.loss.item(),
            "acc": out.token_accuracy.item(),
            "peak_GiB": peak,
            "norm": norm.item(),
            "retained": counts[0],
        }
        if TRAIN_ONLY:
            return (summary,)
        return (
            summary,
            torch.cat([p.grad.detach().flatten().float() for p in params]),
            torch.cat([p.detach().flatten().float() for p in params]),
        )

    @torch.no_grad()
    def evaluate():
        model.eval()
        out = []
        for item in data[26:34]:
            x, m = item.unsqueeze(0).unbind(1)
            target = x.masked_fill(~m.bool(), -100)
            pred = model(input_ids=x, labels=target, use_cache=False, skip_logits=True)
            out.append([pred.loss.item(), pred.token_accuracy.item(), int(m[:, 1:].sum())])
        model.train()
        return out

    if STRONG:
        before = evaluate()
        assert len(before) == 8
    results = {}
    for bs in (1,) if STRONG else (2, 4, 1):
        rows = []
        for i in range(-1, 25 if STRONG else 6):
            ids, mask = data[(i + 1) * bs : (i + 2) * bs].unbind(1)
            ids = ids.contiguous()
            labels = ids.masked_fill(~mask.bool(), -100)
            if TRAIN_ONLY:
                step = run(1, ids, labels)[0]
                rows.append(step)
                Path("train.json").write_text(json.dumps(rows, indent=2))
                continue
            saved = [(p, p.detach().clone()) for p in params]
            saved.extend((t, t.clone()) for st in opt.state.values() for t in st.values())
            rng = torch.cuda.get_rng_state()
            pair = {}
            for k, j in enumerate([i % 2, 1 - i % 2]):
                if k:
                    with torch.no_grad():
                        for p, v in saved:
                            p.copy_(v)
                    if i == -1 and not results:
                        opt.state.clear()
                    torch.cuda.set_rng_state(rng)
                pair[j] = run(j, ids, labels)
            (a, g, u), (b, h, v) = pair[0], pair[1]
            grad_err = ((g - h).norm() / g.norm()).item()
            delta = (u - v).abs().max().item()
            row = {
                "old": a,
                "new": b,
                "grad_rel": grad_err,
                "adapter_max": delta,
                "exact_grad": torch.equal(g, h),
                "exact_update": torch.equal(u, v),
            }
            print(bs, i, row, flush=True)  # noqa: T201
            assert abs(a["loss"] - b["loss"]) < 1e-5 and a["acc"] == b["acc"] and grad_err < 1e-3 and delta < 1e-5
            if STRONG:
                assert row["exact_grad"] and row["exact_update"] and a["loss"] == b["loss"]
            if i >= 0:
                rows.append(row)
                results[bs] = rows
                Path("long_steps.json" if STRONG else "full.json").write_text(json.dumps(results, indent=2))
            del saved, pair, a, b, g, h, u, v
        if TRAIN_ONLY:
            continue
        print(  # noqa: T201
            "ratio",
            bs,
            statistics.median(r["old"]["ms"] for r in rows) / statistics.median(r["new"]["ms"] for r in rows),
            flush=True,
        )

    if STRONG:
        after = evaluate()
        state = get_peft_model_state_dict(model)
        assert all("lora_" in k for k in state)
        save_file(
            {k: v.cpu().contiguous() for k, v in state.items()},
            "adapter_model.safetensors",
        )
        cfg = model.peft_config["default"]
        cfg.base_model_name_or_path = "thinkingmachines/Inkling-2-Mini"
        cfg.revision = "fcd43a4241eb71e9f56f5f4d4bb125438cc613d9"
        cfg.inference_mode = True
        cfg.save_pretrained(".")
        with torch.no_grad():
            for p in params:
                p.zero_()
        set_peft_model_state_dict(model, load_file("adapter_model.safetensors"))
        loaded = evaluate()
        assert after == loaded
        Path("roundtrip.json").write_text(
            json.dumps(
                {
                    "before": before,
                    "after": after,
                    "restored": loaded,
                    "learning_steps": 26,
                    "timed_steps": 26 if TRAIN_ONLY else 25,
                },
                indent=2,
            )
        )


if __name__ == "__main__":
    main()
