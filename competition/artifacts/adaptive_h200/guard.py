"""Test checkpoint isolation and conservative fallbacks on two real Halo EP layer classes."""

import json
from pathlib import Path
from unittest.mock import patch

import torch
from torch.utils.checkpoint import checkpoint

from halo.distributed.expert_parallel.moe_layer import frozen_replay as fr
from halo.distributed.expert_parallel.moe_layer.layer import named_ep_layers
from halo.distributed.expert_parallel.parallelize import apply_ep_layers
from halo.models.gradient_checkpointing import scoped_checkpoint_func
from tests.common.parallelism import single_process_ep_config
from tests.common.tiny_models import TINY_MOE_FAMILIES, tiny_family_model


def check(family):
    torch.manual_seed(122)
    model = tiny_family_model(TINY_MOE_FAMILIES[family]).to(device="cuda", dtype=torch.bfloat16).train()
    apply_ep_layers(
        model,
        single_process_ep_config(use_grouped_gemm=True, experts_fsdp_managed=False),
    )
    m = named_ep_layers(model)[0][1].requires_grad_(False)
    assert m._use_grouped_mm
    cp = scoped_checkpoint_func(checkpoint)
    baseline = super(fr.FrozenExpertReplayMixin, m).forward
    x = torch.randn(2, 73, m.hidden_dim, device="cuda", dtype=torch.bfloat16)
    dy = torch.randn_like(x)

    def one(fn, mode=True):
        h = x.detach().requires_grad_(True)
        m.zero_grad(set_to_none=True)
        y = cp(fn, h, use_reentrant=mode)
        z = cp(fn, y + 0.1, use_reentrant=mode)
        (z + y * 0.125).backward(dy)
        return [
            y.detach(),
            z.detach(),
            h.grad,
            *[p.grad for p in m.parameters() if p.grad is not None],
        ]

    results = {}
    for kind in (
        "retained",
        "no_space",
        "non_reentrant",
        "trainable",
        "world2",
        "eval",
    ):
        m.train(kind != "eval")
        m.gate.weight.requires_grad_(kind == "trainable")
        mode = kind != "non_reentrant"
        ref = one(baseline, mode)
        with (
            patch.object(fr, "get_global_world_size", return_value=2 if kind == "world2" else 1),
            patch.object(
                fr,
                "_has_headroom",
                return_value=False if kind == "no_space" else None,
                side_effect=None if kind == "no_space" else fr._has_headroom,
            ),
            patch.object(fr._FrozenVJP, "apply", wraps=fr._FrozenVJP.apply) as call,
        ):
            val = one(m, mode)
        errors = [float((a.float() - b.float()).abs().max()) for a, b in zip(ref, val, strict=True)]
        results[kind] = {"bridges": call.call_count, "max_error": max(errors)}
        assert call.call_count == (2 if kind == "retained" else 0), results
        assert max(errors) == 0 and all(torch.isfinite(t).all() for t in val), results
    return results


if __name__ == "__main__":
    out = {}
    for name in ["inkling2_loop_text", "qwen3_moe"]:
        out[name] = check(name)
        print(name, out[name])  # noqa: T201
        Path("/results/guards.json").write_text(json.dumps(out, indent=2))
