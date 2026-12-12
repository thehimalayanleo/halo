"""Transfer check on all eight layers of Halo's tiny Qwen3 MoE causal LM."""

import json
from pathlib import Path
from unittest.mock import patch

import torch

from halo.distributed.expert_parallel.moe_layer import frozen_replay as fr
from halo.distributed.expert_parallel.moe_layer.layer import named_ep_layers
from halo.distributed.expert_parallel.parallelize import apply_ep_layers
from halo.models.gradient_checkpointing import enable_scoped_gradient_checkpointing
from tests.common.parallelism import single_process_ep_config
from tests.common.tiny_models import TINY_MOE_FAMILIES, tiny_family_model


def main():
    torch.manual_seed(42)
    model = tiny_family_model(TINY_MOE_FAMILIES["qwen3_moe"]).to("cuda", torch.bfloat16)
    apply_ep_layers(model, single_process_ep_config(use_grouped_gemm=True, experts_fsdp_managed=False))
    model.train().requires_grad_(False)
    layers = [layer for _, layer in named_ep_layers(model)]
    assert len(layers) == 8
    params = [p.requires_grad_() for k, p in model.named_parameters() if ".self_attn." in k]
    assert params
    enable_scoped_gradient_checkpointing(model, gradient_checkpointing_kwargs={"use_reentrant": True})
    model.enable_input_require_grads()
    results = []
    for n in [63, 128, 511]:
        ids = torch.randint(0, 1024, (2, n), device="cuda")

        def step(replay, ids=ids):
            model.zero_grad(set_to_none=True)
            for m in layers:
                m.forward = (
                    fr.FrozenExpertReplayMixin.forward.__get__(m)
                    if replay
                    else super(fr.FrozenExpertReplayMixin, m).forward
                )
            with patch.object(fr._FrozenVJP, "apply", wraps=fr._FrozenVJP.apply) as bridge:
                out = model(input_ids=ids, labels=ids, use_cache=False)
                out.loss.backward()
                assert bridge.call_count == (8 if replay else 0), bridge.call_count
            return out.loss.item(), out.logits.detach(), torch.cat([p.grad.flatten() for p in params])

        a, x, g = step(False)
        b, y, h = step(True)
        assert a == b and torch.equal(x, y) and torch.equal(g, h) and g.isfinite().all() and g.norm() > 0
        results.append(
            {"tokens": n, "batch": 2, "loss": a, "bridges": 8, "exact_logits": True, "exact_attention_grads": True}
        )
    print(results)  # noqa: T201
    Path("/results/transfer.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
