"""Retain a frozen MoE call only inside its own reentrant checkpoint frame."""

import torch
from torch.autograd.function import once_differentiable

from halo.models.gradient_checkpointing import active_recompute_scope


class _FrozenVJP(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, tape):
        leaf, out = tape
        ctx.save_for_backward(leaf, out)
        return out.detach()

    @staticmethod
    @once_differentiable
    def backward(ctx, dy):
        leaf, out = ctx.saved_tensors
        return torch.autograd.grad(out, leaf, dy)[0], None


def wrap(layer, forward, budget, counts):
    def run(hidden_states, **kwargs):
        x = hidden_states
        scope = active_recompute_scope()
        if scope is None or not scope.grad_enabled or not layer.training or kwargs or not x.is_cuda:
            return forward(x, **kwargs)
        slot = scope.slot(layer, "frozen_expert_vjp")
        if scope.is_recompute:
            tape = slot.pop("tape", None)
            if tape is not None:
                counts[1] += 1
                return _FrozenVJP.apply(x, tape)
            return forward(x)
        if torch.is_grad_enabled() or not budget(x, layer) or any(p.requires_grad for p in layer.parameters()):
            return forward(x)
        with torch.enable_grad():
            leaf = x.detach().requires_grad_(True)
            y = forward(leaf)
        slot["tape"] = (leaf, y)
        counts[0] += 1
        return y.detach()

    return run
