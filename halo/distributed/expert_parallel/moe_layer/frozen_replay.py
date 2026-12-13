"""Retain the derivative graph of a deterministic frozen block inside one reentrant checkpoint frame."""

from __future__ import annotations

import torch
from torch.autograd.function import once_differentiable

from halo.models.gradient_checkpointing import active_recompute_scope
from halo.runtime.ranks import get_global_world_size


class _FrozenVJP(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, tape):
        leaf, output = tape
        ctx.save_for_backward(leaf, output)
        return output.detach()

    @staticmethod
    @once_differentiable
    def backward(ctx, dy):
        leaf, output = ctx.saved_tensors
        return torch.autograd.grad(output, leaf, dy)[0], None


def _has_headroom(layer, x: torch.Tensor) -> bool:
    """Allow for the rest of the checkpointed backbone, the next block and allocator slack."""
    if getattr(layer, "_recompute_experts", False):
        return False
    tokens = x.numel() // x.shape[-1]
    total = torch.cuda.get_device_properties(x.device).total_memory
    total *= torch.cuda.memory.get_per_process_memory_fraction(x.device)
    # In the previous 32k run the backbone grew by 1.75 MiB per token. Round up and
    # add a full sorted expert call, which can be the largest transient allocation.
    sorted_bytes = tokens * layer.top_k * (2 * x.shape[-1] + 3 * layer.down_proj.shape[1]) * x.element_size()
    reserve = (tokens << 21) + sorted_bytes + (8 << 30)
    return torch.cuda.memory_allocated(x.device) + reserve < total


class FrozenExpertReplayMixin:
    """Single-rank BF16 expert layers whose frozen forward uses no random operations."""

    def forward(self, hidden_states: torch.Tensor, **kwargs) -> torch.Tensor:
        x = hidden_states
        scope = active_recompute_scope()
        if (
            scope is None
            or not scope.grad_enabled
            or not self.training
            or kwargs
            or not x.is_cuda
            or x.dtype != torch.bfloat16
            or not self._use_grouped_mm
            or self.ep_size != 1
            or self.expert_tp_size != 1
            or get_global_world_size() != 1
            or self.has_expert_lora
            or self.frozen_bank_weight_count()
            or self._lowp is not None
            or self._forced_topk_indices is not None
            or torch.cuda.is_current_stream_capturing()
        ):
            return super().forward(x, **kwargs)

        slot = scope.slot(self, "frozen_expert_vjp")
        if scope.is_recompute:
            tape = slot.pop("tape", None)
            if tape is not None:
                return _FrozenVJP.apply(x, tape)
            return super().forward(x)
        if torch.is_grad_enabled() or any(p.requires_grad for p in self.parameters()) or not _has_headroom(self, x):
            return super().forward(x)
        with torch.enable_grad():
            leaf = x.detach().requires_grad_(True)
            output = super().forward(leaf)
        slot["tape"] = (leaf, output)
        return output.detach()
