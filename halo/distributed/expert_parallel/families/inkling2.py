"""EP layers for Inkling 2 (Thinking Machines): sigmoid-routed fused experts, softcapped SwiGLU, no shared expert;
and Inkling-2-Mini, whose MoE block is a copy of Inkling 2's."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from halo.distributed.expert_parallel.moe_layer.frozen_banks import EPFrozenBankMixin
from halo.distributed.expert_parallel.moe_layer.frozen_replay import FrozenExpertReplayMixin
from halo.distributed.expert_parallel.moe_layer.shared_experts_layer import EPGroupLimitedMoELayerBase
from halo.env import env_flag
from halo.kernels.inkling2 import inkling2_kernels_enabled, packed_softcapped_swiglu
from halo.kernels.inkling2_experts import FrozenExpertDown
from halo.kernels.inkling2_grouped import IndexedProjection, expert_tiles
from halo.kernels.moe_permute import MoEWeightedUnpermute
from halo.kernels.moe_route_sort import sort_routing_by_expert
from halo.models.gradient_checkpointing import active_recompute_scope
from halo.models.moe.family_specs import INKLING2, INKLING2_LOOP
from halo.runtime.ranks import get_global_world_size

_INDEXED = env_flag("HALO_INKLING2_INDEXED_EXPERTS", False)
_COMPACT = env_flag("HALO_INKLING2_COMPACT_EXPERTS", False)


class EPInkling2MoELayer(EPFrozenBankMixin, EPGroupLimitedMoELayerBase):
    """``Inkling2TopKRouter`` selects top-k on ``sigmoid(logits)`` plus ``e_score_correction_bias``, renormalizes the
    unbiased scores and scales them by ``route_scale``: the group-limited template at one group. The expert activation
    takes gate and up together, so it is latched as the combine. Experts are bf16 parameters, or, under
    ``frozen_quantized_experts``, frozen banks in the release's NVFP4/MXFP8 layout."""

    HF_MODULE_NAMES = ("Inkling2SparseMoeBlock",)
    FAMILY = INKLING2
    _SHARED_EXPERT_REQUIRED = False
    # The router has no group limiting and always renormalizes; ``routed_scaling_factor`` stays required.
    _OPTIONAL_ROUTING_KNOBS = ("n_group", "num_group", "topk_group", "norm_topk_prob")

    def _router_logits(self, flat: torch.Tensor) -> torch.Tensor:
        """In fp32, as the upstream router; the weight is upcast too, since a loader may have cast it to the run
        dtype."""
        with torch.amp.autocast("cuda", enabled=False):
            return F.linear(self._router_input(flat).float(), self.gate.weight.float())

    def _adopt_expert_compute(self, original_layer: nn.Module, experts: nn.Module) -> None:
        """``Inkling2SoftcappedSwiGLU(gate, up)`` is the whole combine. The latch takes the bound ``forward``: assigning
        the module would register it as a submodule and leave the class-level ``None`` latch in place."""
        self.act_fn = experts.act_fn
        self._fused_glu_mul = experts.act_fn.forward


class EPInkling2LoopMoELayer(FrozenExpertReplayMixin, EPInkling2MoELayer):
    """Inkling-2-Mini's ``Inkling2LoopSparseMoeBlock``, a copy of Inkling 2's block. A looped layer's block runs once
    per pass, each call its own dispatch and combine, and under gradient checkpointing its own frame, which the
    recompute replays."""

    HF_MODULE_NAMES = ("Inkling2LoopSparseMoeBlock",)
    FAMILY = INKLING2_LOOP

    def _glu_combine_packed(self, gate_up: torch.Tensor) -> torch.Tensor:
        caps = getattr(self.act_fn, "_halo_verified_softcaps", None)
        if (
            caps
            and gate_up.is_cuda
            and gate_up.dtype == torch.bfloat16
            and self.ep_size == self.expert_tp_size == 1
            and self._use_grouped_mm
            and self._lowp is None
            and not self.has_expert_lora
            and not self.frozen_bank_weight_count()
            and not self.gate_up_proj.requires_grad
            and not self.down_proj.requires_grad
        ):
            return packed_softcapped_swiglu(gate_up, *caps)
        return super()._glu_combine_packed(gate_up)

    def _compute_experts_grouped(self, tokens, experts, weights, output_dtype, *, recv_counts):
        # Hopper's grouped GEMM and the indexed tile cross over between 128 and 256 rows per expert.
        short = (
            _INDEXED
            and tokens.is_cuda
            and 0 < tokens.shape[0] <= 2048
            and self.experts_per_rank == 128
            and tokens.is_contiguous()
            and torch.cuda.get_device_capability(tokens.device) == (9, 0)
        )
        compact = _COMPACT and 8192 <= tokens.shape[0] <= 24576
        if not (short or compact):
            return super()._compute_experts_grouped(tokens, experts, weights, output_dtype, recv_counts=recv_counts)
        scope = active_recompute_scope() if compact else None
        slot = scope.slot(self, "down") if scope and scope.grad_enabled else None
        caps = getattr(self.act_fn, "_halo_verified_softcaps", None)
        if not (
            caps
            and all(caps)
            and self.training
            and tokens.is_cuda
            and self.gate_up_proj.shape == (128, 2304, 2304)
            and self.down_proj.shape[0] == 128
            and (slot is None or not scope.is_recompute or slot.get("compact"))
            and tokens.dtype == output_dtype == torch.bfloat16
            and self.ep_size == self.expert_tp_size == get_global_world_size() == 1
            and not self.has_expert_lora
            and not self.frozen_bank_weight_count()
            and self._lowp is None
            and not self.gate_up_proj.requires_grad
            and not self.down_proj.requires_grad
            and self.gate_up_proj.dtype == self.down_proj.dtype == output_dtype
            and self.down_proj.shape[1:] == (1152, 2304)
            and inkling2_kernels_enabled()
        ):
            return super()._compute_experts_grouped(tokens, experts, weights, output_dtype, recv_counts=recv_counts)
        if slot is not None:
            slot["compact"] = True
        if short:
            indices, routing, _, ends, inverse = sort_routing_by_expert(experts, weights, 128, None)
            plan = expert_tiles(ends)
            gu = IndexedProjection.apply(tokens, self.gate_up_proj, ends, plan, indices, inverse)
            hidden = self._glu_combine_packed(gu)
            out = IndexedProjection.apply(hidden, self.down_proj, ends, plan, None, None)
            return MoEWeightedUnpermute.apply(out, routing.to(output_dtype), indices, inverse)
        x, ends, indices, routing, _, inverse = self._sort_tokens_for_grouped_mm(
            tokens, experts, weights, recv_counts=recv_counts
        )
        gu = self._grouped_mm(x, self.gate_up_proj, offs=ends)
        replay = slot.pop("value", None) if slot is not None and scope.is_recompute else None
        out = FrozenExpertDown.apply(
            gu, self.down_proj, ends.int(), routing.to(output_dtype).contiguous(), indices, inverse, caps, replay, None
        )
        if slot is not None and not scope.is_recompute and not torch.is_grad_enabled():
            slot["value"] = out.detach()
        return out
