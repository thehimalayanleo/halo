"""Inkling 2's patched forwards, on its classes and on Inkling-2-Mini's copies of them: the router and Mini's message
gates at the run dtype, the compact relative logits ``inkling2_relative_flex`` reads, short convolutions whose taps
stop at the start of each packed document, and the block and message attention residuals as plain matmuls."""

from __future__ import annotations

import functools
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
import transformers.models.inkling2.modeling_inkling2 as inkling2_modeling
import transformers.models.inkling2_loop.modeling_inkling2_loop as inkling2_loop_modeling
from liger_kernel.ops.fused_linear_cross_entropy import fused_linear_cross_entropy_forward
from liger_kernel.transformers import LigerCrossEntropyLoss
from liger_kernel.transformers.model.output_classes import LigerMoeCausalLMOutputWithPast
from torch.autograd.function import once_differentiable

from halo.kernels.inkling2 import (
    FrozenRMSNorm,
    fused_block_attention_residual,
    fused_dual_rms_norm_cat,
    fused_dynamic_short_conv,
    fused_l2_clip,
    fused_short_conv,
    fused_sigmoid_mul,
    fused_softcapped_swiglu,
    fused_tanh_message_blend,
    inkling2_kernels_enabled,
    softcapped_swiglu_eager,
    supports_fused_block_attention_residual,
)
from halo.models.attention.inkling2_relative_flex import INKLING2_RELATIVE_FLEX
from halo.models.gradient_checkpointing import active_recompute_scope, patch_layer_forward
from halo.models.head_transform import resolve_head_transform
from halo.models.inkling2_retention import training_body
from halo.models.introspection.param_roles import FP32_INTERLAYER_RESIDUAL_ATTR
from halo.models.segment_markers import positions_restart
from halo.models.upstream.upstream_guard import takes_legacy_cache_names, verify_upstream_parameters

# ``Inkling2TopKRouter``'s renormalization floor.
_TOPK_WEIGHT_NORM_EPS = 1e-20
# Kept for the parity tests: this module is the only one that replaces them.
UPSTREAM_GET_RELATIVE_DISTANCE = inkling2_modeling.get_relative_distance
UPSTREAM_BLOCK_ATTENTION_RESIDUAL_FORWARD = inkling2_modeling.Inkling2BlockAttentionResidual.forward
UPSTREAM_LOOP_GET_RELATIVE_DISTANCE = inkling2_loop_modeling.get_relative_distance
UPSTREAM_MESSAGE_ATTENTION_RESIDUAL_FORWARD = inkling2_loop_modeling.Inkling2LoopMessageAttentionResidual.forward

# Set on the forward's ``position_ids``: per kernel size, the convolution taps that cross a document start, and
# whether a row restarts.
_CONV_CACHE_ATTR = "_inkling2_conv_boundaries"


def _router_forward(self, hidden_states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """The upstream router matmuls fp32 hidden states against a weight transformers pins to fp32; the toolkit trains
    that weight at the run dtype (FSDP2 takes one dtype per shard group), so it is upcast at use."""
    flat = hidden_states.float().reshape(-1, self.hidden_dim)
    logits = F.linear(flat, self.weight.float())
    scores = self.score_fn(logits)
    indices = torch.topk(scores + self.e_score_correction_bias, self.top_k, dim=-1, sorted=False).indices
    weights = scores.gather(1, indices)
    weights = weights / (weights.sum(dim=-1, keepdim=True) + _TOPK_WEIGHT_NORM_EPS)
    return logits, weights * self.routed_scaling_factor, indices


def _block_attention_residual_forward(self, block_states, partial_block_states):
    """Each position's queries attend over its block states. On CUDA runs Halo's streaming Triton kernel without
    materializing fp32 ``stacked_states``; otherwise runs the plain fp32 matmul form."""
    hidden_size = partial_block_states.shape[-1]
    queries = self.query.view(-1, hidden_size)
    if supports_fused_block_attention_residual(block_states, partial_block_states, queries, self.norm):
        eps = getattr(self.norm, "variance_epsilon", getattr(self.norm, "eps", 1e-6))
        return fused_block_attention_residual(block_states, partial_block_states, queries, eps=eps).unbind(-2)
    stacked_states = torch.cat([block_states, partial_block_states.unsqueeze(-2)], dim=-2).float()
    stacked_states = self.norm(stacked_states)
    queries = queries.float()
    # [..., blocks, queries], normalized over the blocks
    weights = (stacked_states @ queries.T * hidden_size**-0.5).softmax(dim=-2)
    return (weights.transpose(-1, -2) @ stacked_states).unbind(-2)


def _gate_projection(linear: nn.Module, inputs: torch.Tensor) -> torch.Tensor:
    """``linear`` through its own call, which FSDP2's unshard hooks and a PEFT adapter wrap, on input at its weight's
    dtype: fp32 where the run keeps the pin (fp32 masters), the run dtype where it casts it, which upstream's fp32
    input would not meet."""
    return linear(inputs.to(linear.weight.dtype)).float()


def _is_plain_linear(module: nn.Module) -> bool:
    return (
        isinstance(module, nn.Linear)
        and type(module).forward is nn.Linear.forward
        and not module._forward_hooks
        and not module._forward_pre_hooks
    )


def _message_gate_forward(self, hidden_states: torch.Tensor, message: torch.Tensor) -> torch.Tensor:
    """Inkling-2-Mini's ``(1 - forget) * hidden + gain * message``. On CUDA fuses the dual RMSNorm+cat and
    tanh+blend epilogue around cuBLAS gate projections; falls back to eager on CPU."""
    if inkling2_kernels_enabled() and hidden_states.is_cuda and getattr(self.norm, "weight", None) is None:
        eps = float(getattr(self.norm, "eps", getattr(self.norm, "variance_epsilon", 1e-6)))
        gate_in = fused_dual_rms_norm_cat(hidden_states, message, eps, self.down_proj.weight.dtype)
        gate_hidden_states = self.down_proj(gate_in)
        # The blend kernel upcasts on load, so preserve the narrower projection outputs for backward.
        f_pre = self.forget_gate_proj(gate_hidden_states.to(self.forget_gate_proj.weight.dtype))
        m_pre = self.message_gate_proj(gate_hidden_states.to(self.message_gate_proj.weight.dtype))
        return fused_tanh_message_blend(f_pre, m_pre, hidden_states, message)
    hidden_states, message = hidden_states.float(), message.float()
    gate_hidden_states = torch.cat([self.norm(hidden_states), self.norm(message)], dim=-1)
    gate_hidden_states = self.down_proj(gate_hidden_states.to(self.down_proj.weight.dtype)).float()
    forget_gate = torch.tanh(_gate_projection(self.forget_gate_proj, gate_hidden_states))
    message_gate = torch.tanh(_gate_projection(self.message_gate_proj, gate_hidden_states))
    return (1 - forget_gate) * hidden_states + message_gate * message


def _message_attention_residual_forward(self, block_states, partial_block_states, loop_layer_idx):
    """Inkling-2-Mini's messages: a looped layer's four queries attend over the previous pass's block states."""
    queries = self.query[loop_layer_idx]
    if supports_fused_block_attention_residual(block_states, partial_block_states, queries, self.norm):
        eps = getattr(self.norm, "variance_epsilon", getattr(self.norm, "eps", 1e-6))
        return fused_block_attention_residual(block_states, partial_block_states, queries, eps=eps)
    stacked_states = torch.cat([block_states, partial_block_states.unsqueeze(-2)], dim=-2).float()
    stacked_states = self.norm(stacked_states)
    hidden_size = stacked_states.shape[-1]
    queries = queries.float()
    # [..., blocks, 4], normalized over the blocks -> [..., 4, hidden]
    weights = (stacked_states @ queries.T * hidden_size**-0.5).softmax(dim=-2)
    return weights.transpose(-1, -2) @ stacked_states


def _relative_distance_forward(upstream):
    """Without a cache, every layer's distance is ``arange(q)[:, None] - arange(q)[None, :]``, which the model builds
    as two dense int64 ``[q_len, q_len]`` matrices held through the decoder loop (16 GiB at 32,768 tokens) while
    ``inkling2_relative_flex`` reads only their shape. Here it is a zero-stride view of that shape, and the eager bias
    rebuilds the values for its own layer."""

    @functools.wraps(upstream)
    def get_relative_distance(inputs_embeds, cache, is_sliding):
        if cache is not None:
            return upstream(inputs_embeds, cache, is_sliding)
        q_len = inputs_embeds.shape[1]
        return torch.zeros((), dtype=torch.long, device=inputs_embeds.device).expand(q_len, q_len)

    return get_relative_distance


def _relative_position_bias_forward(upstream):
    """Under ``inkling2_relative_flex``, the ``[batch, heads, q_len, rel_extent]`` logits in place of the dense
    ``[batch, heads, q_len, kv_len]`` bias the eager path adds."""

    def forward(self, hidden_states, relative_distance, position_ids):
        # Cached decode always uses the upstream bias in key order, even when kv_len equals rel_extent.
        q_len, kv_len = relative_distance.shape[-2:]
        if not getattr(self, "emits_compact_logits", False) or q_len != kv_len:
            if relative_distance.stride() == (0, 0):  # get_relative_distance's stand-in for an uncached forward
                positions = torch.arange(q_len, device=relative_distance.device)
                relative_distance = positions[:, None] - positions[None, :]
            return upstream(self, hidden_states, relative_distance, position_ids)
        relative_states = self.linear(hidden_states).view(*hidden_states.shape[:-1], self.num_heads, -1)
        relative_states = self.norm(relative_states, position_ids)
        # Emit [B, H, Q, rel_extent] contiguous when CUDA FlashAttention is active (6 MB transpose before matmul
        # avoids a 400 MB strided gather in attention); keep upstream layout on CPU/fp32 for FlexAttention guards.
        if (
            inkling2_kernels_enabled()
            and hidden_states.is_cuda
            and q_len == kv_len
            and hidden_states.dtype in (torch.bfloat16, torch.float16)
        ):
            basis = relative_states.transpose(1, 2).contiguous()
            bias = basis @ self.proj
            if (
                self.training
                and bias.requires_grad
                and not self.proj.requires_grad
                and basis.dtype == bias.dtype == self.proj.dtype
                and active_recompute_scope() is None
            ):
                # Reproject only for resident calls. Checkpointed layers already rebuild this tensor.
                bias._inkling_basis = (basis, self.proj)
            return bias
        # relative_states: [batch, q_len, num_heads, d_rel] -> [batch, num_heads, q_len, rel_extent]
        return (relative_states @ self.proj).transpose(1, 2)

    return forward


def _decoder_layer_forward(upstream):
    """Sets what the layer's patched modules read for this call: whether the relative logits stay compact, and on each
    short convolution the ``position_ids`` of a full-sequence forward (None under a KV cache). Set per layer call, so
    a gradient-checkpoint recompute, which calls the layer again, sets it too, as does each pass of a looped layer."""

    @takes_legacy_cache_names
    @functools.wraps(upstream)
    def forward(self, *args, **kwargs):
        attention = self.self_attn
        attention.relative_position_bias.emits_compact_logits = (
            attention.config._attn_implementation == INKLING2_RELATIVE_FLEX
        )
        positions = kwargs.get("position_ids") if kwargs.get("cache") is None else None
        convolutions = (
            attention.k_proj.sconv,
            attention.v_proj.sconv,
            self.post_attention_convolution,
            self.post_mlp_convolution,
        )
        for convolution in convolutions:
            convolution.document_positions = positions
        try:
            return upstream(self, *args, **kwargs)
        finally:
            for convolution in convolutions:
                convolution.document_positions = None

    return forward


def _conv_boundaries(position_ids: torch.Tensor) -> dict:
    """Positions may be refilled in place between forwards. Inference tensors have no version counter."""
    if torch.is_inference(position_ids):
        return {}
    entry = getattr(position_ids, _CONV_CACHE_ATTR, None)
    if entry is None or entry[0] != position_ids._version:
        entry = (position_ids._version, {})
        setattr(position_ids, _CONV_CACHE_ATTR, entry)
    return entry[1]


def crossing_taps(position_ids: torch.Tensor, kernel_size: int) -> tuple[tuple[int, torch.Tensor], ...]:
    """Per lag, the tokens of a one-row ``position_ids`` whose tap at that lag reaches into the previous document:
    ``position < lag <= token index``. Empty on a row holding one document."""
    cache = _conv_boundaries(position_ids)
    if kernel_size not in cache:
        positions = position_ids[0]
        index = torch.arange(positions.shape[0], device=positions.device)
        taps = []
        for lag in range(1, kernel_size):
            tokens = torch.nonzero((positions < lag) & (index >= lag)).squeeze(-1)
            if tokens.numel():
                taps.append((lag, tokens))
        cache[kernel_size] = tuple(taps)
    return cache[kernel_size]


def _has_restart(position_ids: torch.Tensor) -> bool:
    cache = _conv_boundaries(position_ids)
    if "restart" not in cache:
        cache["restart"] = positions_restart(position_ids)
    return cache["restart"]


def _fused_positions(convolution, hidden_states: torch.Tensor) -> torch.Tensor | None:
    """The fused kernels read positions directly. Avoid building a nonzero index list for each lag."""
    positions = getattr(convolution, "document_positions", None)
    if positions is None or positions.ndim != 2:
        return None
    if positions.shape[0] != 1 or hidden_states.shape[0] != 1:
        _layer_crossing_taps(convolution, hidden_states)  # Validate unsupported packed batches.
        return None
    return positions[0] if torch.cuda.is_current_stream_capturing() or _has_restart(positions) else None


def _layer_crossing_taps(convolution, hidden_states: torch.Tensor) -> tuple[tuple[int, torch.Tensor], ...]:
    positions = getattr(convolution, "document_positions", None)
    if positions is None or positions.dim() != 2:
        return ()
    if positions.shape[0] != 1:
        if _has_restart(positions):
            raise ValueError(
                f"position_ids of shape {tuple(positions.shape)} restart inside a row: the short convolutions stop "
                "their taps at document starts on one [1, N] row only; packed documents run as one [1, N] row."
            )
        return ()
    taps = crossing_taps(positions, convolution.conv_kernel_size)
    if taps and hidden_states.shape[0] != 1:
        raise ValueError(
            f"A batch of {hidden_states.shape[0]} rows shares one position_ids row that restarts; packed documents "
            "run as one [1, N] row."
        )
    return taps


def _short_convolution_forward(upstream):
    """On CUDA runs Halo's fused depthwise causal conv + residual + scale (single-doc or packed); otherwise runs
    upstream (with crossing taps subtracted on a packed row)."""

    @takes_legacy_cache_names
    def forward(self, hidden_states, dynamic_input=None, cache=None, conv_mask=None, cache_offset=0, **kwargs):
        if (
            inkling2_kernels_enabled()
            and hidden_states.is_cuda
            and cache is None
            and conv_mask is None
            and kwargs.get("seq_idx") is None
            and hidden_states.dtype in (torch.bfloat16, torch.float16, torch.float32)
            and 1 <= self.conv_kernel_size <= 8
            and not self.conv1d._forward_hooks
            and not self.conv1d._forward_pre_hooks
        ):
            pos = _fused_positions(self, hidden_states)
            return fused_short_conv(
                hidden_states, self.conv1d.weight.squeeze(1), self.conv1d.bias, pos, self.conv_kernel_size
            )
        taps = () if cache is not None else _layer_crossing_taps(self, hidden_states)
        if not taps:
            return upstream(
                self,
                hidden_states,
                dynamic_input,
                cache=cache,
                conv_mask=conv_mask,
                cache_offset=cache_offset,
                **kwargs,
            )
        input_dtype = hidden_states.dtype
        residual = hidden_states.float()
        context = inkling2_modeling.apply_mask_to_padding_states(residual, conv_mask).transpose(1, 2)
        weight = self.conv1d.weight.squeeze(1)
        out = inkling2_modeling.causal_conv1d_fn(context, weight, self.conv1d.bias)
        # Output t sums weight[:, K - 1 - lag] * x[t - lag]; remove the terms whose source token is another document's.
        for lag, tokens in taps:
            leaked = weight[:, self.conv_kernel_size - 1 - lag, None] * context[0][:, tokens - lag]
            out = out.index_add(-1, tokens, -leaked.to(out.dtype).unsqueeze(0))
        out = (out.transpose(1, 2) + residual) / math.sqrt(self.conv_kernel_size + 1)
        return out.to(input_dtype)

    return forward


def _dynamic_short_convolution_forward(upstream):
    """On CUDA runs Halo's fused dynamic short convolution (single-doc or packed) without 5D unfold; otherwise runs
    upstream (with crossing taps zeroed on a packed row)."""

    @takes_legacy_cache_names
    def forward(self, hidden_states, dynamic_input, cache=None, conv_mask=None, cache_offset=0, **kwargs):
        kernel_size = self.conv_kernel_size
        input_dtype = hidden_states.dtype
        batch_size, seq_len, hidden_size = hidden_states.shape
        if (
            inkling2_kernels_enabled()
            and hidden_states.is_cuda
            and cache is None
            and conv_mask is None
            and kwargs.get("seq_idx") is None
            and input_dtype in (torch.bfloat16, torch.float16, torch.float32)
            and 1 <= kernel_size <= 8
            and (hidden_size // self.num_heads) <= 256
        ):
            dyn_w = self.weight_proj(dynamic_input).float().view(batch_size, seq_len, self.num_heads, kernel_size)
            static_w_t = self.static_weight.float().T
            pos = _fused_positions(self, hidden_states)
            return fused_dynamic_short_conv(hidden_states, dyn_w, static_w_t, pos, self.num_heads, kernel_size)
        taps = () if cache is not None else _layer_crossing_taps(self, hidden_states)
        if not taps:
            return upstream(
                self,
                hidden_states,
                dynamic_input,
                cache=cache,
                conv_mask=conv_mask,
                cache_offset=cache_offset,
                **kwargs,
            )
        dynamic_weights = self.weight_proj(dynamic_input).float()
        dynamic_weights = dynamic_weights.view(batch_size, seq_len, self.num_heads, 1, kernel_size)
        weights = self.static_weight.float().T.view(self.num_heads, -1, kernel_size) + dynamic_weights
        # The tap at lag l reads the token l back, which is in this token's document only while l <= its position.
        positions = self.document_positions[0]
        reach = positions[:, None] >= torch.arange(kernel_size, device=positions.device)
        weights = weights * reach[None, :, None, None, :]

        residual = hidden_states.float()
        context = inkling2_modeling.apply_mask_to_padding_states(residual, conv_mask).transpose(1, 2)
        context = F.pad(context, (kernel_size - 1, 0))
        windows = context.unfold(-1, kernel_size, 1).flip(-1).transpose(1, 2)
        windows = windows.reshape(batch_size, seq_len, self.num_heads, -1, kernel_size)
        out = (windows * weights).sum(-1).reshape(batch_size, seq_len, hidden_size)
        return ((out + residual) / math.sqrt(2 * kernel_size + 1)).to(input_dtype)

    return forward


def _frozen_rms_norm_forward(upstream):
    def forward(self, hidden_states):
        x = hidden_states
        if (
            inkling2_kernels_enabled()
            and self.training
            and x.is_cuda
            and x.is_contiguous()
            and x.dtype in (torch.float32, torch.bfloat16)
            and not self.weight.requires_grad
            and self.weight.is_contiguous()
            and self.weight.shape == (x.shape[-1],)
            and x.numel()
            and 0 < x.shape[-1] <= 8192
        ):
            return FrozenRMSNorm.apply(x, self.weight, self.variance_epsilon)
        return upstream(self, hidden_states)

    return forward


def _unweighted_rms_norm_forward(upstream):
    """Fused PyTorch RMSNorm for Inkling 2's weightless norms on CUDA."""

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        if inkling2_kernels_enabled() and hidden_states.is_cuda:
            return F.rms_norm(hidden_states, (hidden_states.shape[-1],), None, self.eps)
        return upstream(self, hidden_states)

    return forward


def _gated_output_projection_forward(upstream):
    """Fused sigmoid-mul epilogue for Inkling 2's gated attention output projection on CUDA."""

    def forward(self, attn_output: torch.Tensor, hidden_states: torch.Tensor) -> torch.Tensor:
        if inkling2_kernels_enabled() and attn_output.is_cuda:
            return self.linear(fused_sigmoid_mul(attn_output, self.gate_proj(hidden_states)))
        return upstream(self, attn_output, hidden_states)

    return forward


def _l2_clip_forward(upstream):
    """Fused Triton L2-clip for Inkling 2's key projection norm on CUDA."""

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        if inkling2_kernels_enabled() and hidden_states.is_cuda:
            return fused_l2_clip(hidden_states, None, float(self.threshold))
        return upstream(self, hidden_states)

    return forward


def _scaled_l2_clip_forward(upstream):
    """Fused Triton scaled L2-clip for Inkling 2's sliding query & relative-bias norms on CUDA."""

    def forward(self, hidden_states: torch.Tensor, position_ids: torch.Tensor | None = None) -> torch.Tensor:
        if inkling2_kernels_enabled() and hidden_states.is_cuda:
            return fused_l2_clip(hidden_states, self.scale, float(self.threshold))
        return upstream(self, hidden_states, position_ids)

    return forward


def _log_scaled_l2_clip_forward(upstream):
    """Fused Triton scaled L2-clip before position log-scaling on Inkling 2's full-attention queries."""

    def forward(self, hidden_states: torch.Tensor, position_ids: torch.Tensor) -> torch.Tensor:
        if inkling2_kernels_enabled() and hidden_states.is_cuda:
            clipped = fused_l2_clip(hidden_states, self.scale, float(self.l2_clip.threshold))
            return self.log_scale(clipped, position_ids)
        return upstream(self, hidden_states, position_ids)

    return forward


@functools.lru_cache(maxsize=8)
def _softcap_ce_loss(softcap: float | None) -> LigerCrossEntropyLoss:
    return LigerCrossEntropyLoss(
        ignore_index=-100,
        reduction="sum",
        softcap=softcap,
        return_predicted_tokens=True,
    )


def _frozen_head_ce(hidden, weight, targets, softcap, chunk_size):
    """Only supervised rows need logits. All context tokens remain in the transformer."""
    keep = torch.nonzero(targets != -100, as_tuple=True)[0]
    labels = targets.index_select(0, keep)
    grad = torch.zeros_like(hidden) if hidden.requires_grad else None
    loss = hidden.new_zeros((), dtype=torch.float32)
    correct = targets.new_zeros((), dtype=torch.int64)
    if labels.numel() and not bool(((labels >= 0) & (labels < weight.shape[0])).all()):
        raise ValueError("Inkling target outside the output vocabulary")
    # The outer loop bounds the number of logits. Keep Liger's inner chunk intact so
    # the BF16 matmuls stay large. It reuses logits for dlogits and accumulates loss in fp32.
    budget = math.ceil(weight.shape[0] / hidden.shape[1])
    for start in range(0, keep.numel(), chunk_size):
        rows = keep[start : start + chunk_size]
        y = labels[start : start + chunk_size]
        x = hidden.index_select(0, rows)
        value, _, _, pred, dx, _, _ = fused_linear_cross_entropy_forward(
            x,
            weight,
            y,
            reduction="sum",
            softcap=softcap,
            return_predicted_tokens=True,
            compute_gradients=hidden.requires_grad,
            chunk_mem_const=budget,
        )
        loss.add_(value)
        correct.add_((pred == y).sum())
        if grad is not None:
            grad.index_copy_(0, rows, dx)
    return loss, correct, grad


class _ChunkedSoftcapLinearCE(torch.autograd.Function):
    """Fixed-chunk softcapped LM-head + Liger CE avoiding `[N, V]` logits while saturating Tensor Core GEMMs."""

    @staticmethod
    def forward(
        ctx,
        hidden: torch.Tensor,
        weight: torch.Tensor,
        targets: torch.Tensor,
        softcap: float | None,
        chunk_size: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if (
            not weight.requires_grad
            and hidden.is_cuda
            and hidden.dtype == torch.bfloat16
            and weight.dtype == hidden.dtype
        ):
            loss, correct, dh = _frozen_head_ce(hidden, weight, targets, softcap, chunk_size)
            ctx.save_for_backward(dh, None)
            ctx.weight_dtype = weight.dtype
            return loss, correct
        n_rows = hidden.shape[0]
        need_dh = hidden.requires_grad
        need_dw = weight.requires_grad
        d_hidden = torch.empty_like(hidden) if need_dh else None
        d_weight = torch.zeros_like(weight, dtype=torch.float32) if need_dw else None
        total_loss = torch.zeros((), device=hidden.device, dtype=torch.float32)
        total_correct = torch.zeros((), device=hidden.device, dtype=torch.int64)

        ce_fn = _softcap_ce_loss(softcap)
        w_det = weight.detach()
        with torch.enable_grad():
            for start in range(0, n_rows, chunk_size):
                end = min(start + chunk_size, n_rows)
                hc = hidden[start:end].detach()
                tc = targets[start:end]
                lc = F.linear(hc, w_det).float().detach().requires_grad_(need_dh or need_dw)
                res = ce_fn(lc, tc)
                loss_c = res.loss if hasattr(res, "loss") else res[0]
                pred_c = res.predicted_tokens if hasattr(res, "predicted_tokens") else res[1]
                total_loss.add_(loss_c.detach().float())
                total_correct.add_(((pred_c == tc) & (tc != -100)).sum())
                if need_dh or need_dw:
                    (d_logits_c,) = torch.autograd.grad(loss_c, lc)
                    dl_w = d_logits_c.to(w_det.dtype)
                    if need_dh:
                        torch.mm(dl_w, w_det, out=d_hidden[start:end])
                    if need_dw:
                        d_weight.add_(torch.mm(dl_w.T, hc).float())

        ctx.save_for_backward(d_hidden, d_weight)
        ctx.weight_dtype = weight.dtype
        return total_loss, total_correct

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_loss: torch.Tensor, _grad_correct):
        d_hidden, d_weight = ctx.saved_tensors
        dh = d_hidden * grad_loss.to(d_hidden.dtype) if d_hidden is not None else None
        dw = (d_weight * grad_loss.float()).to(ctx.weight_dtype) if d_weight is not None else None
        return dh, dw, None, None, None


def _fused_causal_lm_forward(upstream):
    """Chunked softcapped linear cross-entropy for Inkling 2 heads during training (no [N, V] logits)."""

    @functools.wraps(upstream)
    def forward(self, *args, **kwargs):
        skip_logits = kwargs.get("skip_logits")
        want_fused = skip_logits is True or (self.training and skip_logits is not False)
        text_cfg = getattr(self.config, "text_config", self.config)
        router_aux_on = bool(kwargs.get("output_router_logits") or getattr(text_cfg, "output_router_logits", False))
        logits_to_keep = kwargs.get("logits_to_keep", 0)
        if (
            args
            or not want_fused
            or not inkling2_kernels_enabled()
            or kwargs.get("labels") is None
            or logits_to_keep not in (0, None)
            or kwargs.get("use_token_scaling")
            or kwargs.get("shift_labels") is not None
            or router_aux_on
            or kwargs.get("return_dict") is False
            or not _is_plain_linear(self.lm_head)
            or self.lm_head.bias is not None
            or not self.lm_head.weight.is_cuda
        ):
            return upstream(self, *args, **kwargs)

        transform = getattr(self, "_halo_verified_head_transform", None)
        if transform is None:
            transform = resolve_head_transform(self)
            self._halo_verified_head_transform = transform
        model_kwargs = dict(kwargs)
        labels = model_kwargs.pop("labels")
        model_kwargs.pop("logits_to_keep", None)
        model_kwargs.pop("skip_logits", None)
        model_kwargs.pop("return_token_accuracy", None)
        num_items_in_batch = model_kwargs.pop("num_items_in_batch", None)
        model_kwargs.pop("use_token_scaling", None)

        outputs = training_body(self.model, model_kwargs)
        hidden = transform.scale_hidden(outputs.last_hidden_state)
        if transform.logit_scale is not None:
            hidden = hidden * transform.logit_scale
        weight, _ = transform.kept_rows(self.lm_head.weight, None)
        if not weight.requires_grad:
            weight = weight.detach()
        if hidden.dtype != weight.dtype:
            hidden = hidden.to(weight.dtype)

        shift_labels = F.pad(labels, (0, 1), value=-100)[..., 1:].contiguous()
        flat_hidden = hidden.reshape(-1, hidden.shape[-1])
        flat_targets = shift_labels.reshape(-1)
        loss_sum, correct_sum = _ChunkedSoftcapLinearCE.apply(
            flat_hidden, weight, flat_targets, transform.softcap, 2048
        )
        valid = (flat_targets != -100).sum().to(loss_sum.dtype).clamp(min=1.0)
        if num_items_in_batch is not None:
            denom = (
                num_items_in_batch.to(loss_sum.device, dtype=loss_sum.dtype)
                if torch.is_tensor(num_items_in_batch)
                else float(num_items_in_batch)
            )
            loss = loss_sum / denom
        else:
            loss = loss_sum / valid
        token_accuracy = correct_sum.to(torch.float32) / valid

        return LigerMoeCausalLMOutputWithPast(
            loss=loss,
            aux_loss=None,
            token_accuracy=token_accuracy,
            logits=None,
            cache=outputs.cache if hasattr(outputs, "cache") else getattr(outputs, "past_key_values", None),
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
            router_logits=getattr(outputs, "router_logits", None),
        )

    return forward


def _extract_cap(obj: object) -> float | None:
    if obj is None:
        return None
    if isinstance(obj, (int, float)):
        return float(obj)
    for attr in ("cap", "softcap", "limit", "value", "scale"):
        val = getattr(obj, attr, None)
        if isinstance(val, (int, float)):
            return float(val)
    if callable(obj):
        with torch.no_grad():
            asymp = float(obj(torch.tensor([1e6], dtype=torch.float32)).item())
        return asymp if 0.0 < asymp < 1e5 else None
    return None


def _resolve_softcaps(module: nn.Module) -> tuple[float | None, float | None]:
    gate_obj = getattr(module, "gate_softcap", getattr(module, "mlp_gate_softcap", None))
    up_obj = getattr(module, "up_softcap", getattr(module, "mlp_up_softcap", None))
    return _extract_cap(gate_obj), _extract_cap(up_obj)


def _softcapped_swiglu_forward(upstream):
    """Fused Triton softcapped SwiGLU on CUDA; verified once per instance against upstream before latching."""

    def forward(self, gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
        if not gate.is_cuda or not inkling2_kernels_enabled():
            return upstream(self, gate, up)
        caps = getattr(self, "_halo_verified_softcaps", None)
        if caps is None:
            gate_cap, up_cap = _resolve_softcaps(self)
            probe_g = torch.tensor([-5.0, -0.5, 0.0, 0.7, 6.0], dtype=torch.float32)
            probe_u = torch.tensor([-30.0, -1.0, 0.25, 2.0, 35.0], dtype=torch.float32)
            with torch.no_grad():
                want = upstream(self, probe_g, probe_u)
                got = softcapped_swiglu_eager(probe_g, probe_u, gate_cap, up_cap)
            caps = (gate_cap, up_cap) if torch.allclose(got, want, rtol=1e-5, atol=1e-6) else False
            self._halo_verified_softcaps = caps
        if caps is False:
            return upstream(self, gate, up)
        return fused_softcapped_swiglu(gate, up, caps[0], caps[1])

    return forward


_CONVOLUTION_PARAMETERS = ("self", "hidden_states", "dynamic_input", "cache", "conv_mask", "cache_offset", "kwargs")


def _patch_module(modeling, prefix: str, decoder_layers: tuple[str, ...]) -> None:
    """One modeling module's copies of the Inkling 2 classes, ``prefix`` naming them (``Inkling2``, ``Inkling2Loop``)."""

    def cls(name: str):
        return getattr(modeling, f"{prefix}{name}")

    router = cls("TopKRouter")
    if router.forward is _router_forward:
        return
    upstream = {
        "relative_distance": modeling.get_relative_distance,
        "relative_position_bias": cls("RelativePositionBias").forward,
        "short_convolution": cls("ShortConvolution").forward,
        "dynamic_short_convolution": cls("DynamicShortConvolution").forward,
    }
    verify_upstream_parameters(router.forward, ("self", "hidden_states"), "_router_forward")
    verify_upstream_parameters(
        upstream["relative_distance"], ("inputs_embeds", "cache", "is_sliding"), "_relative_distance_forward"
    )
    verify_upstream_parameters(
        upstream["relative_position_bias"],
        ("self", "hidden_states", "relative_distance", "position_ids"),
        "_relative_position_bias_forward",
    )
    verify_upstream_parameters(upstream["short_convolution"], _CONVOLUTION_PARAMETERS, "_short_convolution_forward")
    verify_upstream_parameters(
        upstream["dynamic_short_convolution"], _CONVOLUTION_PARAMETERS, "_dynamic_short_convolution_forward"
    )
    verify_upstream_parameters(
        cls("BlockAttentionResidual").forward,
        ("self", "block_states", "partial_block_states"),
        "_block_attention_residual_forward",
    )
    patch_layer_forward(router, _router_forward)
    modeling.get_relative_distance = _relative_distance_forward(upstream["relative_distance"])
    patch_layer_forward(cls("BlockAttentionResidual"), _block_attention_residual_forward)
    patch_layer_forward(
        cls("RelativePositionBias"), _relative_position_bias_forward(upstream["relative_position_bias"])
    )
    patch_layer_forward(cls("ShortConvolution"), _short_convolution_forward(upstream["short_convolution"]))
    patch_layer_forward(
        cls("DynamicShortConvolution"), _dynamic_short_convolution_forward(upstream["dynamic_short_convolution"])
    )
    swiglu = getattr(modeling, f"{prefix}SoftcappedSwiGLU", None)
    if swiglu is not None:
        verify_upstream_parameters(swiglu.forward, ("self", "gate", "up"), "_softcapped_swiglu_forward")
        patch_layer_forward(swiglu, _softcapped_swiglu_forward(swiglu.forward))
    if prefix == "Inkling2Loop":
        norm = cls("RMSNorm")
        verify_upstream_parameters(norm.forward, ("self", "hidden_states"), "_frozen_rms_norm_forward")
        patch_layer_forward(norm, _frozen_rms_norm_forward(norm.forward))
    unweighted_norm = getattr(modeling, f"{prefix}UnweightedRMSNorm", None)
    if unweighted_norm is not None:
        verify_upstream_parameters(unweighted_norm.forward, ("self", "hidden_states"), "_unweighted_rms_norm_forward")
        patch_layer_forward(unweighted_norm, _unweighted_rms_norm_forward(unweighted_norm.forward))
    gated_o_proj = getattr(modeling, f"{prefix}GatedOutputProjection", None)
    if gated_o_proj is not None:
        verify_upstream_parameters(
            gated_o_proj.forward, ("self", "attn_output", "hidden_states"), "_gated_output_projection_forward"
        )
        patch_layer_forward(gated_o_proj, _gated_output_projection_forward(gated_o_proj.forward))
    l2_clip = getattr(modeling, f"{prefix}L2Clip", None)
    if l2_clip is not None:
        verify_upstream_parameters(l2_clip.forward, ("self", "hidden_states"), "_l2_clip_forward")
        patch_layer_forward(l2_clip, _l2_clip_forward(l2_clip.forward))
    scaled_l2_clip = getattr(modeling, f"{prefix}ScaledL2Clip", None)
    if scaled_l2_clip is not None:
        verify_upstream_parameters(
            scaled_l2_clip.forward, ("self", "hidden_states", "position_ids"), "_scaled_l2_clip_forward"
        )
        patch_layer_forward(scaled_l2_clip, _scaled_l2_clip_forward(scaled_l2_clip.forward))
    log_scaled_l2_clip = getattr(modeling, f"{prefix}LogScaledL2Clip", None)
    if log_scaled_l2_clip is not None:
        verify_upstream_parameters(
            log_scaled_l2_clip.forward, ("self", "hidden_states", "position_ids"), "_log_scaled_l2_clip_forward"
        )
        patch_layer_forward(log_scaled_l2_clip, _log_scaled_l2_clip_forward(log_scaled_l2_clip.forward))
    for head_name in ("ForConditionalGeneration", "ForCausalLM"):
        head_cls = getattr(modeling, f"{prefix}{head_name}", None)
        if head_cls is not None:
            patch_layer_forward(head_cls, _fused_causal_lm_forward(head_cls.forward))
    for name in decoder_layers:
        layer = cls(name)
        patch_layer_forward(layer, _decoder_layer_forward(layer.forward))


def apply_inkling2_patches() -> None:
    """Inkling 2's and Inkling-2-Mini's modules, each patched once."""
    _patch_module(inkling2_modeling, "Inkling2", ("SlidingDecoderLayer", "FullDecoderLayer"))
    message_residual = inkling2_loop_modeling.Inkling2LoopMessageAttentionResidual
    message_gate = inkling2_loop_modeling.Inkling2LoopMessageGate
    if message_residual.forward is not _message_attention_residual_forward:
        verify_upstream_parameters(
            message_residual.forward,
            ("self", "block_states", "partial_block_states", "loop_layer_idx"),
            "_message_attention_residual_forward",
        )
        verify_upstream_parameters(message_gate.forward, ("self", "hidden_states", "message"), "_message_gate_forward")
    _patch_module(
        inkling2_loop_modeling,
        "Inkling2Loop",
        ("SlidingDecoderLayer", "FullDecoderLayer", "SlidingLoopDecoderLayer", "FullLoopDecoderLayer"),
    )
    if message_residual.forward is not _message_attention_residual_forward:
        patch_layer_forward(message_residual, _message_attention_residual_forward)
        patch_layer_forward(message_gate, _message_gate_forward)
    # A later pass hands each looped layer its messages as an fp32 positional input, which one process keeps fp32. The
    # FSDP2 wrap's forward-input cast would round them to the run dtype at every looped layer, so it is left off.
    for name in ("SlidingLoopDecoderLayer", "FullLoopDecoderLayer"):
        setattr(getattr(inkling2_loop_modeling, f"Inkling2Loop{name}"), FP32_INTERLAYER_RESIDUAL_ATTR, True)
