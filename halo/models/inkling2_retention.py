"""Single-device Inkling loop training with a measured checkpoint budget and optional decoder graph."""

from __future__ import annotations

import logging
from bisect import bisect_right
from collections.abc import Callable
from contextlib import contextmanager
from functools import partial
from itertools import combinations
from statistics import median
from typing import NamedTuple

import torch
from transformers.modeling_outputs import MoeModelOutputWithPast

from halo.env import env_flag
from halo.kernels.inkling2_lora import InklingLoRA
from halo.runtime.ranks import get_global_world_size

logger = logging.getLogger(__name__)
_ENABLED = env_flag("HALO_INKLING2_RETENTION", False)
_LORA = env_flag("HALO_INKLING2_LORA", False)
_MESSAGES = env_flag("HALO_INKLING2_MESSAGE_REPLAY", False)
_GRAPH = env_flag("HALO_INKLING2_GRAPH", False)


def choose_calls(cost, benefit, budget):
    """Start at time per byte, then exchange up to two invocations on either side."""
    chosen = set()
    order = sorted((i for i, t in enumerate(benefit) if t > 0), key=lambda i: benefit[i] / cost[i], reverse=True)
    for i in order:
        if cost[i] <= budget:
            chosen.add(i)
            budget -= cost[i]

    def groups(pool):
        for size in (0, 1, 2):
            for ids in combinations(sorted(pool), size):
                yield sum(cost[i] for i in ids), sum(benefit[i] for i in ids), ids

    while True:
        # A prefix maximum answers every add query for a given number of freed bytes.
        sizes, best = [], []
        for size, value, add in sorted(groups(set(order) - chosen)):
            if not best or value > best[-1][0]:
                sizes.append(size)
                best.append((value, add))
        move = None
        for size, penalty, drop in groups(chosen):
            idx = bisect_right(sizes, budget + size) - 1
            value, add = best[idx]
            if value > penalty and (move is None or value - penalty > move[0]):
                move = (value - penalty, drop, add, size - sizes[idx])
        if move is None:
            return chosen
        _, drop, add, refund = move
        chosen.difference_update(drop)
        chosen.update(add)
        budget += refund


def _projection(module, original, x, *args, **kwargs):
    """Only plain PEFT linear layers without dropout, variants, biases, or child hooks."""
    if (
        args
        or kwargs
        or not x.is_cuda
        or not x.is_contiguous()
        or x.dtype != torch.bfloat16
        or not module.training
        or module.disable_adapters
        or module.merged
        or len(module.active_adapters) != 1
        or not module.cast_input_dtype_enabled
    ):
        return original(x, *args, **kwargs)
    name = module.active_adapters[0]
    if (
        name not in module.lora_A
        or name in module.lora_variant
        or type(module.lora_dropout[name]) is not torch.nn.Identity
    ):
        return original(x)
    base, left, right = module.base_layer, module.lora_A[name], module.lora_B[name]
    if any(
        type(m) is not torch.nn.Linear
        or m.bias is not None
        or m._forward_hooks
        or m._forward_pre_hooks
        or m._backward_hooks
        for m in (base, left, right)
    ):
        return original(x)
    w, a, b = base.weight, left.weight, right.weight
    n, h = w.shape
    if (
        w.requires_grad
        or w.dtype != x.dtype
        or a.dtype not in (torch.float32, torch.bfloat16)
        or b.dtype != a.dtype
        or (torch.is_autocast_enabled("cuda") and not (a.dtype == torch.get_autocast_dtype("cuda") == x.dtype))
        or a.shape != (16, h)
        or b.shape != (n, 16)
        or not a.is_contiguous()
        or not b.is_contiguous()
        or h % 128
        or n % 128
        or x.shape[-1] != h
        or not x.numel()
        or x.numel() // h % 64
        or module.scaling[name] != 2.0
    ):
        return original(x)
    return InklingLoRA.apply(x, w, a, b, 2.0)


class _Message(NamedTuple):
    project: Callable
    blocks: torch.Tensor
    hidden: torch.Tensor
    index: int


def _defer_messages(module):
    if (
        not _MESSAGES
        or module is None
        or "forward" in vars(module)
        or module._forward_hooks
        or module._forward_pre_hooks
        or module._backward_hooks
        or any(p.requires_grad for p in module.parameters())
    ):
        return False
    module.forward = partial(_Message, module.forward)
    return True


def _expanded(fn, args):
    """Only the two shared source tensors cross the checkpoint boundary."""
    project, blocks, hidden, index = args[2]

    def call(state, history, previous_blocks, previous_hidden):
        return fn(state, history, project(previous_blocks, previous_hidden, index))

    return call, (args[0], args[1], blocks, hidden)


@contextmanager
def _schedule(layers, run, messages=None):
    originals = []
    wrapped = []
    if _defer_messages(messages):
        wrapped.append(messages)
    try:
        for layer in layers:
            if _LORA and hasattr(layer, "self_attn"):
                attn = layer.self_attn
                for attr in ("q_proj", "k_proj", "v_proj", "o_proj", "relative_position_bias"):
                    m = getattr(getattr(attn, attr, None), "linear", None)
                    if (
                        type(m).__module__ == "peft.tuners.lora.layer"
                        and type(m).__name__ == "Linear"
                        and "forward" not in vars(m)
                        and hasattr(m, "cast_input_dtype_enabled")
                    ):
                        wrapped.append(m)
                        m.forward = partial(_projection, m, m.forward)
            inner = layer._gradient_checkpointing_func
            originals.append((layer, inner))

            def invoke(fn, *args, layer=layer, inner=inner):
                if len(args) == 3 and isinstance(args[2], _Message):
                    fn, args = _expanded(fn, args)
                return run(layer, inner, fn, args)

            layer._gradient_checkpointing_func = invoke
        yield
    finally:
        for m in wrapped:
            del m.forward
        for layer, inner in originals:
            layer._gradient_checkpointing_func = inner


def _retention_cost(resident, replay, direct, room):
    """Credit only replay storage already charged to the measured checkpoint baseline."""
    if resident is None:
        return room + 1
    if direct or replay >= resident:
        return resident
    return resident - replay


class _Plan:
    def __init__(self, key):
        self.key = key
        self.direct = None
        self.steps = 0
        self.graph = None
        self.busy = False

    def measure(self, body, layers, inputs):
        x = inputs["input_ids"]
        tokens = x.numel()
        device = x.device
        limit = torch.cuda.get_device_properties(device).total_memory * torch.cuda.get_per_process_memory_fraction(
            device
        )
        limit = min(limit, torch.cuda.mem_get_info(device)[0] + torch.cuda.memory_reserved(device))
        samples = []
        replay_bytes = {}
        sizes = {}
        used = 0

        def profile(layer, inner, fn, args):
            nonlocal used
            kind = (layer.attention_type, layer.is_block_boundary, len(args))
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            before = torch.cuda.memory_allocated(device)
            direct = kind not in sizes and before + (tokens << 21) + (12 << 30) < limit
            start.record()
            out = fn(*args) if direct else _recompute(layer, inner, fn, args)
            end.record()
            delta = max(1, torch.cuda.memory_allocated(device) - before)
            if direct:
                sizes[kind] = delta
                used += delta
            elif _MESSAGES:
                # The checkpoint input and replay buffers already occupy the measured baseline.
                replay_bytes[kind] = min(delta, replay_bytes.get(kind, delta))
            samples.append((kind, start, end, direct))
            return out

        with _schedule(layers, profile, getattr(body.language_model, "message_input", None)):
            out = body(**inputs)
        samples[-1][2].synchronize()
        # The remaining live storage includes checkpoint inputs, block histories and loop messages.
        reserve = (6 << 30) + tokens * (256 << 10)
        room = max(0, int(limit) - torch.cuda.memory_allocated(device) + used - reserve)
        costs = [_retention_cost(sizes.get(k), replay_bytes.get(k, 0), direct, room) for k, _, _, direct in samples]
        times = [a.elapsed_time(b) for _, a, b, _ in samples]
        # Suppress compilation outliers and keep a separate cost for each loop pass.
        ceiling = 2 * median(times)
        self.direct = choose_calls(costs, [min(t, ceiling) for t in times], room)
        self.count = len(samples)
        logger.info("Inkling retained %d/%d calls within %.2f GiB", len(self.direct), self.count, room / 2**30)
        return out

    def run(self, body, layers, inputs):
        self.steps += 1
        if self.direct is None:
            return self.measure(body, layers, inputs)
        cursor = 0

        def invoke(layer, inner, fn, args):
            nonlocal cursor
            direct = cursor in self.direct
            cursor += 1
            return fn(*args) if direct else _recompute(layer, inner, fn, args)

        with _schedule(layers, invoke, getattr(body.language_model, "message_input", None)):
            out = body(**inputs)
        if cursor != self.count:
            raise RuntimeError("Inkling loop invocation count changed during checkpoint planning")
        return out


def _recompute(layer, inner, fn, args):
    mlp = layer.mlp
    mlp._recompute_experts = True
    try:
        return inner(fn, *args)
    finally:
        del mlp._recompute_experts


def training_body(body, inputs):
    """Apply the planner only to single-rank, text-only checkpointed attention LoRA."""
    ids = inputs.get("input_ids")
    text = getattr(body, "language_model", None)
    if (
        not _ENABLED
        or not body.training
        or not torch.is_grad_enabled()
        or text is None
        or ids is None
        or not ids.is_cuda
        or ids.ndim != 2
        or ids.numel() > 24576
        or inputs.get("cache") is not None
        or inputs.get("pixel_values") is not None
        or get_global_world_size() != 1
        or torch.cuda.is_current_stream_capturing()
        or not getattr(text.config, "loop_num_passes", None)
    ):
        return body(**inputs)
    layers = text.layers
    if not all(
        layer.gradient_checkpointing
        and getattr(layer.mlp, "_use_grouped_mm", False)
        and not layer.mlp.has_expert_lora
        and layer.mlp._lowp is None
        for layer in layers
    ):
        return body(**inputs)
    key = (ids.shape, ids.device, ids.dtype, torch.is_autocast_enabled("cuda"))
    plan = getattr(body, "_inkling_plan", None)
    if plan is None or plan.key != key:
        body._inkling_plan = plan = _Plan(key)
        logger.info("Inkling planning %s on %s with %s", tuple(ids.shape), ids.device, sorted(inputs))
    if _GRAPH and plan.steps >= 2 and len(plan.direct) == plan.count:
        result = _graphed(plan, body, inputs)
        if result is not None:
            return result
    if plan.graph is not None:
        # A masked or otherwise ineligible batch must not build a second resident tape
        # alongside the full graph pool. Release it before returning to ordinary execution.
        if plan.busy:
            with _schedule(layers, _recompute):
                return body(**inputs)
        del body._inkling_plan
        plan.graph = None
        return body(**inputs)
    return plan.run(body, layers, inputs)


def _graphed(plan, body, inputs):
    """Replay only an unpadded text body, passing fresh token and document tensors each time."""
    ids = inputs["input_ids"]
    pos = inputs.get("position_ids")
    mask = inputs.get("attention_mask")
    if (
        plan.busy
        or ids.shape[0] != 1
        or (_MESSAGES and ids.shape[1] > 4096)
        or inputs.get("use_cache")
        or any(
            v is not None and v is not False
            for k, v in inputs.items()
            if k not in {"input_ids", "position_ids", "attention_mask", "return_dict"}
        )
        or (mask is not None and (not torch.is_tensor(mask) or mask.shape != ids.shape or not bool(mask.all())))
        or body.language_model.config._attn_implementation != "inkling2_relative_flex"
    ):
        return None
    if pos is None:
        pos = torch.arange(ids.shape[1], device=ids.device).unsqueeze(0)
    if pos.shape != ids.shape or pos.device != ids.device or pos.dtype != torch.long:
        return None
    params = tuple(p for p in body.parameters() if p.requires_grad)
    if not params:
        return None
    if plan.graph is None:
        if any("lora_" not in name for name, p in body.named_parameters() if p.requires_grad):
            return None
        layers = body.language_model.layers

        def decoder(token_ids, positions, *weights):
            # Keep the warm-up tensor’s cached boundary metadata out of the graph.
            positions = positions.clone()
            masks = {"full_attention": None, "sliding_attention": None, "linear_attention": None}
            return body(
                input_ids=token_ids, position_ids=positions, attention_mask=masks, use_cache=False
            ).last_hidden_state

        # Disable the autocast weight cache for both graph construction and its warm-up.
        with (
            _schedule(layers, lambda layer, inner, fn, args: fn(*args)),
            torch.autocast("cuda", enabled=torch.is_autocast_enabled("cuda"), cache_enabled=False),
        ):
            plan.graph = torch.cuda.make_graphed_callables(
                decoder, (ids.clone(), pos.clone(), *params), num_warmup_iters=1
            )
        plan.params = tuple(p.data_ptr() for p in params)
        logger.info("Inkling captured %d decoder calls for %s", plan.count, tuple(ids.shape))
    if plan.params != tuple(p.data_ptr() for p in params):
        return None

    def release(grad):
        plan.busy = False
        return grad

    hidden = plan.graph(ids, pos, *params).clone()
    plan.busy = True
    hidden.register_hook(release)
    return MoeModelOutputWithPast(last_hidden_state=hidden)
