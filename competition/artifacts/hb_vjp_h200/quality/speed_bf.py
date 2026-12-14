"""Matched resident-weight LoRA updates. The comparison toggles only checkpoint retention."""

import json
import statistics
import time
import sys
import logging
from halo.models import inkling2_retention as hb
from pathlib import Path

import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoConfig, AutoTokenizer
from transformers import Inkling2LoopForConditionalGeneration

from halo.distributed.expert_parallel.moe_layer import frozen_replay as fr
from halo.distributed.expert_parallel.moe_layer.layer import named_ep_layers
from halo.distributed.expert_parallel.parallelize import apply_ep_layers
from halo.models.attention.inkling2_relative_flex import register_inkling2_relative_flex
from halo.models.families.inkling2 import apply_inkling2_patches
from halo.models.gradient_checkpointing import enable_scoped_gradient_checkpointing
from tests.common.parallelism import single_process_ep_config

BASE = "thinkingmachines/Inkling-2-Mini"
REV = "fcd43a4241eb71e9f56f5f4d4bb125438cc613d9"


def make_data():
    tok = AutoTokenizer.from_pretrained(BASE, revision=REV, local_files_only=True)
    ids, mask, pos = [], [], []
    for row in json.loads(Path("/probes/chat.json").read_text())["rows"]:
        r = tok.apply_chat_template(
            row["row"]["messages"],
            tokenize=True,
            return_dict=True,
            return_assistant_tokens_mask=True,
        )
        ids.extend(r["input_ids"])
        mask.extend(r["assistant_masks"])
        pos.extend(range(len(r["input_ids"])))
    assert len(ids) > 100000 and sum(mask) > 50000
    print("tokens", len(ids), sum(mask))  # noqa: T201
    starts = [i for i, v in enumerate(pos) if v == 0] + [len(ids)]
    docs = sorted(
        [(a, b) for a, b in zip(starts[:-1], starts[1:], strict=True) if sum(mask[a + 1 : a + 1024]) >= 128],
        key=lambda ab: ab[0] - ab[1],
    )
    return torch.tensor([ids, mask, pos], device="cuda"), docs, tok.convert_tokens_to_ids("<|endoftext|>")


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
    assert not any(info[k] for k in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")), str(info)[
        :430
    ]
    apply_ep_layers(
        model,
        single_process_ep_config(use_grouped_gemm=True, experts_fsdp_managed=False),
    )
    layers = [m for _, m in named_ep_layers(model)]
    targets = r".*language_model\.layers\.\d+\.self_attn\.(q_proj|k_proj|v_proj|relative_position_bias|o_proj)\.linear"
    model = get_peft_model(model, LoraConfig(r=16, lora_alpha=32, target_modules=targets)).train()
    enable_scoped_gradient_checkpointing(model, gradient_checkpointing_kwargs={"use_reentrant": True})
    model.enable_input_require_grads()
    with torch.no_grad():
        for p in model.parameters():
            if p.requires_grad: p.data=p.data.bfloat16()
    params = [p for p in model.parameters() if p.requires_grad]
    assert len(layers) == 24 and sum(p.numel() for p in params) == 7716864
    assert all(not p.requires_grad for m in layers for p in m.parameters())
    print("loaded", len(layers), torch.cuda.memory_allocated() / 2**30)  # noqa: T201
    return model, params, layers


def main():
    logging.basicConfig(level=logging.INFO)
    hb.logger.setLevel(logging.INFO)
    data, docs, pad = make_data()
    model, params, layers = build()
    opt = torch.optim.AdamW(params, lr=1e-4, weight_decay=0.0, fused=True)
    enabled = fr.FrozenExpertReplayMixin.forward
    room = fr._has_headroom
    kept = []

    def counted(m, x):
        ok = room(m, x)
        kept.append(bool(ok))
        return ok

    fr._has_headroom = counted

    def step(on, x, y, pos):
        hb._ENABLED = bool(on)
        hb._GRAPH = bool(on)
        if on and not hasattr(model.base_model.model.model, "_inkling_plan"):
            print("kwargs test", type(model.base_model.model.model), flush=True)
        kept.clear()
        opt.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        t = time.perf_counter()
        out = model(input_ids=x, labels=y, position_ids=pos, use_cache=False)
        out.loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        torch.cuda.synchronize()
        ms = 1000 * (time.perf_counter() - t)
        peak = torch.cuda.max_memory_allocated() / 2**30
        assert out.logits is None and norm.isfinite() and norm > 0 and (on or len(kept) == 48), (
            norm,
            len(kept),
        )
        return (
            {
                "ms": ms,
                "loss": out.loss.item(),
                "acc": out.token_accuracy.item(),
                "peak": peak,
                "norm": norm.item(),
                "retained": sum(kept),
                "direct": len(model.base_model.model.model._inkling_plan.direct) if on else 0,
                "graph": on and model.base_model.model.model._inkling_plan.graph is not None,
            },
            torch.cat([p.grad.detach().flatten().float() for p in params]),
            torch.cat([p.detach().flatten().float() for p in params]),
        )

    results = {}
    for n, bs in [tuple(map(int, x.split("x"))) for x in sys.argv[1:]] or [
        (1024, 1),
        (8192, 1),
        (2048, 1),
        (4096, 1),
        (16384, 1),
        (4096, 5),
        (1024, 16),
        (2048, 8),
        (8192, 2),
        (32768, 1),
    ]:
        key = f"{n}x{bs}"
        rows = []
        body = model.base_model.model.model
        if hasattr(body, "_inkling_plan"):
            del body._inkling_plan
        import gc
        gc.collect()
        torch.cuda.empty_cache()
        for i in range(-4, 5):
            if bs > 1:
                start = i + 4
                x = torch.full((bs, n), pad, device="cuda", dtype=torch.long)
                m = torch.zeros_like(x)
                pos = torch.arange(n, device="cuda").expand(bs, -1).contiguous()
                for j, (a, b) in enumerate(docs[start : start + bs]):
                    length = min(n, b - a)
                    x[j, :length], m[j, :length] = data[:2, a : a + length]
                assert (m[:, 1:].sum(1) >= 128).all()
            else:
                start = (i + 4) * 4096
                while True:
                    assert start + n * bs <= data.shape[-1]
                    window = data[:, start : start + n * bs].reshape(3, bs, n)
                    if int(((window[1, :, 1:] > 0) & (window[2, :, 1:] > 0)).sum()) >= 128:
                        break
                    start += 512
                x, m, pos = data[:, start : start + n * bs].contiguous().reshape(3, bs, n)
                pos = pos.clone()
                for row in pos:
                    resets = (row == 0).nonzero().flatten()
                    stop = int(resets[0]) if resets.numel() else n
                    if stop:
                        row[:stop] -= row[0].clone()
            y = x.masked_fill((m == 0) | (pos == 0), -100)

            a,g,v=step(True,x,y,pos)
            print(key,i,round(a["ms"],2),round(a["peak"],2),a["direct"],a["graph"],round(a['loss'],5),flush=True)
            if i>=0:
                rows.append(a)
                results[key]=rows
                Path("/results/"+__import__("os").environ['LABEL']+".json").write_text(json.dumps(results,indent=2))
            del g,v
        print("MEASURE",key,statistics.median(r['ms'] for r in rows),flush=True)
if __name__=="__main__": main()
