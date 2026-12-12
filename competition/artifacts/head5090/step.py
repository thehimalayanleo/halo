"""Pair full AdamW updates on a reduced Inkling Loop model with the full vocab."""

import json
import statistics
import time
from pathlib import Path

import old
import torch
from peft import LoraConfig, get_peft_model

from halo.models.families import inkling2 as mod
from tests.common.tiny_models import TINY_MOE_FAMILIES, tiny_family_model


def main():
    torch.manual_seed(72)
    vocab = 200058
    model = tiny_family_model(TINY_MOE_FAMILIES["inkling2_loop_text"], overrides={"vocab_size": vocab})
    model.to(device="cuda", dtype=torch.bfloat16).train()
    targets = r".*self_attn\.(q_proj|k_proj|v_proj|relative_position_bias|o_proj)\.linear"
    model = get_peft_model(model, LoraConfig(r=16, lora_alpha=32, target_modules=targets))
    assert not model.lm_head.weight.requires_grad
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=1e-4, weight_decay=0.0, fused=True)
    heads = [old._ChunkedSoftcapLinearCE, mod._ChunkedSoftcapLinearCE]
    calls = []
    orig = mod._frozen_head_ce

    def observe(x, w, *args):
        calls.append([*x.shape, w.shape[0]])
        return orig(x, w, *args)

    mod._frozen_head_ce = observe

    def update(j, ids, labels):
        mod._ChunkedSoftcapLinearCE = heads[j]
        opt.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        out = model(input_ids=ids, labels=labels, use_cache=False)
        out.loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        torch.cuda.synchronize()
        ms = 1000 * (time.perf_counter() - start)
        peak = torch.cuda.max_memory_allocated() / 1e6
        assert out.logits is None
        grad = torch.cat([p.grad.flatten().float() for p in params])
        assert grad.norm() > 0
        return {
            "ms": ms,
            "peak_MB": peak,
            "loss": float(out.loss.detach()),
            "acc": float(out.token_accuracy),
        }, grad

    result = {}
    for bs, fraction in [(4, 0.5), (8, 0.5), (8, 0.9), (8, 1.0)]:
        n = bs * 512
        key = f"{n}/{fraction}"
        rows = []
        for i in range(-2, 8):
            ids = torch.randint(3, vocab, (bs, 512), device="cuda")
            labels = ids.clone()
            labels[:, : round(512 * (1 - fraction))] = -100
            saved = [(p, p.detach().clone()) for p in params]
            saved.extend((t, t.clone()) for st in opt.state.values() for t in st.values())
            rng = torch.cuda.get_rng_state()
            both = {}
            for k, j in enumerate([i % 2, 1 - i % 2]):
                if k:
                    with torch.no_grad():
                        for p, v in saved:
                            p.copy_(v)
                    if i == -2 and not rows and not result:
                        opt.state.clear()
                    torch.cuda.set_rng_state(rng)
                both[j] = update(j, ids, labels)
            (a, g), (b, h) = both[0], both[1]
            err = float((g - h).norm() / g.norm())
            assert calls[-1] == [n, 128, vocab], calls
            assert abs(a["loss"] - b["loss"]) < 0.001 and err < 0.03 and a["acc"] == b["acc"], (a, b, err)
            if i >= 0:
                rows.append({"old": a, "new": b, "grad_rel": err})

        def med(j, k, rows=rows):
            return statistics.median(r[j][k] for r in rows)

        ratio = med("old", "ms") / med("new", "ms")
        result[key] = {"factor": ratio, "rows": rows, "valid": int((labels[:, 1:] != -100).sum())}
        Path("step.json").write_text(json.dumps(result, indent=2))
    assert len(calls) == 40


if __name__ == "__main__":
    main()
