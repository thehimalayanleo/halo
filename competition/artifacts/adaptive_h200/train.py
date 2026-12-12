"""Train a fresh Inkling attention adapter on 26 fixed windows, choosing the weight layout before load."""

import argparse
import json
import runpy
import sys
import time
from pathlib import Path

import resident
import torch
from peft import get_peft_model_state_dict, set_peft_model_state_dict
from safetensors.torch import load_file, save_file

packed = Path("/workspace/competition/artifacts/frozen_replay")
GiB = 1 << 30


def fit():
    model, params, _ = resident.build()
    data = torch.tensor(json.loads(Path("long.json").read_text()), device="cuda")
    opt = torch.optim.AdamW(params, lr=1e-4, weight_decay=0, fused=True)

    def call(item):
        x, mask = item.unsqueeze(0).unbind(1)
        return model(input_ids=x, labels=x.masked_fill(~mask.bool(), -100), use_cache=False, skip_logits=True)

    @torch.no_grad()
    def test():
        model.eval()
        rows = []
        for item in data[26:34]:
            result = call(item)
            rows.append([result.loss.item(), result.token_accuracy.item(), int(item[1, 1:].sum())])
        model.train()
        return rows

    before = test()
    steps = []
    for item in data[:26]:
        opt.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        out = call(item)
        out.loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        torch.cuda.synchronize()
        ms = 1000 * (time.perf_counter() - start)
        assert norm.isfinite() and norm > 0
        steps.append(
            {
                "ms": ms,
                "peak_GiB": torch.cuda.max_memory_allocated() / GiB,
                "loss": out.loss.item(),
                "acc": out.token_accuracy.item(),
                "norm": norm.item(),
            }
        )
    after = test()
    save_file(
        {k: v.cpu().contiguous() for k, v in get_peft_model_state_dict(model).items()}, "adapter_model.safetensors"
    )
    model.peft_config["default"].save_pretrained(".")
    with torch.no_grad():
        for p in params:
            p.zero_()
    set_peft_model_state_dict(model, load_file("adapter_model.safetensors"))
    restored = test()
    assert len(restored) == 8 and restored == after
    Path("train.json").write_text(json.dumps(steps, indent=2))
    Path("roundtrip.json").write_text(
        json.dumps({"before": before, "after": after, "restored": restored, "learning_steps": 26}, indent=2)
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--cap-gib", type=int)
    cap = parser.parse_args().cap_gib
    free, total = torch.cuda.mem_get_info()
    if cap is not None:
        torch.cuda.set_per_process_memory_fraction(min(1.0, cap * GiB / total))
    available = min(free, total * torch.cuda.memory.get_per_process_memory_fraction())
    if available < 29 * GiB:
        raise SystemExit("Insufficient room for the tested 1,024-token packed recipe")
    mode = "packed" if available < 64 * GiB else "resident"
    print(mode, available / GiB, flush=True)  # noqa: T201
    Path("layout.json").write_text(json.dumps({"mode": mode, "available_GiB": available / GiB, "cap_GiB": cap}))
    if mode == "packed":
        sys.path.insert(0, str(packed))
        sys.argv = ["full.py", "--train"]
        runpy.run_path(str(packed / "full.py"), run_name="__main__")
    else:
        fit()
