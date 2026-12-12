"""Test native routing with and without the benchmark system instructions, before scoring any answers."""

import argparse
import json
from collections import Counter
from pathlib import Path

import model_loader as ml
import torch
from datasets import load_dataset
from peft import PeftModel

MODEL = "thinkingmachines/Inkling-2-Mini"
BASE = "fcd43a4241eb71e9f56f5f4d4bb125438cc613d9"
ADAPTER = "429ecda233d7dd970ea0c0d9fe5527dd848bf809"
GSM = "740312add88f781978c0658806c59bc2815b9866"


@torch.inference_mode()
def routes(model, tokenizer, questions, batch_size, system):
    """Score exactly the first two generated tokens, including the model header."""
    tokens = ["<|message_model|>", "<|content_text|>", "<|content_thinking|>"]
    header, direct, think = tokenizer.convert_tokens_to_ids(tokens)
    assert len({header, direct, think}) == 3
    prefix = [{"role": "system", "content": system}] if system else []
    predictions = {}
    for mode in ("none", "medium"):
        prompts = [
            ml.render_chat_prompt(tokenizer, prefix + [{"role": "user", "content": q}], reasoning_effort=mode)
            for q in questions
        ]
        pairs = []
        for start in range(0, len(prompts), batch_size):
            enc = tokenizer(
                prompts[start : start + batch_size], return_tensors="pt", padding=True, add_special_tokens=False
            ).to(model.device)
            ids = model.generate(
                input_ids=enc.input_ids,
                attention_mask=enc.attention_mask,
                max_new_tokens=2,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
            )
            pairs.extend(ids[:, enc.input_ids.shape[1] :].tolist())
        predictions[mode] = [
            "text" if p == [header, direct] else "think" if p == [header, think] else "other" for p in pairs
        ]
    return [f"{n}/{m}" for n, m in zip(predictions["none"], predictions["medium"], strict=True)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adapter")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--system", choices=["none", "benchmark", "neutral"], default="none")
    args = parser.parse_args()
    system = {
        "none": "",
        "benchmark": (
            "You are a careful mathematical problem solver. Solve the problem step by step and "
            "put your final numeric answer inside \\boxed{...}."
        ),
        "neutral": "You are a helpful assistant.",
    }[args.system]
    ds = load_dataset("openai/gsm8k", "main", revision=GSM, split="test")
    indices = list(range(700, 1212))
    questions = [ds[i]["question"] for i in indices]
    model, tokenizer, _ = ml.load_model_and_tokenizer(MODEL, revision=BASE)
    base = routes(model, tokenizer, questions, args.batch_size, system)
    if args.adapter:
        trained = PeftModel.from_pretrained(model, args.adapter)
    else:
        trained = PeftModel.from_pretrained(
            model, "ajinkyamulay/inkling2-mini-loop-gate-grpo", revision=ADAPTER, subfolder="attn_only_v6b"
        )
    attn = routes(trained.eval(), tokenizer, questions, args.batch_size, system)
    result = {
        "metric": "first two generated tokens, none/medium, " + (system or "no system message"),
        "model": MODEL,
        "revision": BASE,
        "adapter_revision": ADAPTER if not args.adapter else None,
        "dataset_revision": GSM,
        "gpu": torch.cuda.get_device_name(),
        "batch_size": args.batch_size,
        "base": Counter(base),
        "attention": Counter(attn),
        "rows": [[i, b, a] for i, b, a in zip(indices, base, attn, strict=True)],
    }
    args.out.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
