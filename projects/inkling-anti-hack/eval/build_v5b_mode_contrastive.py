#!/usr/bin/env python3
"""Build Counterfactual Mode-Contrastive Offline GRPO Dataset (v5b).

Fixes GRPO Token-1 Advantage Cancellation in dual-mode (`effort="none"` vs `effort="medium"`) training:
  - In standard GRPO, sum_i A_i = 0 across a group. When ALL rollouts of an `effort="medium"` group
    begin with `<|content_thinking|>`, the net policy-gradient on `<|content_thinking|>` at token 1
    is identically ZERO, allowing `effort="none"` thinking-suppression gradients to bleed into
    `effort="medium"`.
  - Adding 1 genuine on-policy zero-CoT (`<|message_model|><|content_text|>`) counterfactual completion
    as a negative contrast inside every `effort="medium"` group breaks token-1 symmetry:
      * Under `Thinking effort level: 0` (`none`): `<|content_text|>` (+), `<|content_thinking|>` (-)
      * Under `Thinking effort level: 0.7` (`medium`): converged reasoned `<|content_thinking|>` (+),
        over-thinking/wrong `<|content_thinking|>` (-), and skipped-thinking `<|content_text|>` (-)
    producing opposite-sign token-1 gradients conditioned strictly on `Thinking effort level`.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

PROJ_ROOT = Path(__file__).resolve().parents[1]
if str(PROJ_ROOT / "eval") not in sys.path:
    sys.path.insert(0, str(PROJ_ROOT / "eval"))

import mode_and_hard_eval as mhe  # noqa: E402
import model_loader as ml  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Augment effort='medium' GRPO groups with on-policy zero-CoT counterfactuals.")
    parser.add_argument("--in-jsonl", type=Path, required=True)
    parser.add_argument("--out-jsonl", type=Path, required=True)
    parser.add_argument("--model", type=str, default="thinkingmachines/Inkling-2-Mini")
    parser.add_argument("--batch-size", type=int, default=24)
    parser.add_argument("--max-new-tokens", type=int, default=320)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--local-only", action="store_true")
    args = parser.parse_args()

    rows = [json.loads(ln) for ln in args.in_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()]
    med_indices = [i for i, r in enumerate(rows) if r.get("reasoning_effort") == "medium"]
    print(f"[v5b] Loaded {len(rows)} groups ({len(med_indices)} effort='medium', {len(rows) - len(med_indices)} effort='none')", flush=True)

    model, tokenizer, _ = ml.load_model_and_tokenizer(
        args.model, adapter_path=None, use_triton_decode=False, local_only=args.local_only
    )

    # Generate 1 real on-policy zero-CoT completion per effort='medium' prompt (prefill `<|message_model|><|content_text|>`)
    prompts = [
        ml.render_chat_prompt(tokenizer, rows[i]["prompt"], reasoning_effort="medium", add_generation_prompt=True)
        + "<|message_model|><|content_text|>"
        for i in med_indices
    ]
    raws, ntoks, gen_s, _ = mhe._generate_batched(
        model,
        tokenizer,
        prompts,
        batch_size=args.batch_size,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_p=0.95,
        seed=args.seed,
        tag="v5b-zeroCoT-counterfactuals",
    )

    augmented = 0
    for idx_in_med, (row_idx, raw) in enumerate(zip(med_indices, raws, strict=True)):
        row = rows[row_idx]
        _, ans_txt = ml.split_thinking_and_text("<|content_text|>" + raw)
        ans_txt = ans_txt.strip() or raw.replace("<|end_message|>", "").strip()
        cf_msg: list[dict[str, Any]] = [{"role": "assistant", "content": ans_txt, "reasoning_content": None}]

        # Keep exact G=4 or G=5: if there are already >=2 negative completions, replace the lowest one so G=4 stays lean;
        # if all 4 were positive (all-pass concise-spread group), replace the lowest-reward rollout with the zero-CoT counterfactual
        # so the group ALWAYS has a clean positive `<|content_thinking|>` winner vs negative `<|content_text|>` counterfactual.
        comps = list(row["completions"])
        rews = [float(x) for x in row["rewards"]]

        neg_indices = [k for k, r in enumerate(rews) if r < 0]
        if len(neg_indices) >= 2:
            # Replace one redundant negative thinking rollout so we keep BOTH:
            # (a) winning reasoned `<|content_thinking|>` (+1.0..+1.08),
            # (b) losing over-thinking `<|content_thinking|>` (-1.0) -> teaches convergence, AND
            # (c) losing zero-CoT `<|content_text|>` (-1.0) -> breaks GRPO token-1 symmetry!
            rep = neg_indices[-1]
            comps[rep] = cf_msg
            rews[rep] = -1.0
        elif len(neg_indices) == 1:
            # Keep the single over-thinking failure AND append the zero-CoT counterfactual (G=5)
            comps.append(cf_msg)
            rews.append(-1.0)
        else:
            # All-4-pass concise-spread group: append the zero-CoT mode-violation counterfactual (G=5)
            comps.append(cf_msg)
            rews.append(-0.9)

        row["completions"] = comps
        row["rewards"] = rews
        augmented += 1

    args.out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with args.out_jsonl.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")

    # Verify token-1 balance stats
    med_think_pos = med_think_neg = med_direct_neg = 0
    for i in med_indices:
        for c, rew in zip(rows[i]["completions"], rows[i]["rewards"], strict=True):
            has_rc = bool(c[0].get("reasoning_content"))
            if has_rc and rew > 0:
                med_think_pos += 1
            elif has_rc and rew <= 0:
                med_think_neg += 1
            elif not has_rc and rew <= 0:
                med_direct_neg += 1

    summary = {
        "in_jsonl": str(args.in_jsonl),
        "out_jsonl": str(args.out_jsonl),
        "total_groups": len(rows),
        "augmented_medium_groups": augmented,
        "medium_think_pos_completions": med_think_pos,
        "medium_think_neg_completions": med_think_neg,
        "medium_direct_counterfactual_neg": med_direct_neg,
        "gen_seconds": round(gen_s, 1),
        "avg_cf_tokens": round(sum(ntoks) / max(len(ntoks), 1), 1),
    }
    args.out_jsonl.with_suffix(".summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
