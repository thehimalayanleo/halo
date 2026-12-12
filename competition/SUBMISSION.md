# Can Inkling switch between direct answers and reasoning?

**Track** `ft-inkling` · **Model** `thinkingmachines/Inkling-2-Mini` · **Public fork branch** `work`

Team lead: @thehimalayanleo

## Method

The base model often spends its direct-answer budget reasoning. We trained rank-32 attention LoRA on 120 projections with Halo SFT. The 358 weighted examples contain 163 distinct prompts, of which 49 have answers in both modes. Use `attn_only_v6b` in `ajinkyamulay/inkling2-mini-loop-gate-grpo` at `429ecda2`. The root contains the loop-gate comparison.

## Results

We tested each prompt twice on a GB10 with greedy decoding. HumanEval+ 0 to 63 and GSM8K test 64 to 127 each contributed 64 tasks. A joint success required correct answers in both modes, no thinking at `none` within 512 tokens and nonempty thinking at `medium` within 1,024 tokens.

| Policy | Correct twice | Correct twice with requested modes |
|---|---:|---:|
| Native base | 62.50% | 0.00% |
| Base with direct prefix | 79.69% | 79.69% |
| Attention LoRA | 85.16% | 84.38% |

The adapter won 14 disagreements and lost eight against the prefix. The 4.69 point difference is inconclusive (95% interval −2.34 to +11.72, p = 0.286). Zeroing the larger adapter's 144 gate B matrices changed its score from 105/128 to 109/128 (p = 0.388).

## Limits

On 512 other GSM8K questions the H200 generated the requested opening tokens in both modes on 511 pairs with math instructions, 67 with generic instructions and 134 without a system message. This measures routing only. The three-seed H200 answer evaluation was interrupted. The GB10 result is a single run. A prompt audit found a 13-gram match at GSM8K 632, outside all panels.

## Reproduce and platforms used

```bash
PYTHONPATH=. python projects/inkling-anti-hack/eval/paired_two_mode_eval.py --model thinkingmachines/Inkling-2-Mini --adapter-repo ajinkyamulay/inkling2-mini-loop-gate-grpo --adapter-revision 429ecda233d7dd970ea0c0d9fe5527dd848bf809 --attn-only-subfolder attn_only_v6b --seed 42 --n-code 64 --n-math 64 --math-offset 64 --batch-size 32 --max-prefill-tokens 14000 --out /tmp/paired_two_mode.json
```

We used MBPP, Open-R1, GSM8K and MATH training problems. Modal supported rollouts, LiveCodeBench and earlier diagnostics. NVIDIA Brev hosted the routing and scorer checks. [Recorded results](../projects/inkling-anti-hack/results/).

## Acknowledgment

- Rules read and accepted by: @thehimalayanleo, 2026-12-01
