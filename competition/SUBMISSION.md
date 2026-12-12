# Can Inkling switch between direct answers and reasoning?

**Track** `ft-inkling` · **Model** `thinkingmachines/Inkling-2-Mini` · **Public fork branch** `work`

Team lead: @thehimalayanleo

## Method

The base model often spends its direct-answer budget reasoning. We trained rank-32 attention LoRA on 120 projections with Halo SFT. The 358 weighted examples contain 163 distinct prompts, of which 49 have answers in both modes. Use `attn_only_v6b` in `ajinkyamulay/inkling2-mini-loop-gate-grpo` at `429ecda2`. The root contains the loop-gate comparison.

## Results

We ran the same 128 prompts on H200 hardware for seeds 42, 43 and 44 at temperature 0.2. HumanEval+ 64 to 127 and GSM8K 128 to 191 contributed equally. Joint success required both answers correct, no thinking at `none` within 512 tokens and nonempty thinking at `medium` within 1,024 tokens.

| Policy | Joint successes per seed | Both correct | Joint |
|---|---:|---:|---:|
| Base | 0, 0, 0 | 54.17% | 0.00% |
| Base with direct prefix | 90, 93, 96 | 72.66% | 72.66% |
| Attention LoRA | 101, 97, 97 | 76.82% | 76.82% |

Against the direct prefix the adapter changed joint success by +4.17 percentage points (95% interval +0.52 to +8.07, paired p = 0.0469). This interval applies to this prompt panel and decoding protocol. We kept each task's seeds together in the bootstrap and paired test. The prefix forces direct text and reuses base reasoning outputs.

## Limits

On 512 separate GSM8K prompts, H200 paired routing succeeded on 511 with math instructions, 67 with generic instructions and 134 without a system message. This measures only the opening tokens. We sampled one trained checkpoint. The prompt audit found a 13-gram match at GSM8K 632 outside all panels.

## Reproduce and platforms used

```bash
bash projects/inkling-anti-hack/eval/reproduce.sh /tmp/halo-paired
```

We used MBPP, Open-R1, GSM8K and MATH training problems. Modal supported rollouts, LiveCodeBench and earlier diagnostics. Brev hosted the routing checks. Modal ran [seed 42](../projects/inkling-anti-hack/results/modal_h200/paired_42.json). Brev ran seeds 43 and 44. Each run used one H200 with Halo hopper-1.3.0. [Paired results](../projects/inkling-anti-hack/results/paired_h200/summary.json).

## Acknowledgment

- Rules read and accepted by: @thehimalayanleo, 2026-12-01
