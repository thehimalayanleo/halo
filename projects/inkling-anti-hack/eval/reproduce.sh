#!/usr/bin/env bash
# From the Halo root, in the Hopper image with access to the pinned adapter.
set -euo pipefail
export PYTHONPATH=".:${PYTHONPATH:-}"
dir=projects/inkling-anti-hack/eval
out=${1:-/tmp/halo-paired}
mkdir -p "$out"
for seed in 42 43 44; do
    python "$dir/paired_two_mode_eval.py" \
        --policies base,base_prefill_policy,attn_only_v6b --seed "$seed" --temperature 0.2 \
        --code-offset 64 --n-code 64 --math-offset 128 --n-math 64 --batch-size 128 \
        --max-prefill-tokens 64000 --longer-budget-tokens 0 --out "$out/paired_$seed.json"
done
python "$dir/summarize_paired.py" "$out"/paired_{42,43,44}.json --out "$out/summary.json"
python "$dir/effort_ablation.py" "$out"/paired_{42,43,44}.json --out "$out/effort_ablation.json"
