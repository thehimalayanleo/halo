"""Turn 100 public UltraChat conversations into deterministic reduced test batches."""

import hashlib
import json
from pathlib import Path

from transformers import PreTrainedTokenizerFast

tok = PreTrainedTokenizerFast(
    tokenizer_file="tokenizer.json",
    chat_template=Path("chat_template.jinja").read_text(),
)
data = []
total = supervised = 0
for row in json.loads(Path("chat.json").read_text())["rows"]:
    encoded = tok.apply_chat_template(
        row["row"]["messages"],
        tokenize=True,
        return_dict=True,
        return_assistant_tokens_mask=True,
    )
    ids = encoded["input_ids"]
    mask = encoded["assistant_masks"]
    total += len(ids)
    supervised += sum(mask)
    assert max(ids) < 200058
    for i in range(0, len(ids) - 511, 512):
        if sum(mask[i + 1 : i + 512]) > 0:
            data.append([ids[i : i + 512], mask[i : i + 512]])
assert len(data) >= 100
raw = json.dumps(data, separators=(",", ":")).encode()
assert hashlib.sha256(raw).hexdigest() == "b3449ca0df7066d53038046275f884174f62512990a882863c133c73f4d3e0f4"
Path("sample.json").write_bytes(raw)
Path("counts.json").write_text(
    json.dumps(
        {
            "total": total,
            "supervised": supervised,
            "windows": len(data),
            "digest": hashlib.sha256(raw).hexdigest(),
        }
    )
)
