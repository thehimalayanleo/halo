"""One contiguous 1,024-token window per distinct dialogue, in source order."""

import hashlib
import json
from pathlib import Path

from transformers import PreTrainedTokenizerFast

tok = PreTrainedTokenizerFast(
    tokenizer_file="tokenizer.json",
    chat_template=Path("chat_template.jinja").read_text(),
)
ids = []
data = []
for row in json.loads(Path("chat.json").read_text())["rows"]:
    msg = row["row"]
    encoded = tok.apply_chat_template(
        msg["messages"],
        tokenize=True,
        return_dict=True,
        return_assistant_tokens_mask=True,
    )
    x = encoded["input_ids"][:1024]
    m = encoded["assistant_masks"][:1024]
    if len(x) == 1024 and sum(m[1:]) > 0 and msg["prompt_id"] not in ids:
        ids.append(msg["prompt_id"])
        data.append([x, m])
assert len(ids) >= 34, len(ids)
raw = json.dumps(data, separators=(",", ":")).encode()
Path("long.json").write_bytes(raw)
Path("long_meta.json").write_text(
    json.dumps({"dialogues": len(ids), "ids": ids, "digest": hashlib.sha256(raw).hexdigest()})
)
print("dialogs", len(ids))  # noqa: T201
