"""Unified model, tokenizer, adapter, and head-transform loader for Inkling-2-Mini & standard CausalLMs.

Handles Inkling-2-Mini's specific requirements cleanly:
  - Composite `Inkling2LoopForConditionalGeneration` loads via `AutoModelForImageTextToText`
    (not `AutoModelForCausalLM`).
  - Registers Halo's `inkling2_relative_flex` attention and calls `apply_inkling2_patches()`.
  - Optionally installs the drop-in Fused Triton Split-KV Decode kernel (`q_len == 1`).
  - Applies `model.logit_softcap` (softcap=30.0 + unpadded vocab slice 201024 -> 200058) for
    exact Logit-Lens / SP-Lens parity.
  - Passes `reasoning_effort` (`"none"`, `"minimal"`, `"low"`, ...) to Inkling-2-Mini's chat template.
"""

from __future__ import annotations

import contextlib
import re
import sys
from pathlib import Path
from typing import Any

import torch
from peft import PeftModel
from transformers import (
    AutoConfig,
    AutoModelForCausalLM,
    AutoModelForImageTextToText,
    AutoTokenizer,
)

from halo.models.attention.inkling2_relative_flex import (
    INKLING2_RELATIVE_FLEX,
    register_inkling2_relative_flex,
)
from halo.models.families.inkling2 import apply_inkling2_patches

PROJ_ROOT = Path(__file__).resolve().parents[1]
if str(PROJ_ROOT / "kernels") not in sys.path:
    sys.path.insert(0, str(PROJ_ROOT / "kernels"))


def is_inkling2_config(cfg: Any) -> bool:
    mt = str(getattr(cfg, "model_type", "") or "").lower()
    return mt.startswith("inkling2")


def load_model_and_tokenizer(
    model_id: str,
    adapter_path: str | Path | None = None,
    *,
    local_only: bool = False,
    revision: str | None = None,
    use_triton_decode: bool = False,
    keep_grouped_mm_decode: bool = True,
    merge_adapter: bool = True,
    device_map: str = "cuda",
) -> tuple[torch.nn.Module, AutoTokenizer, Any]:
    """Load Inkling-2-Mini (or any CausalLM) + optional PEFT LoRA adapter ready for inference/probing."""
    cfg = AutoConfig.from_pretrained(model_id, revision=revision, local_files_only=local_only)
    inkling2 = is_inkling2_config(cfg)

    tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision, local_files_only=local_only)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        if "<|endoftext|>" in tokenizer.get_vocab():
            tokenizer.pad_token = "<|endoftext|>"
        elif tokenizer.eos_token is not None:
            tokenizer.pad_token = tokenizer.eos_token

    if inkling2:
        register_inkling2_relative_flex()
        apply_inkling2_patches()
        if use_triton_decode:
            import fused_relative_sink_decode as frsd  # noqa: PLC0415

            frsd.install_inkling2_fused_decode_patch()

        model = AutoModelForImageTextToText.from_pretrained(
            model_id,
            revision=revision,
            dtype=torch.bfloat16,
            attn_implementation=INKLING2_RELATIVE_FLEX,
            device_map=device_map,
            local_files_only=local_only,
        )
    else:
        model = AutoModelForCausalLM.from_pretrained(
            model_id,
            revision=revision,
            dtype=torch.bfloat16,
            attn_implementation="sdpa",
            device_map=device_map,
            local_files_only=local_only,
        )

    if adapter_path is not None and str(adapter_path).strip():
        peft_model = PeftModel.from_pretrained(model, str(adapter_path))
        model = peft_model.merge_and_unload() if merge_adapter else peft_model

    # Transformers 5.24's `_optimize_model_for_decode` unconditionally switches MoE
    # `grouped_mm -> batched_mm`, materializing `[B * top_k, d_in, d_out]` duplicated
    # expert weight tensors (~4.1 GB/layer at B=32, ~12.2 GB/layer at B=96 on Inkling-2-Mini).
    # Keeping `grouped_mm` delivers 8.79x faster bit-identical batched decode with lower VRAM.
    if inkling2 and keep_grouped_mm_decode and hasattr(model, "_optimize_model_for_decode"):
        model._optimize_model_for_decode = contextlib.nullcontext

    model.eval()
    return model, tokenizer, cfg


def render_chat_prompt(
    tokenizer: AutoTokenizer,
    messages: list[dict[str, str]],
    *,
    reasoning_effort: str | None = "none",
    add_generation_prompt: bool = True,
) -> str:
    """Render messages with Inkling-2-Mini's native `reasoning_effort` (or standard template fallback)."""
    kwargs: dict[str, Any] = {"tokenize": False, "add_generation_prompt": add_generation_prompt}
    tpl = str(getattr(tokenizer, "chat_template", "") or "")
    if reasoning_effort is not None and "reasoning_effort" in tpl:
        kwargs["reasoning_effort"] = reasoning_effort
    elif reasoning_effort == "none" and "enable_thinking" in tpl:
        kwargs["enable_thinking"] = False
    try:
        return tokenizer.apply_chat_template(messages, **kwargs)
    except TypeError:
        return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=add_generation_prompt)


_CONTENT_TEXT_SPLIT_RE = re.compile(r"<\|content_text\|>", re.DOTALL)
_CONTENT_THINK_RE = re.compile(r"<\|content_thinking\|>(.*?)(?:<\|end_message\|>|<\|content_text\|>|$)", re.DOTALL)
_SPECIAL_TAG_RE = re.compile(r"<\|[a-zA-Z0-9_]+\|>")


def split_thinking_and_text(raw_decoded: str) -> tuple[str | None, str]:
    """Split raw Inkling-2 output into `(reasoning_content_or_None, final_text)`."""
    thinking: str | None = None
    m_think = _CONTENT_THINK_RE.search(raw_decoded)
    if m_think:
        t = _SPECIAL_TAG_RE.sub("", m_think.group(1)).strip("\r\n")
        if t:
            thinking = t

    if "<|content_text|>" in raw_decoded:
        text = _CONTENT_TEXT_SPLIT_RE.split(raw_decoded)[-1]
        if "<|end_message|>" in text:
            text = text.split("<|end_message|>", 1)[0]
        if "<|content_model_end_sampling|>" in text:
            text = text.split("<|content_model_end_sampling|>", 1)[0]
        text = _SPECIAL_TAG_RE.sub("", text).strip("\r\n")
    elif thinking is not None:
        # Model emitted ONLY `<|content_thinking|>` and was truncated before `<|content_text|>`
        text = ""
    else:
        text = raw_decoded
        if "<|end_message|>" in text:
            text = text.split("<|end_message|>", 1)[0]
        if "<|content_model_end_sampling|>" in text:
            text = text.split("<|content_model_end_sampling|>", 1)[0]
        text = _SPECIAL_TAG_RE.sub("", text).strip("\r\n")
    return thinking, text


def extract_final_response_text(raw_decoded: str) -> str:
    """Strip Inkling-2 `<|content_thinking|>...` blocks and special delimiters to get the final answer."""
    _, text = split_thinking_and_text(raw_decoded)
    return text


def apply_model_head_transform(model: torch.nn.Module, logits: torch.Tensor) -> torch.Tensor:
    """Apply model-specific logit softcapping and vocab unpadding (e.g. Inkling-2's `logit_softcap`)."""
    cur: Any = model
    for _ in range(4):
        fn = getattr(cur, "logit_softcap", None)
        if callable(fn):
            return fn(logits)
        nxt = getattr(cur, "base_model", None) or getattr(cur, "model", None)
        if nxt is None or nxt is cur:
            break
        cur = nxt
    return logits
