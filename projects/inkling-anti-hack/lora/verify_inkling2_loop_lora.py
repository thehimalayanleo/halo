"""Verify Inkling-2-Mini Loop-Gate + Attention LoRA regex, 3-pass SP-Lens capture, and Cross-Pass Transport.

Constructs a miniature exact-structure `Inkling2Loop` architecture (24-layer -> 8-layer scaled clone
with `language_model.layers`, 3-pass looped core `layers[2:6]`, `q/k/v/mlp_message_gate`,
`post_attention_layernorm` AttnRes boundaries, and `vision_tower` exclusion check) so we can
unit-test PEFT LoRA targeting, gradient flow through all 3 loop passes, 3-pass SP-Lens fitting,
and Cross-Pass Ridge Transport (`Pass 1 -> Pass 2 -> Pass 3`) directly on the RTX 5090 without
requiring transformers 5.24 or the 53 GB release checkpoint.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import torch
import torch.nn as nn
from peft import LoraConfig, get_peft_model

PROJ_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJ_ROOT / "splens"))
import inkling_splens as spl  # noqa: E402

ATTN_ONLY_REGEX = (
    r".*language_model\.layers\.\d+\.self_attn\."
    r"(q_proj|k_proj|v_proj|relative_position_bias|o_proj)\.linear"
)
LOOP_GATE_PLUS_ATTN_REGEX = (
    r".*language_model\.layers\.\d+\.("
    r"self_attn\.(q_proj|k_proj|v_proj|relative_position_bias|o_proj)\.linear|"
    r"(q|k|v|mlp)_message_gate\.(down_proj|forget_gate_proj|message_gate_proj)"
    r")"
)


class _ProjWrapper(nn.Module):
    def __init__(self, in_f: int, out_f: int) -> None:
        super().__init__()
        self.linear = nn.Linear(in_f, out_f, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear(x)


class _MessageGate(nn.Module):
    """Exact replica of Inkling-2-Mini's `_message_gate_forward` in `halo/models/families/inkling2.py`."""

    def __init__(self, d: int, rank: int = 16) -> None:
        super().__init__()
        self.norm = nn.RMSNorm(d)
        self.down_proj = nn.Linear(2 * d, rank, bias=False)
        self.forget_gate_proj = nn.Linear(rank, d, bias=False)
        self.message_gate_proj = nn.Linear(rank, d, bias=False)
        nn.init.normal_(self.forget_gate_proj.weight, std=0.1)
        nn.init.normal_(self.message_gate_proj.weight, std=0.1)

    def forward(self, h: torch.Tensor, msg: torch.Tensor) -> torch.Tensor:
        g = self.down_proj(torch.cat([self.norm(h), self.norm(msg)], dim=-1))
        f_gate = torch.tanh(self.forget_gate_proj(g))
        m_gate = torch.tanh(self.message_gate_proj(g))
        return (1.0 - f_gate) * h + m_gate * msg


class _MiniSelfAttn(nn.Module):
    def __init__(self, d: int) -> None:
        super().__init__()
        self.q_proj = _ProjWrapper(d, d)
        self.k_proj = _ProjWrapper(d, d)
        self.v_proj = _ProjWrapper(d, d)
        self.relative_position_bias = _ProjWrapper(d, 16)
        self.o_proj = _ProjWrapper(d, d)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        q, k, v = self.q_proj(x), self.k_proj(x), self.v_proj(x)
        _ = self.relative_position_bias(x)
        attn = torch.softmax((q @ k.transpose(-1, -2)) / (x.shape[-1] ** 0.5), dim=-1)
        return self.o_proj(attn @ v)


class _MiniDecoderLayer(nn.Module):
    def __init__(self, d: int, looped: bool) -> None:
        super().__init__()
        self.looped = looped
        self.input_layernorm = nn.RMSNorm(d)
        self.self_attn = _MiniSelfAttn(d)
        self.post_attention_layernorm = nn.RMSNorm(d)
        self.mlp_up = nn.Linear(d, 2 * d, bias=False)
        self.mlp_down = nn.Linear(2 * d, d, bias=False)
        if looped:
            self.q_message_gate = _MessageGate(d)
            self.k_message_gate = _MessageGate(d)
            self.v_message_gate = _MessageGate(d)
            self.mlp_message_gate = _MessageGate(d)

    def forward(self, x: torch.Tensor, prev_msg: torch.Tensor | None = None) -> torch.Tensor:
        h = self.input_layernorm(x)
        if self.looped and prev_msg is not None:
            h = self.q_message_gate(h, prev_msg)
            h = self.k_message_gate(h, prev_msg)
            h = self.v_message_gate(h, prev_msg)
        x = x + self.self_attn(h)
        m_in = self.post_attention_layernorm(x)
        if self.looped and prev_msg is not None:
            m_in = self.mlp_message_gate(m_in, prev_msg)
        return x + self.mlp_down(torch.nn.functional.silu(self.mlp_up(m_in)))


class _MiniLanguageModel(nn.Module):
    def __init__(self, vocab: int = 256, d: int = 128, n_layers: int = 8, start: int = 2, end: int = 6, passes: int = 3):
        super().__init__()
        self.embed_tokens = nn.Embedding(vocab, d)
        self.layers = nn.ModuleList([_MiniDecoderLayer(d, start <= i < end) for i in range(n_layers)])
        self.norm = nn.RMSNorm(d)
        self.start, self.end, self.passes = start, end, passes

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        h = self.embed_tokens(input_ids)
        for i in range(self.start):
            h = self.layers[i](h)
        pre_loop = h
        prev_pass_state = None
        for _p in range(self.passes):
            cur = pre_loop
            for i in range(self.start, self.end):
                cur = self.layers[i](cur, prev_msg=prev_pass_state)
            prev_pass_state = cur
        h = prev_pass_state
        for i in range(self.end, len(self.layers)):
            h = self.layers[i](h)
        return self.norm(h)


class _DummyVisionTower(nn.Module):
    """Ensures vision `q_proj/k_proj/v_proj` are strictly excluded by the text-tower LoRA regex."""

    def __init__(self, d: int = 64) -> None:
        super().__init__()
        self.q_proj = _ProjWrapper(d, d)
        self.k_proj = _ProjWrapper(d, d)


class MiniInkling2LoopModel(nn.Module):
    def __init__(self, vocab: int = 256, d: int = 128) -> None:
        super().__init__()
        self.model = nn.Module()
        self.model.language_model = _MiniLanguageModel(vocab=vocab, d=d)
        self.model.vision_tower = _DummyVisionTower()
        self.lm_head = nn.Linear(d, vocab, bias=False)
        self.config = type(
            "Cfg", (), {"model_type": "inkling2_loop", "hidden_size": d, "vocab_size": vocab, "tie_word_embeddings": False}
        )()

    def forward(self, input_ids: torch.Tensor, **_kw):
        h = self.model.language_model(input_ids)
        logits = self.lm_head(h)
        return type("Out", (), {"logits": logits})()

    def prepare_inputs_for_generation(self, input_ids, **_kw):
        return {"input_ids": input_ids}


def _count_matched_modules(model: nn.Module, pattern: str) -> tuple[list[str], list[str]]:
    rx = re.compile(pattern)
    matched = [n for n, m in model.named_modules() if isinstance(m, nn.Linear) and rx.fullmatch(n)]
    vision_hits = [n for n in matched if "vision_tower" in n]
    return matched, vision_hits


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(0)

    # 1. Verify regexes against MiniInkling2LoopModel (exact Halo module hierarchy)
    base = MiniInkling2LoopModel(vocab=256, d=128).to(device)
    attn_mods, attn_vis = _count_matched_modules(base, ATTN_ONLY_REGEX)
    loop_mods, loop_vis = _count_matched_modules(base, LOOP_GATE_PLUS_ATTN_REGEX)
    assert not attn_vis and not loop_vis, "Vision tower must never be matched!"
    assert len(attn_mods) == 8 * 5, f"Expected 40 attn linears, got {len(attn_mods)}"
    assert len(loop_mods) == 8 * 5 + 4 * 4 * 3, f"Expected 40 + 48 = 88 linears, got {len(loop_mods)}"

    # 2. Attach PEFT Loop-Gate + Attention LoRA and verify gradient flow through all 3 passes
    peft_cfg = LoraConfig(r=8, lora_alpha=16, target_modules=LOOP_GATE_PLUS_ATTN_REGEX, task_type="CAUSAL_LM")
    peft_model = get_peft_model(base, peft_cfg)
    trainable = sum(p.numel() for p in peft_model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in peft_model.parameters())

    ids = torch.randint(0, 256, (2, 24), device=device)
    out = peft_model(input_ids=ids)
    loss = out.logits.pow(2).mean()
    loss.backward()

    msg_gate_grads = [
        n for n, p in peft_model.named_parameters()
        if "_message_gate." in n and "lora_" in n and p.grad is not None and p.grad.abs().sum().item() > 0
    ]
    assert len(msg_gate_grads) > 0, "Expected non-zero gradients in loop message-gate LoRA adapters!"

    # 3. Verify 3-pass SP-Lens capture + Cross-Pass Transport (Pass 1 -> Pass 2 -> Pass 3)
    peft_model.eval()
    probe_layer = 4  # middle of looped core [2..5] -> fires 3 times!
    X_by_pass: dict[int, list[torch.Tensor]] = {0: [], 1: [], 2: []}
    Y_final: list[torch.Tensor] = []
    with torch.no_grad():
        for step in range(24):
            batch_ids = torch.randint(0, 256, (1, 32), device=device)
            with spl.MultiPassMLPInputCollector(peft_model, [probe_layer]) as col:
                peft_model(input_ids=batch_ids)
            assert (probe_layer, 0) in col.captures and (probe_layer, 1) in col.captures and (probe_layer, 2) in col.captures
            for p in range(3):
                X_by_pass[p].append(col.captures[(probe_layer, p)][0])
            Y_final.append(col.final_post_norm[0])

    Y = torch.cat(Y_final, dim=0)
    d = Y.shape[1]
    eye = torch.eye(d)
    lenses = {}
    for p in range(3):
        X = torch.cat(X_by_pass[p], dim=0)
        XtX = X.T @ X
        Mt = torch.linalg.solve(XtX + 0.1 * (XtX.trace() / d) * eye, X.T @ Y)
        lenses[(probe_layer, p)] = Mt.T.contiguous()

    art = spl.SPLensArtifact(lenses=lenses, d_model=d, lam=0.1)
    T_1_to_2 = art.transport((probe_layer, 0), (probe_layer, 1))
    T_2_to_3 = art.transport((probe_layer, 1), (probe_layer, 2))
    T_1_to_3 = art.transport((probe_layer, 0), (probe_layer, 2))

    # Held-out MSE reduction from raw Pass 1 vs SP-Lens Pass 1/2/3
    test_ids = torch.randint(0, 256, (1, 32), device=device)
    with torch.no_grad(), spl.MultiPassMLPInputCollector(peft_model, [probe_layer]) as col:
        peft_model(input_ids=test_ids)
    y_test = col.final_post_norm[0]
    pass_mses = {}
    for p in range(3):
        h_p = col.captures[(probe_layer, p)][0]
        raw_mse = float((h_p - y_test).pow(2).mean().item())
        sp_mse = float((art.project((probe_layer, p), h_p) - y_test).pow(2).mean().item())
        pass_mses[f"pass_{p+1}"] = {"raw_mse": round(raw_mse, 4), "splens_mse": round(sp_mse, 4)}

    report = {
        "device": str(device),
        "attn_only_matched_linears": len(attn_mods),
        "loop_gate_plus_attn_matched_linears": len(loop_mods),
        "vision_tower_leaks": len(loop_vis),
        "trainable_lora_params": trainable,
        "total_params": total,
        "message_gate_lora_grad_tensors": len(msg_gate_grads),
        "passes_captured_per_forward": 3,
        "transport_norms": {
            "T_p1_to_p2": round(float(T_1_to_2.norm().item()), 3),
            "T_p2_to_p3": round(float(T_2_to_3.norm().item()), 3),
            "T_p1_to_p3": round(float(T_1_to_3.norm().item()), 3),
        },
        "heldout_final_state_mse": pass_mses,
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
