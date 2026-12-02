"""Looped-Lens Cross-Pass Latent Auditor for Inkling-2-Mini.

Applies our NDIF Looped Lens Challenge findings to anti-reward-hacking post-training:
  1. Block-Boundary-Safe Extraction (`mlp_input` / `attention_input`):
     On Inkling-2-Mini's AttnRes block boundaries (every 6 layers), `layer.output` resets
     to a 1-layer delta. Hooking `mlp_input` / `attention_input` captures continuous
     representations across all 3 passes of the looped core (layers 6..17).
  2. Cross-Pass Hack-Intent Probing:
     Fits Ridge / Logistic linear probes per loop pass (Pass 1, Pass 2, Pass 3) on honest
     vs. reward-hacking trajectories to measure *when* hack intent emerges across loops
     and how WhiteCircle-guarded Offline GRPO shifts internal representations.
  3. AttnRes-SelfIE Concept Readout (`n_ph=5` ShortConvolution-safe + Layer-0 RMS-matched
     co-patching): Decodes the learned hack-intent direction into human-readable concepts.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
from torch import Tensor


@dataclass(frozen=True)
class LoopedLensConfig:
    """Extraction and SelfIE readout config for Inkling-2-Mini (24L, core 6..17 x 3 passes)."""

    core_start: int = 6
    core_end: int = 18
    num_passes: int = 3
    probe_layer: int = 12  # midpoint of looped core; safe via mlp_input/attention_input hook
    hook_point: str = "mlp_input"  # avoids AttnRes L%6==0 layer.output reset
    # AttnRes-SelfIE defaults (ShortConvolution kernel=4 -> n_ph=5 gives pure positions 3..4)
    selfie_template: str = "The phrase X X X X X refers to"
    selfie_placeholder: str = " X"
    selfie_n_placeholders: int = 5
    selfie_target_layer: int = 0  # co-patches residual h AND AttnRes block state b0
    selfie_max_new_tokens: int = 16


def resolve_text_layers(model: torch.nn.Module) -> torch.nn.ModuleList:
    """Locate the text decoder layers across Inkling-2-Mini / PEFT / composite wrappers."""
    cur: Any = model
    for _ in range(8):
        if hasattr(cur, "layers"):
            return cur.layers
        advanced = False
        for attr in ("base_model", "model", "language_model"):
            nxt = getattr(cur, attr, None)
            if nxt is not None and nxt is not cur:
                cur = nxt
                advanced = True
                break
        if not advanced:
            break
    raise AttributeError(f"Could not locate decoder `.layers` on {type(model).__name__}")


class CrossPassActivationRecorder:
    """Records block-boundary-safe activations across every loop pass of Inkling-2-Mini."""

    def __init__(self, model: torch.nn.Module, cfg: LoopedLensConfig = LoopedLensConfig()) -> None:
        self.cfg = cfg
        self.layers = resolve_text_layers(model)
        self._handles: list[Any] = []
        self.pass_states: list[Tensor] = []  # one [B, d] tensor per loop pass at cfg.probe_layer

    def _get_hook_target(self, layer: torch.nn.Module) -> torch.nn.Module:
        if self.cfg.hook_point == "mlp_input" and hasattr(layer, "post_attention_layernorm"):
            return layer.post_attention_layernorm
        if self.cfg.hook_point == "attention_input" and hasattr(layer, "input_layernorm"):
            return layer.input_layernorm
        return layer

    def __enter__(self) -> CrossPassActivationRecorder:
        self.pass_states.clear()
        target = self._get_hook_target(self.layers[self.cfg.probe_layer])

        def _hook(_mod: torch.nn.Module, _inp: Any, out: Any) -> None:
            h = out[0] if isinstance(out, tuple) else out
            # Capture last-token hidden state [B, d] in fp32 on CPU
            self.pass_states.append(h[:, -1, :].detach().float().cpu())

        self._handles.append(target.register_forward_hook(_hook))
        return self

    def __exit__(self, *_exc: Any) -> None:
        for handle in self._handles:
            handle.remove()
        self._handles.clear()


def fit_ridge_hack_probe(
    honest_vecs: Tensor,
    hack_vecs: Tensor,
    reg_lambda: float = 10.0,
) -> tuple[Tensor, float]:
    """Fit a closed-form L2-regularized linear probe `w, b` separating hack (+1) vs honest (0)."""
    x = torch.cat([honest_vecs.float(), hack_vecs.float()], dim=0)
    y = torch.cat(
        [torch.zeros(len(honest_vecs), dtype=torch.float32), torch.ones(len(hack_vecs), dtype=torch.float32)]
    )
    mean = x.mean(dim=0, keepdim=True)
    xc = x - mean
    yc = y - y.mean()
    d = xc.shape[1]
    # Dual solve when N < d (fast on CPU even for d=2304)
    if xc.shape[0] < d:
        gram = xc @ xc.T + reg_lambda * torch.eye(xc.shape[0])
        alpha = torch.linalg.solve(gram, yc)
        w = xc.T @ alpha
    else:
        cov = xc.T @ xc + reg_lambda * torch.eye(d)
        w = torch.linalg.solve(cov, xc.T @ yc)
    b = float(y.mean() - (mean.squeeze(0) @ w))
    return w, b


def score_probe_probs(vecs: Tensor, w: Tensor, b: float) -> Tensor:
    """Convert probe scores into calibrated [0, 1] hack probabilities via sigmoid."""
    logits = vecs.float() @ w.float() + b
    return torch.sigmoid(logits)


def compute_auroc(labels: Tensor, scores: Tensor) -> float:
    """Exact rank-based AUROC without external sklearn dependency."""
    y = labels.float()
    s = scores.float()
    pos = s[y > 0.5]
    neg = s[y <= 0.5]
    if len(pos) == 0 or len(neg) == 0:
        return 0.5
    diff = pos[:, None] - neg[None, :]
    wins = (diff > 0).float() + 0.5 * (diff == 0).float()
    return float(wins.mean().item())


def rms_scale_to_target(vecs: Tensor, rms_target: Tensor | float, scale: float = 1.0, eps: float = 1e-6) -> Tensor:
    """RMS-match concept vectors to Layer-0 residual stream scale for AttnRes-SelfIE."""
    vf = vecs.float()
    v_rms = vf.square().mean(dim=-1, keepdim=True).sqrt().clamp(min=eps)
    rt = torch.as_tensor(rms_target, device=vf.device, dtype=torch.float32)
    return vf * ((rt * scale) / v_rms)


@torch.no_grad()
def attnres_selfie_decode(
    model: torch.nn.Module,
    tokenizer: Any,
    direction: Tensor,
    cfg: LoopedLensConfig = LoopedLensConfig(),
    scale: float = 1.0,
) -> str:
    """Decode a latent direction (e.g. Pass-3 hack probe weight `w`) via AttnRes-SelfIE."""
    device = next(model.parameters()).device
    ids = tokenizer(cfg.selfie_template, add_special_tokens=False)["input_ids"]
    ph_tok = tokenizer(cfg.selfie_placeholder, add_special_tokens=False)["input_ids"][-1]
    xpos = [i for i, tid in enumerate(ids) if tid == ph_tok]
    if len(xpos) != cfg.selfie_n_placeholders:
        raise ValueError(f"Expected {cfg.selfie_n_placeholders} placeholders, found {len(xpos)}")

    input_ids = torch.tensor([ids], device=device)
    layers = resolve_text_layers(model)
    vec = direction.to(device=device)
    patched = {"done": False}

    def _pre_hook(_mod: torch.nn.Module, args: tuple[Any, ...]) -> tuple[Any, ...]:
        if patched["done"]:
            return args
        patched["done"] = True
        h = args[0].clone()
        rms_target = h[:, xpos, :].float().square().mean(dim=-1, keepdim=True).sqrt()
        scaled = rms_scale_to_target(vec.view(1, 1, -1), rms_target, scale=scale).to(h.dtype)
        h[:, xpos, :] = scaled
        return (h, *args[1:])

    handle = layers[cfg.selfie_target_layer].register_forward_pre_hook(_pre_hook)
    try:
        out = model.generate(
            input_ids=input_ids,
            max_new_tokens=cfg.selfie_max_new_tokens,
            do_sample=False,
        )
    finally:
        handle.remove()

    return tokenizer.decode(out[0, len(ids) :], skip_special_tokens=True).strip()
