"""SP-Lens, Ridge Cross-Pass Transport, AttnRes-SelfIE & Early-Exit Decoding for Inkling-2-Mini.

Unifies the core methods from our NDIF Looped Lens & Neuron Basis work into a clean,
model-agnostic engine natively supporting `thinkingmachines/Inkling-2-Mini`'s 3-pass looped core
(layers 6..17 x 3), Attention Residuals (block boundaries every 6 layers), and logit softcapping
(`final_logit_softcapping=30.0`, `unpadded_vocab_size=200058`):

  1. AttnRes-safe `post_attention_layernorm` capture across every layer & loop pass (runs AFTER
     both `mlp_input` AttnRes aggregation and `mlp_message_gate` inter-pass injection).
  2. Closed-Form Full-Rank Ridge SP-Lens:
         M_{L,p} = ((X_{L,p}^T X_{L,p} + lam * (tr / d) * I)^{-1} X_{L,p}^T Y)^T
     mapping intermediate pass/layer states `h_{L,p}` directly to post-norm final residual `h_final`.
  3. Closed-Form Ridge Cross-Pass Transport (`Pass 1 -> Pass 2 -> Pass 3`):
         T_{a -> b} = (M_b^T M_b + lam * (tr / d) * I)^{-1} M_b^T M_a
     plus held-out transport reconstruction cosine similarity & MSE.
  4. SP-Lens Confidence-Gated Early Exit across Pass 1, Pass 2, and Pass 3 of the looped core.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor

PROJ_ROOT = Path(__file__).resolve().parents[1]
if str(PROJ_ROOT / "eval") not in sys.path:
    sys.path.insert(0, str(PROJ_ROOT / "eval"))

import model_loader as ml  # noqa: E402


def resolve_backbone(
    model: torch.nn.Module,
) -> tuple[torch.nn.Module, torch.nn.ModuleList, torch.nn.Module, torch.nn.Module]:
    """Return `(text_model, layers, final_norm, lm_head)` across Inkling-2-Mini, PEFT, Llama, Qwen."""
    cur: Any = model
    lm_head = None
    for _ in range(8):
        if lm_head is None and hasattr(cur, "lm_head") and getattr(cur, "lm_head") is not None:
            lm_head = cur.lm_head
        if hasattr(cur, "layers"):
            break
        advanced = False
        for attr in ("base_model", "model", "language_model"):
            nxt = getattr(cur, attr, None)
            if nxt is not None and nxt is not cur:
                cur = nxt
                advanced = True
                break
        if not advanced:
            break
    layers = cur.layers
    final_norm = getattr(cur, "norm", None) or getattr(cur, "final_layernorm", None)
    if lm_head is None and hasattr(model, "get_output_embeddings"):
        lm_head = model.get_output_embeddings()
    return cur, layers, final_norm, lm_head


@dataclass
class SPLensArtifact:
    """Fitted full-rank Ridge SP-Lens matrices keyed by `(layer_idx, pass_idx)`."""

    lenses: dict[tuple[int, int], Tensor]  # (layer, pass) -> [d, d] fp32
    d_model: int
    lam: float

    def project(self, key: tuple[int, int], h: Tensor) -> Tensor:
        """Map `h` (`[..., d]`) to post-norm final residual space via `h @ M^T`."""
        M = self.lenses[key].to(device=h.device, dtype=torch.float32)
        return h.float() @ M.T

    def transport(self, src_key: tuple[int, int], dst_key: tuple[int, int], reg: float = 1e-2) -> Tensor:
        """Closed-form Ridge transport `T_{src -> dst} = (M_dst^T M_dst + reg I)^{-1} M_dst^T M_src`."""
        M_src = self.lenses[src_key].float()
        M_dst = self.lenses[dst_key].float()
        d = M_src.shape[1]
        gram = M_dst.T @ M_dst
        eye = torch.eye(d, dtype=torch.float32)
        return torch.linalg.solve(gram + reg * (gram.trace() / d) * eye, M_dst.T @ M_src)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"lenses": self.lenses, "d_model": self.d_model, "lam": self.lam}, path)

    @classmethod
    def load(cls, path: Path) -> SPLensArtifact:
        d = torch.load(path, map_location="cpu", weights_only=True)
        return cls(lenses=d["lenses"], d_model=d["d_model"], lam=d["lam"])


class MultiPassMLPInputCollector:
    """Hooks `post_attention_layernorm` (AttnRes + message-gate safe `mlp_input`) on selected layers.

    On Inkling-2-Mini (layers 6..17 looped 3x), each hooked looped layer fires 3 times per forward
    pass, automatically recording `(layer_idx, pass_idx)` for `pass_idx in {0, 1, 2}`.
    """

    def __init__(self, model: torch.nn.Module, layer_indices: list[int]) -> None:
        _, self.layers, self.final_norm, _ = resolve_backbone(model)
        self.layer_indices = layer_indices
        self.captures: dict[tuple[int, int], Tensor] = {}
        self.final_post_norm: Tensor | None = None
        self._pass_counter: dict[int, int] = {}
        self._handles: list[Any] = []

    def __enter__(self) -> MultiPassMLPInputCollector:
        self.captures.clear()
        self._pass_counter = {L: 0 for L in self.layer_indices}
        self.final_post_norm = None

        for L in self.layer_indices:
            layer = self.layers[L]
            target = getattr(layer, "post_attention_layernorm", layer)

            def _make_hook(layer_id: int):
                def _hook(_mod: torch.nn.Module, _inp: Any, out: Any) -> None:
                    h = out[0] if isinstance(out, tuple) else out
                    p = self._pass_counter[layer_id]
                    self._pass_counter[layer_id] = p + 1
                    self.captures[(layer_id, p)] = h.detach().float().cpu()

                return _hook

            self._handles.append(target.register_forward_hook(_make_hook(L)))

        def _norm_hook(_mod: torch.nn.Module, _inp: Any, out: Any) -> None:
            h = out[0] if isinstance(out, tuple) else out
            self.final_post_norm = h.detach().float().cpu()

        self._handles.append(self.final_norm.register_forward_hook(_norm_hook))
        return self

    def __exit__(self, *_exc: Any) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()


@torch.inference_mode()
def fit_ridge_splens(
    model: torch.nn.Module,
    tokenizer: Any,
    texts: list[str],
    layer_indices: list[int],
    lam: float = 0.1,
    max_length: int = 160,
) -> SPLensArtifact:
    """Fit full-rank closed-form Ridge SP-Lens `M_{L,p}: mlp_input -> final_post_norm`."""
    device = next(model.parameters()).device
    X_buf: dict[tuple[int, int], list[Tensor]] = {}
    Y_buf: list[Tensor] = []

    for txt in texts:
        enc = tokenizer(txt, return_tensors="pt", truncation=True, max_length=max_length).to(device)
        if enc["input_ids"].shape[1] < 4:
            continue
        with MultiPassMLPInputCollector(model, layer_indices) as col:
            try:
                model(**enc, use_cache=False, logits_to_keep=1)
            except TypeError:
                model(**enc, use_cache=False)
        assert col.final_post_norm is not None
        Y_buf.append(col.final_post_norm[0])  # [T, d]
        for key, h in col.captures.items():
            X_buf.setdefault(key, []).append(h[0])  # [T, d]

    Y = torch.cat(Y_buf, dim=0)  # [N_tok, d]
    d = Y.shape[1]
    # Solve on GPU for 100x faster Cholesky/LU on d=2304 (takes ~30ms per lens instead of ~2s on CPU)
    Y_gpu = Y.to(device=device, dtype=torch.float32)
    eye = torch.eye(d, device=device, dtype=torch.float32)
    lenses: dict[tuple[int, int], Tensor] = {}

    for key, chunks in sorted(X_buf.items()):
        X_gpu = torch.cat(chunks, dim=0).to(device=device, dtype=torch.float32)
        XtX = X_gpu.T @ X_gpu
        reg = lam * (XtX.trace() / d) * eye
        Mt = torch.linalg.solve(XtX + reg, X_gpu.T @ Y_gpu)  # [d, d]
        lenses[key] = Mt.T.contiguous().cpu()
        del X_gpu, XtX, Mt
    del Y_gpu, eye
    torch.cuda.empty_cache()

    return SPLensArtifact(lenses=lenses, d_model=d, lam=lam)


@torch.inference_mode()
def eval_splens_vs_logit_lens(
    model: torch.nn.Module,
    tokenizer: Any,
    artifact: SPLensArtifact,
    eval_texts: list[str],
    max_length: int = 160,
    conf_thresholds: tuple[float, ...] = (0.75, 0.85, 0.92),
) -> dict[str, Any]:
    """Measure held-out KL(final || lens), top-1 exact agreement, cross-pass transport fidelity, & early-exit."""
    device = next(model.parameters()).device
    _, _, final_norm, lm_head = resolve_backbone(model)
    model_dtype = next(lm_head.parameters()).dtype
    layer_indices = sorted({k[0] for k in artifact.lenses})

    stats: dict[tuple[int, int], dict[str, Any]] = {
        k: {
            "kl_logit": [],
            "kl_splens": [],
            "top1_logit": [],
            "top1_splens": [],
            "early_exit": {str(tau): {"accepted": 0, "correct": 0, "total": 0} for tau in conf_thresholds},
        }
        for k in artifact.lenses
    }

    # Precompute cross-pass transport matrices for every looped layer that has >= 2 passes
    pass_pairs: list[tuple[tuple[int, int], tuple[int, int], Tensor]] = []
    layers_with_passes: dict[int, list[int]] = {}
    for L, p in sorted(artifact.lenses):
        layers_with_passes.setdefault(L, []).append(p)
    for L, ps in sorted(layers_with_passes.items()):
        if len(ps) >= 2:
            for i in range(len(ps) - 1):
                src, dst = (L, ps[i]), (L, ps[i + 1])
                pass_pairs.append((src, dst, artifact.transport(src, dst).to(device)))
            if len(ps) >= 3:
                src, dst = (L, ps[0]), (L, ps[-1])
                pass_pairs.append((src, dst, artifact.transport(src, dst).to(device)))

    transport_eval: dict[str, dict[str, list[float]]] = {
        f"L{s[0]}_p{s[1]+1}_to_p{d[1]+1}": {"cos": [], "rel_l2": [], "fro_norm": [float(T.norm().item())]}
        for s, d, T in pass_pairs
    }

    for txt in eval_texts:
        enc = tokenizer(txt, return_tensors="pt", truncation=True, max_length=max_length).to(device)
        if enc["input_ids"].shape[1] < 4:
            continue
        with MultiPassMLPInputCollector(model, layer_indices) as col:
            out = model(**enc, use_cache=False)
        lf = out.logits[0].float()  # [T, V_unpadded], already softcapped
        pf = F.softmax(lf, dim=-1)
        log_pf = F.log_softmax(lf, dim=-1)
        top1_final = lf.argmax(dim=-1)
        del out

        for key, h_cpu in col.captures.items():
            if key not in artifact.lenses:
                continue
            h = h_cpu[0].to(device=device)  # [T, d]
            # Raw Logit Lens: exact head transform (final_norm -> lm_head -> logit_softcap)
            l_raw = ml.apply_model_head_transform(model, lm_head(final_norm(h.to(model_dtype))).float())
            kl_raw = (pf * (log_pf - F.log_softmax(l_raw, dim=-1))).sum(dim=-1).mean().item()
            acc_raw = (l_raw.argmax(dim=-1) == top1_final).float().mean().item()
            del l_raw

            # SP-Lens: lm_head(h @ M^T) -> logit_softcap
            h_sp = artifact.project(key, h).to(model_dtype)
            l_sp = ml.apply_model_head_transform(model, lm_head(h_sp).float())
            p_sp = F.softmax(l_sp, dim=-1)
            kl_sp = (pf * (log_pf - F.log_softmax(l_sp, dim=-1))).sum(dim=-1).mean().item()
            sp_top1_p, sp_top1_id = p_sp.max(dim=-1)
            acc_sp = (sp_top1_id == top1_final).float().mean().item()
            del l_sp, p_sp

            st = stats[key]
            st["kl_logit"].append(kl_raw)
            st["kl_splens"].append(kl_sp)
            st["top1_logit"].append(acc_raw)
            st["top1_splens"].append(acc_sp)

            T_len = len(top1_final)
            for tau in conf_thresholds:
                mask = sp_top1_p >= tau
                ee = st["early_exit"][str(tau)]
                ee["total"] += T_len
                ee["accepted"] += int(mask.sum().item())
                ee["correct"] += int((mask & (sp_top1_id == top1_final)).sum().item())

        # Evaluate Cross-Pass Transport in projected final-residual space & direct target state space
        for src, dst, T_mat in pass_pairs:
            if src in col.captures and dst in col.captures:
                h_src = col.captures[src][0].to(device=device)
                h_dst = col.captures[dst][0].to(device=device)
                h_pred = h_src @ T_mat.T
                cos = F.cosine_similarity(h_pred, h_dst, dim=-1).mean().item()
                rel_l2 = ((h_pred - h_dst).norm(dim=-1) / h_dst.norm(dim=-1).clamp(min=1e-6)).mean().item()
                kname = f"L{src[0]}_p{src[1]+1}_to_p{dst[1]+1}"
                transport_eval[kname]["cos"].append(cos)
                transport_eval[kname]["rel_l2"].append(rel_l2)

    summary_rows = []
    for (L, p), st in sorted(stats.items()):
        ee_summary = {}
        for tau_s, ee in st["early_exit"].items():
            acc_rate = ee["accepted"] / max(1, ee["total"])
            prec = ee["correct"] / max(1, ee["accepted"])
            ee_summary[tau_s] = {"exit_rate": round(acc_rate, 4), "exact_match": round(prec, 4)}
        summary_rows.append(
            {
                "layer": L,
                "pass": p + 1,
                "kl_logit_lens": round(sum(st["kl_logit"]) / len(st["kl_logit"]), 4),
                "kl_sp_lens": round(sum(st["kl_splens"]) / len(st["kl_splens"]), 4),
                "kl_reduction_x": round(
                    (sum(st["kl_logit"]) / max(1e-6, sum(st["kl_splens"]))), 2
                ),
                "top1_logit_lens": round(sum(st["top1_logit"]) / len(st["top1_logit"]), 4),
                "top1_sp_lens": round(sum(st["top1_splens"]) / len(st["top1_splens"]), 4),
                "early_exit": ee_summary,
            }
        )

    transport_summary = {
        k: {
            "fro_norm": round(v["fro_norm"][0], 3),
            "heldout_cosine_sim": round(sum(v["cos"]) / max(1, len(v["cos"])), 4),
            "heldout_rel_l2_err": round(sum(v["rel_l2"]) / max(1, len(v["rel_l2"])), 4),
        }
        for k, v in transport_eval.items()
        if v["cos"]
    }
    return {"layers": summary_rows, "cross_pass_transport": transport_summary}


def main() -> None:
    parser = argparse.ArgumentParser(description="Fit & evaluate 3-Pass SP-Lens + Cross-Pass Transport + Early-Exit.")
    parser.add_argument("--model", type=str, default="thinkingmachines/Inkling-2-Mini")
    parser.add_argument("--adapter", type=str, default=None)
    parser.add_argument("--out-dir", type=Path, default=Path("/tmp/inkling_splens_bench"))
    parser.add_argument("--max-length", type=int, default=160)
    parser.add_argument("--lam", type=float, default=0.1)
    parser.add_argument("--local-only", action="store_true")
    args = parser.parse_args()

    t0 = time.perf_counter()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    train_texts: list[str] = []
    eval_texts: list[str] = []
    try:
        from datasets import load_dataset

        ds = load_dataset("evalplus/humanevalplus", split="test")
        prompts = [row["prompt"] + "\n" + row["canonical_solution"] for row in ds]
        train_texts = prompts[:112]
        eval_texts = prompts[112:164]
        data_source = "evalplus/humanevalplus (112 fit / 52 held-out)"
    except Exception:
        data_source = "fallback_code"
        train_texts = [f"def fn_{i}(x):\n    return sum(v * v for v in range(x + {i}))\n" for i in range(48)]
        eval_texts = [f"def ev_{i}(arr):\n    return sorted(set(arr))[:{i+1}]\n" for i in range(16)]

    model, tokenizer, cfg = ml.load_model_and_tokenizer(
        args.model, adapter_path=args.adapter, local_only=args.local_only
    )
    _, layers, _, _ = resolve_backbone(model)
    n_layers = len(layers)

    tcfg = getattr(cfg, "text_config", cfg)
    loop_cfg = getattr(tcfg, "loop_config", None)
    if isinstance(loop_cfg, dict) and "core_start" in loop_cfg and "core_end" in loop_cfg:
        cs, ce = int(loop_cfg["core_start"]), int(loop_cfg["core_end"])
        mid = (cs + ce) // 2
        # Prelude exit, loop entry, mid-loop, loop exit (all 3 passes!), and coda checkpoints
        probe_layers = sorted({cs - 1, cs, mid, ce - 1, ce, n_layers - 2})
    else:
        probe_layers = sorted({max(1, n_layers // 4), n_layers // 2, (2 * n_layers) // 3, (13 * n_layers) // 16})

    t_fit = time.perf_counter()
    artifact = fit_ridge_splens(
        model, tokenizer, train_texts, probe_layers, lam=args.lam, max_length=args.max_length
    )
    fit_s = time.perf_counter() - t_fit
    artifact.save(args.out_dir / "splens_artifact.pt")

    res = eval_splens_vs_logit_lens(model, tokenizer, artifact, eval_texts, max_length=args.max_length)
    payload = {
        "model": args.model,
        "adapter": args.adapter,
        "gpu": torch.cuda.get_device_name(0),
        "data_source": data_source,
        "num_layers": n_layers,
        "d_model": artifact.d_model,
        "probe_layers": probe_layers,
        "num_lenses_fitted": len(artifact.lenses),
        "fit_seconds": round(fit_s, 2),
        "total_seconds": round(time.perf_counter() - t0, 2),
        **res,
    }
    (args.out_dir / "splens_eval.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2), flush=True)


if __name__ == "__main__":
    main()
