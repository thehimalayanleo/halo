"""Exercise Halo's actual masked decode dispatch at and around the relative extent."""

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import torch
from transformers.models.inkling2 import modeling_inkling2 as hf

from halo.models.attention import inkling2_relative_flex as flex
from halo.models.families import inkling2 as family


@torch.no_grad()
def probe():
    out = {}
    torch.manual_seed(1307)
    for infer in (True, False):
        with torch.inference_mode(infer):
            for b in [1, 2]:
                pos = torch.arange(19, device="cuda").repeat(b, 1)

                def read(b=b, pos=pos):
                    if b == 1:
                        return [(lag, ids.tolist()) for lag, ids in family.crossing_taps(pos, 4)]
                    return family._has_restart(pos)

                read()
                pos[:, 7:] -= 7
                out[f"restart-{infer}-{b}"] = bool(read())
                pos.copy_(torch.arange(19, device="cuda"))
                out[f"reset-{infer}-{b}"] = not bool(read())
    cfg = SimpleNamespace(hidden_size=128, d_rel=16, rel_l2_clip_threshold=1.0)
    bias = hf.Inkling2RelativePositionBias(cfg, 4, 16, False).cuda().bfloat16()
    for p in bias.parameters():
        p.normal_(0, 0.25)
    bias.emits_compact_logits = True
    bias.num_key_value_groups = 2
    bias.eval()
    dispatch = family._relative_position_bias_forward(type(bias).forward)

    def rand(*shape):
        return torch.randn(*shape, device="cuda", dtype=torch.bfloat16)

    for b, n in [(1, 13), (1, 16), (1, 19), (2, 19)]:
        d = torch.arange(n - 1, -1, -1, device="cuda")[None, :]
        pos = torch.full((b, 1), n - 1, dtype=torch.long, device="cuda")
        x = rand(b, 1, 128)
        q, k, v, s = (
            rand(b, 4, 1, 64),
            rand(b, 2, n, 64),
            rand(b, 2, n, 64),
            rand(b, 4, 1, 1),
        )
        mask = torch.zeros(b, 1, 1, n, device="cuda", dtype=q.dtype)
        mask[0, :, :, :3] = -torch.inf
        raw = bias(x, d, pos)
        patched = dispatch(bias, x, d, pos)
        expected = hf.eager_attention_forward(bias, q, k, v, mask, 0.125, position_bias=raw, sinks=s)[0]
        try:
            actual = flex.inkling2_relative_flex_attention(
                bias,
                q,
                k,
                v,
                mask,
                0.125,
                position_bias=patched,
                sinks=s,
                position_ids=pos,
            )[0]
            out[f"decode-{b}-{n}"] = torch.equal(expected, actual)
        except RuntimeError:
            out[f"decode-{b}-{n}"] = False
    Path(sys.argv[1]).write_text(json.dumps(out, indent=2))
    assert all(out.values()), out


if __name__ == "__main__":
    probe()
