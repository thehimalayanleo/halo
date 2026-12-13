"""Check changing expert assignments, derivatives and replay against the same eager kernels."""

import torch

from halo.kernels.grouped_mm import grouped_mm
from halo.kernels.inkling2 import packed_softcapped_swiglu
from halo.kernels.inkling2_experts import FrozenExpertDown
from halo.kernels.inkling2_grouped import IndexedProjection, expert_tiles
from halo.kernels.moe_permute import MoEGatherPermute, MoEWeightedUnpermute
from halo.kernels.moe_route_sort import sort_routing_by_expert
from tests.common.harness import gpu_test_main, record_check


def test_expert_replay():
    torch.manual_seed(853)
    gate = torch.randn(128, 2304, 2304, device="cuda", dtype=torch.bfloat16) * 0.02
    down = torch.randn(128, 1152, 2304, device="cuda", dtype=torch.bfloat16) * 0.03
    caps = (7.0, 11.0)

    def batch(skew):
        logits = torch.randn(2048, 128, device="cuda")
        logits[:, :8] += skew
        values, ids = logits.topk(8, dim=1)
        x = torch.randn(2048, 2304, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        return x, values.softmax(1).requires_grad_(), ids

    def indexed(x, weights, experts, replay=None):
        ids, routing, _, ends, inverse = sort_routing_by_expert(experts, weights, 128, None)
        plan = expert_tiles(ends)
        gu = IndexedProjection.apply(x, gate, ends, plan, ids, inverse)
        return FrozenExpertDown.apply(gu, down, ends, routing.bfloat16(), ids, inverse, caps, replay, plan)

    def short(x, weights, experts):
        ids, routing, _, ends, inverse = sort_routing_by_expert(experts, weights, 128, None)
        plan = expert_tiles(ends)
        gu = IndexedProjection.apply(x, gate, ends, plan, ids, inverse)
        hidden = packed_softcapped_swiglu(gu, *caps)
        out = IndexedProjection.apply(hidden, down, ends, plan, None, None)
        return MoEWeightedUnpermute.apply(out, routing.bfloat16(), ids, inverse)

    graph = torch.cuda.make_graphed_callables(indexed, batch(0), num_warmup_iters=2)
    short_graph = torch.cuda.make_graphed_callables(short, batch(0), num_warmup_iters=2)
    for skew in (0, 2, 20):
        x, weights, experts = batch(skew)
        dy = torch.randn_like(x)
        ids, routing, _, ends, inverse = sort_routing_by_expert(experts, weights, 128, None)
        gu = grouped_mm(MoEGatherPermute.apply(x, ids, inverse), gate, offs=ends)
        h = packed_softcapped_swiglu(gu, *caps)
        out = grouped_mm(h, down, offs=ends)
        ref = MoEWeightedUnpermute.apply(out, routing.bfloat16(), ids, inverse)
        expected = torch.autograd.grad(ref, (x, weights), dy)
        z = short_graph(x, weights, experts)
        assert torch.equal(z, ref)
        for a, b in zip(torch.autograd.grad(z, (x, weights), dy), expected, strict=True):
            assert torch.equal(a, b)
        y = indexed(x, weights, experts)
        grads = torch.autograd.grad(y, (x, weights), dy)
        assert (y.float() - ref.float()).norm() < 0.005 * ref.float().norm()
        for a, b in zip(grads, expected, strict=True):
            assert (a.float() - b.float()).norm() < 0.012 * b.float().norm()
        for other in (indexed(x, weights, experts, y.detach()), graph(x, weights, experts)):
            assert torch.equal(y, other)
            got = torch.autograd.grad(other, (x, weights), dy)
            assert all(torch.equal(a, b) for a, b in zip(grads, got, strict=True))


@gpu_test_main(exact_world_size=1, prefix="inkling2_indexed", partial_state=False)
def run(ctx):
    checks = {}
    record_check(checks, "expert_replay", test_expert_replay)
    return {"checks": checks}


if __name__ == "__main__":
    run()
