"""Layer selection under a byte budget and checkpoint restoration on failures."""

from types import SimpleNamespace

import pytest
import torch
from torch.utils.checkpoint import checkpoint

from halo.models import inkling2_retention as hb
from halo.models.inkling2_retention import _schedule, choose_calls


def test_exchange_beats_density_greedy():
    assert choose_calls([2, 3, 4], [4, 5, 6], 6) == {0, 2}


def test_exchange_can_replace_two_small_calls():
    assert choose_calls([4, 4, 10], [8, 8, 19], 10) == {2}
    assert choose_calls([6, 5, 5], [12, 9, 9], 10) == {1, 2}
    assert choose_calls([1, 1, 1], [0, -1, 1], 3) == {2}


@pytest.mark.parametrize("budget", [0, 4, 8, 17, 100])
def test_budget_and_local_optimum(budget):
    cost = [4, 5, 2, 8, 9, 3]
    benefit = [8, 10, 4, 11, 12, 6]
    kept = choose_calls(cost, benefit, budget)
    left = budget - sum(cost[i] for i in kept)
    assert left >= 0
    for j in set(range(len(cost))) - kept:
        assert cost[j] > left
        assert all(benefit[j] <= benefit[i] or cost[j] > left + cost[i] for i in kept)


def test_restore_each_original_on_exception():
    layers = [SimpleNamespace(_gradient_checkpointing_func=object()) for _ in range(2)]
    before = [m._gradient_checkpointing_func for m in layers]
    with pytest.raises(ValueError, match="failure"), _schedule(layers, lambda layer, inner, fn, args: fn(*args)):
        assert layers[0]._gradient_checkpointing_func(sum, [2, 7]) == 9
        raise ValueError("failure")
    assert [m._gradient_checkpointing_func for m in layers] == before


def test_checkpoint_shared_message_sources(monkeypatch):

    class Messages(torch.nn.Module):
        def forward(self, blocks, hidden, index):
            return (blocks * hidden).sin() * (index + 1)

    monkeypatch.setattr(hb, "_MESSAGES", True)
    module = Messages()
    layer = SimpleNamespace(_gradient_checkpointing_func=checkpoint)
    sources = tuple(torch.randn(5, requires_grad=True) for _ in range(4))
    expected = sum((sources[0] + sources[1] + module(*sources[2:], i)).square() for i in range(3))
    expected.sum().backward()
    grads = [v.grad.clone() for v in sources]
    for v in sources:
        v.grad = None

    def invoke(layer, inner, fn, args):
        assert len(args) == 4 and all(a is b for a, b in zip(args, sources, strict=True))
        return inner(fn, *args, use_reentrant=True)

    def decoder(x, y, message):
        return (x + y + message).square()

    with hb._schedule([layer], invoke, module):
        out = sum(layer._gradient_checkpointing_func(decoder, *sources[:2], module(*sources[2:], i)) for i in range(3))
    assert "forward" not in vars(module)
    out.sum().backward()
    assert torch.equal(expected, out)
    for v, grad in zip(sources, grads, strict=True):
        torch.testing.assert_close(v.grad, grad)


def test_replay_refund_is_charged_once():
    assert hb._retention_cost(75, 12, True, 90) == 75
    assert hb._retention_cost(75, 12, False, 90) == 63
    assert hb._retention_cost(75, 0, False, 90) == 75
    assert hb._retention_cost(75, 81, False, 90) == 75
    assert hb._retention_cost(None, 12, False, 90) > 90


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
