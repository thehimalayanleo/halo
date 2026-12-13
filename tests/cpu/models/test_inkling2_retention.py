"""Layer selection under a byte budget and checkpoint restoration on failures."""
from types import SimpleNamespace

import pytest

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


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
