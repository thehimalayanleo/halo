"""Regression tests for paired prompt and seed handling."""

import copy
import unittest

from effort_ablation import replay
from summarize_paired import ADAPTER, CONTROL, POLICIES, PRIMARY, sign_flip, summarize


def fixture(seed):
    rows = {}
    for policy in POLICIES:
        wins = policy == ADAPTER
        rows[policy] = {
            "details": [
                {
                    "id": i,
                    "domain": domain,
                    "correct_none": wins,
                    "correct_med": True,
                    "mode_compliant_none": True,
                    "mode_compliant_med": True,
                    "both_modes_correct": wins,
                    PRIMARY: wins,
                    "tokens_none": 2,
                    "tokens_med": 4,
                }
                for i, domain in enumerate(("coding", "math"))
            ]
        }
    return {
        "seed": seed,
        "model": "tiny",
        "model_revision": "a",
        "adapter_revision": "b",
        "adapter_repo": "test",
        "attn_only_subfolder": "adapter",
        "gpu": "cpu",
        "temperature": 0.2,
        "max_tokens_none": 4,
        "max_tokens_medium": 8,
        "batch_size": 1,
        "max_prefill_tokens": 128,
        "num_prompts": 2,
        "policies": rows,
    }


class MatchedTasks(unittest.TestCase):
    def test_repeated_prompts(self):
        result = summarize([fixture(seed) for seed in (42, 43, 44)], draws=100)
        self.assertEqual(result["comparisons"]["base"]["paired_task_sign_flip_p"], 0.5)
        self.assertEqual(result["comparisons"]["base"]["delta_pp"], 100)
        self.assertEqual(sign_flip([0, -1, 1, 0]), 1)
        self.assertEqual(sign_flip([1, 1, 1, 1]), 0.125)

    def test_mismatches(self):
        a = fixture(42)
        with self.assertRaises(ValueError):
            summarize([a, copy.deepcopy(a)])
        b = fixture(43)
        b["policies"][ADAPTER]["details"].reverse()
        with self.assertRaises(ValueError):
            summarize([a, b])
        b = fixture(43)
        b["policies"][ADAPTER]["details"][0]["mode_compliant_none"] = False
        with self.assertRaises(ValueError):
            summarize([a, b])


class EffortReplay(unittest.TestCase):
    def test_fixed_modes(self):

        runs = [fixture(42), fixture(43)]
        result = replay(runs)
        self.assertEqual(result["different_seed_pairs"], 4)
        self.assertEqual([sum(p["joint_by_seed"]) for p in result["policies"]], [0, 0, 4, 4])
        self.assertEqual([p["joint_different_seeds"] for p in result["policies"]], [0, 0, 4, 4])
        self.assertEqual(result["policies"][3]["successes_per_task_histogram"], [0, 0, 2])
        self.assertEqual(result["policies"][0]["generated_tokens"], 24)

    def test_reject_broken_control_or_budget(self):

        for policy, key, value in ((CONTROL, "tokens_med", 5), (ADAPTER, "tokens_none", 6)):
            run = fixture(42)
            run["policies"][policy]["details"][1][key] = value
            with self.assertRaises(ValueError):
                replay([run])
