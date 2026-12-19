"""Tests for PromptAnalyzer, model pricing, and PromptRouter policies."""

from __future__ import annotations

import unittest

from prompt_router.analyzer import PromptAnalyzer
from prompt_router.models import ModelTier, estimate_cost_usd, estimate_tokens
from prompt_router.router import PromptRouter, RoutingPolicy


class TestAnalyzerAndRouter(unittest.TestCase):
    def setUp(self) -> None:
        self.analyzer = PromptAnalyzer()
        self.router = PromptRouter()

    def test_simple_indonesian_greeting_routes_local_with_100pct_savings(self) -> None:
        decision = self.router.route("Halo, apa kabar?")
        self.assertEqual(decision.selected_model.tier, ModelTier.LOCAL)
        self.assertEqual(decision.analysis.detected_language, "id")
        self.assertEqual(decision.estimated_cost_usd, 0.0)
        self.assertGreater(decision.baseline_cost_usd, 0.0)
        self.assertEqual(decision.savings_pct, 100.0)

    def test_simple_english_definition_routes_local_or_budget(self) -> None:
        decision = self.router.route("Define idempotency in one sentence.")
        self.assertIn(decision.selected_model.tier, (ModelTier.LOCAL, ModelTier.BUDGET))
        self.assertGreater(decision.savings_pct, 90.0)

    def test_no_local_policy_routes_simple_prompt_to_budget(self) -> None:
        router = PromptRouter(policy=RoutingPolicy(prefer_local=False))
        decision = router.route("Hello, how are you?")
        self.assertEqual(decision.selected_model.tier, ModelTier.BUDGET)
        self.assertTrue(
            any("local tier disabled" in note for note in decision.policy_notes)
        )
        self.assertGreater(decision.savings_pct, 95.0)

    def test_sql_code_debugging_prompt_routes_balanced_or_higher(self) -> None:
        prompt = (
            "Perbaiki bug pada query SQL berikut yang menyebabkan duplicate rows "
            "saat LEFT JOIN, lalu jelaskan penyebabnya:\n"
            "```sql\n"
            "SELECT u.id, o.total FROM users u LEFT JOIN orders o ON u.id = o.user_id;\n"
            "```"
        )
        decision = self.router.route(prompt)
        self.assertTrue(decision.analysis.signals.has_code_block)
        self.assertGreaterEqual(decision.analysis.signals.code_hits, 2)
        self.assertIn(
            decision.selected_model.tier,
            (ModelTier.BALANCED, ModelTier.REASONING),
        )

    def test_complex_architecture_and_math_prompts_route_to_reasoning(self) -> None:
        en_prompt = (
            "Design a multi-region event-driven payment ledger architecture. "
            "Compare strong consistency vs eventual consistency trade-offs step by step, "
            "analyze failure modes, and prove how idempotency keys prevent double-charging "
            "under network partitions."
        )
        en_decision = self.router.route(en_prompt)
        self.assertEqual(en_decision.selected_model.tier, ModelTier.REASONING)
        self.assertGreaterEqual(en_decision.analysis.score, 75)
        self.assertEqual(en_decision.savings_usd, 0.0)

        id_prompt = (
            "Buktikan secara matematis kompleksitas waktu algoritma merge sort "
            "dengan recurrence relation T(n) = 2T(n/2) + O(n) langkah demi langkah, "
            "lalu evaluasi trade-off memori dibandingkan quicksort pada dataset besar."
        )
        id_decision = self.router.route(id_prompt)
        self.assertEqual(id_decision.selected_model.tier, ModelTier.REASONING)
        self.assertGreaterEqual(id_decision.analysis.signals.math_hits, 2)
        self.assertGreaterEqual(id_decision.analysis.signals.reasoning_hits, 2)

    def test_max_cost_budget_cap_downgrades_model(self) -> None:
        hard_prompt = (
            "Prove the convergence theorem for stochastic gradient descent step by step "
            "and evaluate distributed architecture trade-offs under network partition."
        )
        decision = self.router.route(hard_prompt, max_cost_usd=0.001)
        self.assertLessEqual(decision.estimated_cost_usd, 0.001)
        self.assertNotEqual(decision.selected_model.tier, ModelTier.REASONING)
        self.assertTrue(
            any("downgraded" in note for note in decision.policy_notes)
        )

    def test_batch_analytics_totals_and_savings(self) -> None:
        items = [
            {"id": "a", "prompt": "Halo!"},
            {"id": "b", "prompt": "Translate to English: Selamat pagi semuanya."},
            {
                "id": "c",
                "prompt": (
                    "Write a Python function with unit tests to parse ISO timestamps:\n"
                    "```python\ndef parse_ts(s: str): pass\n```"
                ),
            },
            {
                "id": "d",
                "prompt": (
                    "Design a distributed system architecture step by step, compare "
                    "strong consistency vs eventual consistency trade-offs, and prove "
                    "correctness under failure modes."
                ),
            },
        ]
        summary = self.router.route_batch(items)
        self.assertEqual(summary.total_prompts, 4)
        self.assertEqual(sum(summary.tier_counts.values()), 4)
        self.assertGreater(summary.total_baseline_cost_usd, summary.total_estimated_cost_usd)
        self.assertGreater(summary.total_savings_pct, 20.0)
        self.assertAlmostEqual(
            summary.total_savings_usd,
            round(summary.total_baseline_cost_usd - summary.total_estimated_cost_usd, 8),
            places=6,
        )

    def test_token_and_cost_helpers(self) -> None:
        self.assertEqual(estimate_tokens(""), 0)
        self.assertGreater(estimate_tokens("Hello world from prompt router"), 0)
        cost = estimate_cost_usd(self.router.baseline_model, 1_000_000, 1_000_000)
        self.assertAlmostEqual(cost, 75.0, places=4)


if __name__ == "__main__":
    unittest.main()
