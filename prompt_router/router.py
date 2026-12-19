"""Routing policy, model selection, and cost-savings analytics."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, Sequence

from .analyzer import ComplexityAnalysis, PromptAnalyzer
from .models import (
    DEFAULT_MODELS,
    TIER_ORDER,
    ModelSpec,
    ModelTier,
    estimate_cost_usd,
    get_baseline_model,
    get_model_for_tier,
)


@dataclass(frozen=True)
class RoutingPolicy:
    """Configuration controlling how prompts are mapped to model tiers."""

    local_max_score: int = 24
    budget_max_score: int = 49
    balanced_max_score: int = 74
    prefer_local: bool = True
    max_cost_usd: float | None = None
    baseline_model_id: str | None = "cloud/frontier-reasoner"


@dataclass(frozen=True)
class RouteDecision:
    """Routing decision and cost comparison for a single prompt."""

    prompt_preview: str
    selected_model: ModelSpec
    baseline_model: ModelSpec
    analysis: ComplexityAnalysis
    estimated_cost_usd: float
    baseline_cost_usd: float
    savings_usd: float
    savings_pct: float
    policy_notes: tuple[str, ...] = field(default_factory=tuple)
    prompt_id: str | None = None

    def to_dict(self) -> dict[str, object]:
        payload: dict[str, object] = {
            "prompt_preview": self.prompt_preview,
            "selected_model": self.selected_model.to_dict(),
            "baseline_model": self.baseline_model.to_dict(),
            "analysis": self.analysis.to_dict(),
            "estimated_cost_usd": self.estimated_cost_usd,
            "baseline_cost_usd": self.baseline_cost_usd,
            "savings_usd": self.savings_usd,
            "savings_pct": self.savings_pct,
            "policy_notes": list(self.policy_notes),
        }
        if self.prompt_id is not None:
            payload["prompt_id"] = self.prompt_id
        return payload


@dataclass(frozen=True)
class BatchSummary:
    """Aggregate routing and cost-savings report across multiple prompts."""

    total_prompts: int
    tier_counts: dict[str, int]
    model_counts: dict[str, int]
    total_input_tokens: int
    total_output_tokens: int
    total_estimated_cost_usd: float
    total_baseline_cost_usd: float
    total_savings_usd: float
    total_savings_pct: float
    baseline_model_id: str
    decisions: tuple[RouteDecision, ...]

    def to_dict(self, *, include_decisions: bool = True) -> dict[str, object]:
        data: dict[str, object] = {
            "total_prompts": self.total_prompts,
            "tier_counts": dict(self.tier_counts),
            "model_counts": dict(self.model_counts),
            "total_input_tokens": self.total_input_tokens,
            "total_output_tokens": self.total_output_tokens,
            "total_estimated_cost_usd": self.total_estimated_cost_usd,
            "total_baseline_cost_usd": self.total_baseline_cost_usd,
            "total_savings_usd": self.total_savings_usd,
            "total_savings_pct": self.total_savings_pct,
            "baseline_model_id": self.baseline_model_id,
        }
        if include_decisions:
            data["decisions"] = [d.to_dict() for d in self.decisions]
        return data


class PromptRouter:
    """Routes prompts to optimal model tiers and computes cost savings."""

    def __init__(
        self,
        policy: RoutingPolicy | None = None,
        models: Iterable[ModelSpec] = DEFAULT_MODELS,
    ) -> None:
        self.policy = policy or RoutingPolicy()
        self.models: tuple[ModelSpec, ...] = tuple(models)
        if not self.models:
            raise ValueError("PromptRouter requires at least one ModelSpec.")
        self.analyzer = PromptAnalyzer(
            local_max_score=self.policy.local_max_score,
            budget_max_score=self.policy.budget_max_score,
            balanced_max_score=self.policy.balanced_max_score,
        )
        self.baseline_model = get_baseline_model(
            self.models,
            baseline_model_id=self.policy.baseline_model_id,
        )

    def _preview(self, prompt: str, limit: int = 88) -> str:
        collapsed = " ".join(prompt.strip().split())
        if len(collapsed) <= limit:
            return collapsed
        return collapsed[: limit - 3] + "..."

    def _apply_budget_cap(
        self,
        selected: ModelSpec,
        input_tokens: int,
        output_tokens: int,
        max_cost_usd: float,
        notes: list[str],
    ) -> ModelSpec:
        current_cost = estimate_cost_usd(selected, input_tokens, output_tokens)
        if current_cost <= max_cost_usd:
            return selected

        start_idx = TIER_ORDER.index(selected.tier)
        for idx in range(start_idx - 1, -1, -1):
            candidate_tier = TIER_ORDER[idx]
            if candidate_tier == ModelTier.LOCAL and not self.policy.prefer_local:
                continue
            candidate = get_model_for_tier(
                candidate_tier,
                prefer_local=self.policy.prefer_local,
                models=self.models,
            )
            candidate_cost = estimate_cost_usd(candidate, input_tokens, output_tokens)
            if candidate_cost <= max_cost_usd:
                notes.append(
                    f"downgraded from {selected.tier.value} to {candidate.tier.value} "
                    f"to satisfy max_cost_usd=${max_cost_usd:.6f}"
                )
                return candidate

        cheapest = min(
            (m for m in self.models if self.policy.prefer_local or not m.local_only),
            key=lambda m: estimate_cost_usd(m, input_tokens, output_tokens),
        )
        if cheapest.id != selected.id:
            notes.append(
                f"downgraded to lowest-cost available model ({cheapest.id}) "
                f"for max_cost_usd=${max_cost_usd:.6f}"
            )
        return cheapest

    def route(
        self,
        prompt: str,
        *,
        expected_output_tokens: int | None = None,
        max_cost_usd: float | None = None,
        prompt_id: str | None = None,
    ) -> RouteDecision:
        """Analyze a prompt, choose the best model, and calculate cost savings."""
        analysis = self.analyzer.analyze(
            prompt,
            expected_output_tokens=expected_output_tokens,
        )
        notes: list[str] = []

        if analysis.recommended_tier == ModelTier.LOCAL and not self.policy.prefer_local:
            notes.append("local tier disabled by policy; routed to budget tier")

        selected = get_model_for_tier(
            analysis.recommended_tier,
            prefer_local=self.policy.prefer_local,
            models=self.models,
        )

        # Ensure selected model supports the estimated context window
        if analysis.estimated_input_tokens > selected.max_context_tokens:
            larger = [
                m
                for m in self.models
                if m.max_context_tokens >= analysis.estimated_input_tokens
                and (self.policy.prefer_local or not m.local_only)
            ]
            if larger:
                upgraded = min(
                    larger,
                    key=lambda m: (m.input_per_1m_usd + m.output_per_1m_usd),
                )
                notes.append(
                    f"upgraded from {selected.id} to {upgraded.id} for context window "
                    f"({analysis.estimated_input_tokens} tokens)"
                )
                selected = upgraded

        effective_cap = max_cost_usd if max_cost_usd is not None else self.policy.max_cost_usd
        if effective_cap is not None:
            selected = self._apply_budget_cap(
                selected,
                analysis.estimated_input_tokens,
                analysis.estimated_output_tokens,
                effective_cap,
                notes,
            )

        estimated_cost = estimate_cost_usd(
            selected,
            analysis.estimated_input_tokens,
            analysis.estimated_output_tokens,
        )
        baseline_cost = estimate_cost_usd(
            self.baseline_model,
            analysis.estimated_input_tokens,
            analysis.estimated_output_tokens,
        )
        savings_usd = round(max(0.0, baseline_cost - estimated_cost), 8)
        savings_pct = (
            round((savings_usd / baseline_cost) * 100.0, 2)
            if baseline_cost > 0
            else 0.0
        )

        return RouteDecision(
            prompt_preview=self._preview(prompt),
            selected_model=selected,
            baseline_model=self.baseline_model,
            analysis=analysis,
            estimated_cost_usd=estimated_cost,
            baseline_cost_usd=baseline_cost,
            savings_usd=savings_usd,
            savings_pct=savings_pct,
            policy_notes=tuple(notes),
            prompt_id=prompt_id,
        )

    def route_batch(
        self,
        items: Sequence[str | dict[str, object]],
        *,
        max_cost_usd: float | None = None,
    ) -> BatchSummary:
        """Route a batch of prompts and aggregate cost-savings analytics."""
        decisions: list[RouteDecision] = []
        tier_counts: dict[str, int] = {tier.value: 0 for tier in TIER_ORDER}
        model_counts: dict[str, int] = {}

        for idx, item in enumerate(items, start=1):
            if isinstance(item, str):
                prompt_text = item
                prompt_id: str | None = f"item-{idx}"
                expected_out: int | None = None
                item_cap = max_cost_usd
            else:
                prompt_text = str(item.get("prompt", ""))
                raw_id = item.get("id")
                prompt_id = str(raw_id) if raw_id is not None else f"item-{idx}"
                raw_out = item.get("expected_output_tokens")
                expected_out = int(raw_out) if raw_out is not None else None
                raw_cap = item.get("max_cost_usd")
                item_cap = float(raw_cap) if raw_cap is not None else max_cost_usd

            decision = self.route(
                prompt_text,
                expected_output_tokens=expected_out,
                max_cost_usd=item_cap,
                prompt_id=prompt_id,
            )
            decisions.append(decision)
            tier_counts[decision.selected_model.tier.value] = (
                tier_counts.get(decision.selected_model.tier.value, 0) + 1
            )
            model_counts[decision.selected_model.id] = (
                model_counts.get(decision.selected_model.id, 0) + 1
            )

        total_in = sum(d.analysis.estimated_input_tokens for d in decisions)
        total_out = sum(d.analysis.estimated_output_tokens for d in decisions)
        total_est = round(sum(d.estimated_cost_usd for d in decisions), 8)
        total_base = round(sum(d.baseline_cost_usd for d in decisions), 8)
        total_savings = round(max(0.0, total_base - total_est), 8)
        total_savings_pct = (
            round((total_savings / total_base) * 100.0, 2)
            if total_base > 0
            else 0.0
        )

        return BatchSummary(
            total_prompts=len(decisions),
            tier_counts=tier_counts,
            model_counts=model_counts,
            total_input_tokens=total_in,
            total_output_tokens=total_out,
            total_estimated_cost_usd=total_est,
            total_baseline_cost_usd=total_base,
            total_savings_usd=total_savings,
            total_savings_pct=total_savings_pct,
            baseline_model_id=self.baseline_model.id,
            decisions=tuple(decisions),
        )
