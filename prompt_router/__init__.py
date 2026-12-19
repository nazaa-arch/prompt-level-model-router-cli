"""Prompt-Level Model Router CLI (`weave-os/router`-lite).

Lightweight zero-dependency Python core for routing prompts to the most
cost-effective model tier (local, budget, balanced, or reasoning) with
built-in cost-savings analytics against a frontier-only baseline.
"""

from .analyzer import ComplexityAnalysis, PromptAnalyzer, PromptSignals
from .models import (
    DEFAULT_MODELS,
    ModelSpec,
    ModelTier,
    estimate_cost_usd,
    estimate_tokens,
    get_baseline_model,
    get_model_by_id,
    get_model_for_tier,
)
from .router import BatchSummary, PromptRouter, RouteDecision, RoutingPolicy

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "ModelTier",
    "ModelSpec",
    "DEFAULT_MODELS",
    "estimate_tokens",
    "estimate_cost_usd",
    "get_baseline_model",
    "get_model_by_id",
    "get_model_for_tier",
    "PromptSignals",
    "ComplexityAnalysis",
    "PromptAnalyzer",
    "RoutingPolicy",
    "RouteDecision",
    "BatchSummary",
    "PromptRouter",
]
