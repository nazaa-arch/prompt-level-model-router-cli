"""Model tier definitions, pricing catalog, and token/cost estimators."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from enum import Enum
import math
from typing import Iterable


class ModelTier(str, Enum):
    """Ordered model capability and cost tiers."""

    LOCAL = "local"
    BUDGET = "budget"
    BALANCED = "balanced"
    REASONING = "reasoning"


TIER_ORDER: tuple[ModelTier, ...] = (
    ModelTier.LOCAL,
    ModelTier.BUDGET,
    ModelTier.BALANCED,
    ModelTier.REASONING,
)


@dataclass(frozen=True)
class ModelSpec:
    """Metadata and pricing specification for a routable model."""

    id: str
    name: str
    provider: str
    tier: ModelTier
    input_per_1m_usd: float
    output_per_1m_usd: float
    max_context_tokens: int
    avg_latency_ms: int
    supports_reasoning: bool = False
    local_only: bool = False
    description: str = ""

    def to_dict(self) -> dict[str, object]:
        data = asdict(self)
        data["tier"] = self.tier.value
        return data


DEFAULT_MODELS: tuple[ModelSpec, ...] = (
    ModelSpec(
        id="ollama/llama3.2-3b",
        name="Llama 3.2 3B (Local)",
        provider="ollama",
        tier=ModelTier.LOCAL,
        input_per_1m_usd=0.0,
        output_per_1m_usd=0.0,
        max_context_tokens=32_768,
        avg_latency_ms=180,
        supports_reasoning=False,
        local_only=True,
        description="Zero-cost local model for greetings, short rewrites, and simple Q&A.",
    ),
    ModelSpec(
        id="cloud/mini-flash",
        name="Mini Flash",
        provider="cloud-budget",
        tier=ModelTier.BUDGET,
        input_per_1m_usd=0.15,
        output_per_1m_usd=0.60,
        max_context_tokens=128_000,
        avg_latency_ms=320,
        supports_reasoning=False,
        local_only=False,
        description="Ultra-low-cost API model for summaries, translations, and extraction.",
    ),
    ModelSpec(
        id="cloud/standard-sonnet",
        name="Standard Sonnet",
        provider="cloud-balanced",
        tier=ModelTier.BALANCED,
        input_per_1m_usd=3.00,
        output_per_1m_usd=15.00,
        max_context_tokens=200_000,
        avg_latency_ms=950,
        supports_reasoning=False,
        local_only=False,
        description="Balanced general-purpose model for coding, debugging, and structured writing.",
    ),
    ModelSpec(
        id="cloud/frontier-reasoner",
        name="Frontier Reasoner",
        provider="cloud-frontier",
        tier=ModelTier.REASONING,
        input_per_1m_usd=15.00,
        output_per_1m_usd=60.00,
        max_context_tokens=200_000,
        avg_latency_ms=2_800,
        supports_reasoning=True,
        local_only=False,
        description="High-capability reasoning model for formal math, proofs, and system architecture.",
    ),
)


def estimate_tokens(text: str) -> int:
    """Estimate token count using a lightweight character/word heuristic (~4 chars/token)."""
    cleaned = text.strip()
    if not cleaned:
        return 0
    char_est = math.ceil(len(cleaned) / 4.0)
    word_est = math.ceil(len(cleaned.split()) * 1.3)
    return max(1, int(round((char_est + word_est) / 2.0)))


def estimate_cost_usd(
    model: ModelSpec,
    input_tokens: int,
    output_tokens: int,
) -> float:
    """Compute estimated USD cost for a given model and token counts."""
    in_tokens = max(0, input_tokens)
    out_tokens = max(0, output_tokens)
    cost = (
        (in_tokens / 1_000_000.0) * model.input_per_1m_usd
        + (out_tokens / 1_000_000.0) * model.output_per_1m_usd
    )
    return round(cost, 8)


def get_model_by_id(
    model_id: str,
    models: Iterable[ModelSpec] = DEFAULT_MODELS,
) -> ModelSpec | None:
    """Find a model by its exact ID."""
    for model in models:
        if model.id == model_id:
            return model
    return None


def get_baseline_model(
    models: Iterable[ModelSpec] = DEFAULT_MODELS,
    baseline_model_id: str | None = None,
) -> ModelSpec:
    """Return the frontier baseline model used for cost-savings comparisons."""
    catalog = tuple(models)
    if not catalog:
        raise ValueError("Model catalog cannot be empty.")

    if baseline_model_id:
        found = get_model_by_id(baseline_model_id, catalog)
        if found is not None:
            return found

    reasoning_models = [m for m in catalog if m.tier == ModelTier.REASONING]
    if reasoning_models:
        return max(
            reasoning_models,
            key=lambda m: (m.input_per_1m_usd + m.output_per_1m_usd),
        )

    return max(catalog, key=lambda m: (m.input_per_1m_usd + m.output_per_1m_usd))


def get_model_for_tier(
    tier: ModelTier,
    *,
    prefer_local: bool = True,
    models: Iterable[ModelSpec] = DEFAULT_MODELS,
) -> ModelSpec:
    """Select the primary model for a tier, falling back to BUDGET when local is disabled."""
    catalog = tuple(models)
    if not catalog:
        raise ValueError("Model catalog cannot be empty.")

    effective_tier = tier
    if effective_tier == ModelTier.LOCAL and not prefer_local:
        effective_tier = ModelTier.BUDGET

    candidates = [m for m in catalog if m.tier == effective_tier]
    if candidates:
        return min(candidates, key=lambda m: (m.input_per_1m_usd + m.output_per_1m_usd))

    # Fallback: pick nearest available tier by TIER_ORDER
    target_idx = TIER_ORDER.index(effective_tier)
    ordered = sorted(
        catalog,
        key=lambda m: (
            abs(TIER_ORDER.index(m.tier) - target_idx),
            m.input_per_1m_usd + m.output_per_1m_usd,
        ),
    )
    return ordered[0]
