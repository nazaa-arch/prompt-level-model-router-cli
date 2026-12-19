"""Prompt complexity analyzer with bilingual (Indonesian & English) heuristics."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import re

from .models import ModelTier, estimate_tokens


_CODE_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"\b(def |class |async def |function |const |let |var |import |from .+ import|SELECT |INSERT |UPDATE |DELETE |LEFT JOIN|INNER JOIN|CREATE TABLE)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(traceback|exception|stack trace|segfault|nullpointer|syntaxerror|typeerror|regex|unit tests?|pytest|unittest|refactor|debug|dockerfile|kubernetes|sql|api endpoint|python function|write a .+ function)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(perbaiki bug|optimasi query|tulis fungsi|buat fungsi|skrip python|kode program|unit tes|galat|kode berikut)\b",
        re.IGNORECASE,
    ),
)

_MATH_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"(\$\$[\s\S]*?\$\$|\\frac|\\sum|\\int|\\sqrt|\\forall|\\exists|≤|≥|≠|∑|∫|√)"),
    re.compile(
        r"\b(prove|proof|theorem|lemma|integral|derivative|matrix|eigenvalue|probability|recurrence|big-o|time complexity|space complexity|optimization problem|linear programming|differential equation|t\(n\)|o\(n)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(buktikan|pembuktian|teorema|turunan|matriks|probabilitas|kompleksitas waktu|kompleksitas ruang|persamaan diferensial|secara matematis|induksi matematika)\b",
        re.IGNORECASE,
    ),
)

_REASONING_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"\b(step by step|chain of thought|trade-?offs?|root cause|first principles|multi-region|distributed system|architecture|event-driven|strong consistency|eventual consistency|failure modes?|network partition|evaluate|critique|compare .+ vs|design a|system design|deep analysis|security audit)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(langkah demi langkah|analisis mendalam|akar masalah|arsitektur|sistem terdistribusi|bandingkan|evaluasi|desain sistem|skenario kegagalan|konsistensi|kelebihan dan kekurangan|strategi migrasi|audit keamanan)\b",
        re.IGNORECASE,
    ),
)

_SIMPLE_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"^\s*(hi|hello|hey|halo|hai|selamat pagi|selamat siang|selamat sore|selamat malam|apa kabar|thanks|thank you|terima kasih)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(define |what is |apa itu |terjemahkan|translate |ringkas singkat|in one sentence|dalam satu kalimat|sinonim|antonim)\b",
        re.IGNORECASE,
    ),
)

_INDONESIAN_MARKERS = re.compile(
    r"\b(yang|dan|untuk|dengan|pada|dari|atau|adalah|tidak|bisa|jelaskan|buatkan|perbaiki|buktikan|bandingkan|terjemahkan|halo|apa kabar|langkah|secara|evaluasi|penyebabnya|algoritma)\b",
    re.IGNORECASE,
)

_ENGLISH_MARKERS = re.compile(
    r"\b(the|and|for|with|from|that|this|explain|write|compare|prove|design|summarize|define|translate|hello|function|architecture|trade-off|step)\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class PromptSignals:
    """Feature breakdown extracted from a prompt."""

    code_hits: int
    math_hits: int
    reasoning_hits: int
    simple_hits: int
    has_code_block: bool
    question_count: int
    line_count: int
    estimated_input_tokens: int


@dataclass(frozen=True)
class ComplexityAnalysis:
    """Result of scoring a prompt's complexity."""

    score: int
    recommended_tier: ModelTier
    estimated_input_tokens: int
    estimated_output_tokens: int
    detected_language: str
    signals: PromptSignals
    reasons: tuple[str, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, object]:
        return {
            "score": self.score,
            "recommended_tier": self.recommended_tier.value,
            "estimated_input_tokens": self.estimated_input_tokens,
            "estimated_output_tokens": self.estimated_output_tokens,
            "detected_language": self.detected_language,
            "signals": asdict(self.signals),
            "reasons": list(self.reasons),
        }


class PromptAnalyzer:
    """Deterministic, zero-dependency prompt complexity scorer."""

    def __init__(
        self,
        *,
        local_max_score: int = 24,
        budget_max_score: int = 49,
        balanced_max_score: int = 74,
    ) -> None:
        if not (0 <= local_max_score < budget_max_score < balanced_max_score < 100):
            raise ValueError(
                "Thresholds must satisfy 0 <= local_max_score < budget_max_score < balanced_max_score < 100."
            )
        self.local_max_score = local_max_score
        self.budget_max_score = budget_max_score
        self.balanced_max_score = balanced_max_score

    def detect_language(self, prompt: str) -> str:
        id_hits = len(_INDONESIAN_MARKERS.findall(prompt))
        en_hits = len(_ENGLISH_MARKERS.findall(prompt))
        if id_hits > 0 and en_hits > 0:
            ratio = min(id_hits, en_hits) / max(id_hits, en_hits)
            if ratio >= 0.4:
                return "mixed"
            return "id" if id_hits > en_hits else "en"
        if id_hits > 0:
            return "id"
        if en_hits > 0:
            return "en"
        return "unknown"

    def _count_hits(self, prompt: str, patterns: tuple[re.Pattern[str], ...]) -> int:
        total = 0
        for pattern in patterns:
            total += len(pattern.findall(prompt))
        return total

    def _tier_for_score(self, score: int) -> ModelTier:
        if score <= self.local_max_score:
            return ModelTier.LOCAL
        if score <= self.budget_max_score:
            return ModelTier.BUDGET
        if score <= self.balanced_max_score:
            return ModelTier.BALANCED
        return ModelTier.REASONING

    def _estimate_output_tokens(self, tier: ModelTier, input_tokens: int) -> int:
        base_by_tier = {
            ModelTier.LOCAL: 96,
            ModelTier.BUDGET: 220,
            ModelTier.BALANCED: 480,
            ModelTier.REASONING: 900,
        }
        base = base_by_tier[tier]
        scaled = int(round(input_tokens * 0.45))
        return max(64, min(4096, base + scaled))

    def analyze(
        self,
        prompt: str,
        *,
        expected_output_tokens: int | None = None,
    ) -> ComplexityAnalysis:
        """Analyze a prompt and return a 0-100 complexity score and recommended tier."""
        text = prompt.strip()
        input_tokens = estimate_tokens(text)
        has_code_block = "```" in text
        code_hits = self._count_hits(text, _CODE_PATTERNS)
        math_hits = self._count_hits(text, _MATH_PATTERNS)
        reasoning_hits = self._count_hits(text, _REASONING_PATTERNS)
        simple_hits = self._count_hits(text, _SIMPLE_PATTERNS)
        question_count = text.count("?")
        line_count = len([ln for ln in text.splitlines() if ln.strip()]) or (1 if text else 0)

        score = 10
        reasons: list[str] = []

        # Context / length contribution
        if input_tokens >= 1200:
            score += 28
            reasons.append(f"large context (~{input_tokens} tokens)")
        elif input_tokens >= 400:
            score += 20
            reasons.append(f"extended context (~{input_tokens} tokens)")
        elif input_tokens >= 120:
            score += 12
            reasons.append(f"medium context (~{input_tokens} tokens)")
        elif input_tokens >= 25:
            score += 8
            reasons.append(f"moderate prompt length (~{input_tokens} tokens)")
        elif input_tokens > 0:
            reasons.append(f"short prompt (~{input_tokens} tokens)")

        # Code & debugging signals
        if has_code_block:
            score += 14
            reasons.append("contains fenced code block")
        if code_hits > 0:
            code_points = min(28, 18 + (code_hits - 1) * 5)
            score += code_points
            reasons.append(f"code/debugging cues ({code_hits})")

        # Math & formal logic signals
        if math_hits > 0:
            math_points = min(38, 22 + (math_hits - 1) * 8)
            score += math_points
            reasons.append(f"math/formal logic cues ({math_hits})")

        # Multi-step reasoning & architecture signals
        if reasoning_hits > 0:
            reasoning_points = min(44, 22 + (reasoning_hits - 1) * 9)
            score += reasoning_points
            reasons.append(f"multi-step reasoning/architecture cues ({reasoning_hits})")

        # Multi-part structure bonus
        if question_count >= 2 or line_count >= 4:
            score += 8
            reasons.append("multi-part or structured prompt")

        # Interaction boost when multiple hard domains combine
        hard_domains = sum(1 for h in (code_hits, math_hits, reasoning_hits) if h > 0)
        if hard_domains >= 2:
            score += 12
            reasons.append("cross-domain complexity (code/math/reasoning)")

        # Simple task calibration when no heavy complexity cues are present
        if simple_hits > 0 and code_hits == 0 and math_hits == 0 and reasoning_hits == 0:
            score -= 10
            reasons.append("simple greeting/definition/translation cue")

        if not text:
            score = 0
            reasons = ["empty prompt"]

        clamped_score = max(0, min(100, score))
        recommended_tier = self._tier_for_score(clamped_score)
        out_tokens = (
            max(1, expected_output_tokens)
            if expected_output_tokens is not None
            else self._estimate_output_tokens(recommended_tier, input_tokens)
        )

        signals = PromptSignals(
            code_hits=code_hits,
            math_hits=math_hits,
            reasoning_hits=reasoning_hits,
            simple_hits=simple_hits,
            has_code_block=has_code_block,
            question_count=question_count,
            line_count=line_count,
            estimated_input_tokens=input_tokens,
        )

        return ComplexityAnalysis(
            score=clamped_score,
            recommended_tier=recommended_tier,
            estimated_input_tokens=input_tokens,
            estimated_output_tokens=out_tokens,
            detected_language=self.detect_language(text),
            signals=signals,
            reasons=tuple(reasons),
        )
