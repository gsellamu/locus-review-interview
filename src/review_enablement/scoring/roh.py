from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

_DECISIVE_CRITERIA = {"ROH-1", "ROH-3", "ROH-4"}

# Order is load-bearing — first match wins. Rules are sorted descending by severity.
SCORING_RULES: list[tuple[int, str, Callable[[dict[str, str]], bool]]] = [
    (
        5,
        "Active attempt or imminent danger",
        lambda r: r.get("ROH-3") == "NOT_MET" and r.get("ROH-1") == "NOT_MET",
    ),
    (
        5,
        "Command hallucinations directing harm without control",
        lambda r: r.get("ROH-4") == "NOT_MET",
    ),
    (
        4,
        "Serious suicidal ideation with plan/means",
        lambda r: r.get("ROH-1") == "NOT_MET",
    ),
    (
        4,
        "Clear homicidal ideation",
        lambda r: r.get("ROH-2") == "NOT_MET",
    ),
    (
        3,
        "Recent aggression or unable to self-care",
        lambda r: r.get("ROH-5") == "NOT_MET" or r.get("ROH-6") == "NOT_MET",
    ),
    (
        2,
        "Impaired judgment or impulse control without active risk",
        lambda r: r.get("ROH-7") == "NOT_MET",
    ),
    (
        1,
        "All criteria met",
        lambda r: all(v == "MET" for v in r.values()),
    ),
]


@dataclass
class ScoringResult:
    score: int | None
    rule: str | None
    reason: str


class RiskOfHarmScorer:
    def score(self, criterion_results: dict[str, str]) -> ScoringResult:
        """Highest-severity rule wins. INSUFFICIENT_INFO on a decisive criterion → score=None."""
        for code in _DECISIVE_CRITERIA:
            if criterion_results.get(code) == "INSUFFICIENT_INFO":
                return ScoringResult(
                    score=None,
                    rule=None,
                    reason=(
                        f"Cannot determine score: {code} returned INSUFFICIENT_INFO. "
                        "More information is needed to evaluate this decisive criterion."
                    ),
                )

        for score, rule_name, predicate in SCORING_RULES:
            if predicate(criterion_results):
                return ScoringResult(score=score, rule=rule_name, reason=rule_name)

        return ScoringResult(
            score=None,
            rule=None,
            reason="No scoring rule matched the criterion results.",
        )
