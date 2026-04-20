from typing import ClassVar

from review_enablement.evaluation.base import BaseEvaluator, EvaluatorResult
from review_enablement.evaluation.registry import register_evaluator
from review_enablement.schemas.dimensions.roh import LocusROHReviewData


@register_evaluator("ROH-3")
class ROHSuicideAttemptHistoryEvaluator(BaseEvaluator[LocusROHReviewData]):
    evaluator_id = "roh.attempt_history"
    version = 1
    input_type = LocusROHReviewData
    required_fields = ["self_harm_history"]

    RECENT_DAYS: ClassVar[int] = 90
    HIGH_LETHALITY: ClassVar[tuple[str, ...]] = ("moderate", "high")

    def evaluate(
        self, criterion_code: str, criterion_text: str, data: LocusROHReviewData
    ) -> EvaluatorResult:
        hist = data.self_harm_history
        if not hist.attempts:
            return EvaluatorResult(
                result="MET",
                reasoning="No documented suicide attempts or serious self-harm.",
            )
        # days_ago=None means the date is unknown; treated as not-recent,
        # so unknown-date high-lethality attempts do NOT trigger NOT_MET.
        recent_serious = [
            a
            for a in hist.attempts
            if a.days_ago is not None
            and a.days_ago <= self.RECENT_DAYS
            and (a.lethality in self.HIGH_LETHALITY or a.required_medical_care)
        ]
        if recent_serious:
            return EvaluatorResult(
                result="NOT_MET",
                reasoning=(
                    f"{len(recent_serious)} recent serious attempt(s) within "
                    f"{self.RECENT_DAYS} days."
                ),
                evidence_references=[ev.evidence_text for a in recent_serious for ev in a.evidence],
                confidence=1.0,
            )
        return EvaluatorResult(
            result="MET",
            reasoning="No recent serious attempts; historical attempts only.",
            confidence=0.8,
        )
