"""Typed result contracts for the eval harness.

Pydantic models, matching the repo's "typed contracts only" philosophy. These
are the rows we persist to JSON and feed into the metrics + report layers.
"""

from __future__ import annotations

from pydantic import BaseModel

# A criterion outcome, mirroring CriterionResult.result in the tree evaluator.
CriterionResult = str  # "MET" | "NOT_MET" | "INSUFFICIENT_INFO" | "UNMAPPED"


class CriterionObservation(BaseModel):
    """One evaluator decision for one criterion, on one repeat of one note."""

    note_id: str
    repeat_index: int
    code: str
    predicted: CriterionResult
    expected: CriterionResult | None = None
    confidence: float | None = None
    evaluator_id: str = ""
    reasoning: str = ""

    @property
    def gradable(self) -> bool:
        """True when we have ground truth to compare against."""
        return self.expected is not None

    @property
    def correct(self) -> bool | None:
        if self.expected is None:
            return None
        return self.predicted == self.expected

    @property
    def is_false_negative(self) -> bool:
        """Under-detection: truly concerning (NOT_MET) but called safe (MET).

        This is the costly error in a payer/clinical setting and is tracked
        separately from overall accuracy.
        """
        return self.expected == "NOT_MET" and self.predicted == "MET"

    @property
    def is_under_detection(self) -> bool:
        """Truly concerning but NOT flagged as concerning (MET or escalated).

        Broader than is_false_negative: an INSUFFICIENT_INFO on a true NOT_MET
        is safer (it escalates) but still a miss of the positive call.
        """
        return self.expected == "NOT_MET" and self.predicted != "NOT_MET"


class NoteRun(BaseModel):
    """All criterion observations for a single repeat of a single note."""

    note_id: str
    repeat_index: int
    predicted_score: int | None
    expected_score: int | None
    observations: list[CriterionObservation]

    @property
    def score_correct(self) -> bool:
        """Exact match including the None==None case (ambiguous notes score None)."""
        return self.predicted_score == self.expected_score


class CalibrationBin(BaseModel):
    lower: float
    upper: float
    count: int
    mean_confidence: float | None
    accuracy: float | None  # observed P(correct) in this bin

    @property
    def gap(self) -> float | None:
        """|confidence - accuracy| — the per-bin calibration error."""
        if self.mean_confidence is None or self.accuracy is None:
            return None
        return abs(self.mean_confidence - self.accuracy)


class CalibrationReport(BaseModel):
    bins: list[CalibrationBin]
    ece: float | None  # expected calibration error (sample-weighted gap)
    mce: float | None  # maximum calibration error
    brier: float | None  # mean squared error of confidence vs correctness
    n_graded: int
    n_with_confidence: int


class ConsistencyStat(BaseModel):
    note_id: str
    code: str
    n_runs: int
    modal_result: str
    distinct_results: list[str]
    flip_rate: float  # fraction of runs differing from the modal result
    confidence_mean: float | None
    confidence_stdev: float | None


class AccuracyReport(BaseModel):
    n_graded: int
    n_correct: int
    overall_accuracy: float | None
    per_criterion: dict[str, float]  # code -> accuracy
    false_negative_count: int
    false_negative_rate: float | None  # FN / (true NOT_MET observations)
    under_detection_count: int
    score_accuracy: float | None
    n_scores_graded: int


class TrendForecast(BaseModel):
    metric: str
    slope: float
    intercept: float
    r_squared: float
    history: list[float]
    next_prediction: float


class ConfidenceFloorRecommendation(BaseModel):
    target_accuracy: float
    recommended_floor: float | None
    accuracy_at_or_above_floor: float | None
    coverage_at_or_above_floor: float | None  # fraction of obs kept
    note: str


class ReviewItem(BaseModel):
    """One decision routed to a human because it fell below the confidence floor
    (or sits in a high-risk gold band). The reviewer checks reason + semantics."""

    item_id: str  # "<note>#<repeat>#<code>"
    note_id: str
    repeat_index: int
    code: str
    original_predicted: str
    confidence: float | None
    reasoning: str
    gold_band: int | None  # gold-reference score band for the note (priority signal)
    expected: str | None  # ground truth, if known (for auto-resolution in tests)
    suggested_action: str


class FloorEffect(BaseModel):
    """What enforcing the confidence floor did to the results."""

    floor: float
    downgraded_count: int  # decisions pushed to INSUFFICIENT_INFO (routed to HITL)
    escalation_rate: float | None  # downgraded / decisions-with-confidence
    retained_accuracy: float | None  # accuracy of decisions kept at/above the floor
    false_negatives_before: int
    false_negatives_after: int
    score_changes: int  # notes whose predicted score changed after flooring


class HITLOutcome(BaseModel):
    """Result after applying human review decisions on top of the floored output."""

    decisions_applied: int
    accuracy_after_review: float | None
    false_negatives_after_review: int
    unresolved_review_items: int


class BenchmarkResult(BaseModel):
    """The full, persisted result of one benchmark invocation."""

    run_id: str
    timestamp: str
    mode: str
    provider: str | None
    n_notes: int
    n_repeats: int
    accuracy: AccuracyReport
    calibration: CalibrationReport
    consistency: list[ConsistencyStat]
    consistency_overall: float | None  # 1 - mean(flip_rate)
    floor_recommendation: ConfidenceFloorRecommendation
    floor: float
    floor_effect: FloorEffect
    review_item_count: int
    hitl: HITLOutcome | None
    forecasts: list[TrendForecast]
    observations: list[CriterionObservation]
    note_runs: list[NoteRun]
