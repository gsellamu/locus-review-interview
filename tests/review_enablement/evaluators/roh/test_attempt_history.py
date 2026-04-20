"""ROHSuicideAttemptHistoryEvaluator: deterministic rule evaluator tests."""

import pytest

from extraction_pipeline.contracts.roh.self_harm_history import PastAttempt, SelfHarmHistoryOutput
from review_enablement.evaluation.evaluators.roh.attempt_history import (
    ROHSuicideAttemptHistoryEvaluator,
)
from review_enablement.schemas.dimensions.roh import LocusROHReviewData


def _make_data(attempts=None, any_lifetime=None) -> LocusROHReviewData:
    hist = SelfHarmHistoryOutput(
        any_lifetime_attempts=any_lifetime,
        attempts=attempts or [],
    )
    return LocusROHReviewData(
        dimension="ROH",
        review_context="INITIAL",
        case_id="test",
        self_harm_history=hist,
    )


@pytest.fixture
def evaluator():
    return ROHSuicideAttemptHistoryEvaluator()


def test_no_attempts_returns_met(evaluator):
    data = _make_data(attempts=[], any_lifetime=False)
    result = evaluator.evaluate("ROH-3", "text", data)
    assert result.result == "MET"
    assert result.confidence is None


def test_recent_high_lethality_returns_not_met(evaluator):
    attempt = PastAttempt(
        days_ago=30,
        lethality="high",
        required_medical_care=True,
    )
    data = _make_data(attempts=[attempt])
    result = evaluator.evaluate("ROH-3", "text", data)
    assert result.result == "NOT_MET"
    assert result.confidence == 1.0
    assert "1 recent serious attempt" in result.reasoning


def test_recent_moderate_lethality_returns_not_met(evaluator):
    attempt = PastAttempt(
        days_ago=60,
        lethality="moderate",
    )
    data = _make_data(attempts=[attempt])
    result = evaluator.evaluate("ROH-3", "text", data)
    assert result.result == "NOT_MET"


def test_old_attempt_only_returns_met(evaluator):
    attempt = PastAttempt(
        days_ago=200,
        lethality="high",
    )
    data = _make_data(attempts=[attempt])
    result = evaluator.evaluate("ROH-3", "text", data)
    assert result.result == "MET"
    assert result.confidence == 0.8
    assert "historical attempts" in result.reasoning


def test_low_lethality_recent_not_serious(evaluator):
    attempt = PastAttempt(
        days_ago=10,
        lethality="low",
        required_medical_care=False,
    )
    data = _make_data(attempts=[attempt])
    result = evaluator.evaluate("ROH-3", "text", data)
    assert result.result == "MET"


def test_required_medical_care_triggers_not_met(evaluator):
    attempt = PastAttempt(
        days_ago=45,
        lethality="low",
        required_medical_care=True,
    )
    data = _make_data(attempts=[attempt])
    result = evaluator.evaluate("ROH-3", "text", data)
    assert result.result == "NOT_MET"


def test_unknown_date_high_lethality_returns_met(evaluator):
    # days_ago=None means the date is unknown; unknown-date is treated as not-recent,
    # so a high-lethality attempt with no date does NOT trigger NOT_MET.
    attempt = PastAttempt(
        days_ago=None,
        lethality="high",
        required_medical_care=True,
    )
    data = _make_data(attempts=[attempt])
    result = evaluator.evaluate("ROH-3", "text", data)
    assert result.result == "MET"
