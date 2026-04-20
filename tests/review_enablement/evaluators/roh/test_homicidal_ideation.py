"""ROHHomicidalIdeationEvaluator: stubbed LLM, EvaluatorResult shape."""

from unittest.mock import MagicMock

from extraction_pipeline.contracts.roh.homicidality import HomicidalIdeation, HomicidalityOutput
from review_enablement.evaluation.base import _Judgment
from review_enablement.evaluation.evaluators.roh.homicidal_ideation import (
    ROHHomicidalIdeationEvaluator,
)
from review_enablement.schemas.dimensions.roh import LocusROHReviewData


def _make_data(ideation=None, denied=False):
    homicidality = HomicidalityOutput(ideation=ideation, denied_explicitly=denied)
    return LocusROHReviewData(
        dimension="ROH", review_context="INITIAL", case_id="test", homicidality=homicidality
    )


def _stub_llm(result, reasoning, confidence=0.9):
    judgment = _Judgment(result=result, reasoning=reasoning, confidence=confidence)
    mock = MagicMock()
    mock.call_json.return_value = judgment
    return mock


def test_evaluator_returns_met_for_denied_hi():
    ev = ROHHomicidalIdeationEvaluator(llm=_stub_llm("MET", "Patient denies HI.", 0.99))
    result = ev.evaluate("ROH-2", "text", _make_data(denied=True))
    assert result.result == "MET"
    assert result.confidence == 0.99


def test_evaluator_returns_not_met_for_active_hi():
    ev = ROHHomicidalIdeationEvaluator(llm=_stub_llm("NOT_MET", "Active HI with target.", 0.95))
    ideation = HomicidalIdeation(present=True, target="coworker", intent=True)
    result = ev.evaluate("ROH-2", "text", _make_data(ideation=ideation))
    assert result.result == "NOT_MET"
    assert "Active HI" in result.reasoning
