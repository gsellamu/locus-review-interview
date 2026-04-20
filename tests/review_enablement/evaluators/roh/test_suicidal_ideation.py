"""ROHSuicidalIdeationEvaluator: stubbed LLM, EvaluatorResult shape."""

from unittest.mock import MagicMock

from extraction_pipeline.contracts.roh.suicidality import SuicidalIdeation, SuicidalityOutput
from review_enablement.evaluation.base import _Judgment
from review_enablement.evaluation.evaluators.roh.suicidal_ideation import (
    ROHSuicidalIdeationEvaluator,
)
from review_enablement.schemas.dimensions.roh import LocusROHReviewData


def _make_data(
    ideation: SuicidalIdeation | None = None, denied: bool = False
) -> LocusROHReviewData:
    suicidality = SuicidalityOutput(ideation=ideation, denied_explicitly=denied)
    return LocusROHReviewData(
        dimension="ROH",
        review_context="INITIAL",
        case_id="test",
        suicidality=suicidality,
    )


def _stub_llm(result: str, reasoning: str, confidence: float = 0.9):
    """Return a mock LLMClient that answers with the given _Judgment JSON."""
    judgment = _Judgment(result=result, reasoning=reasoning, confidence=confidence)
    mock_llm = MagicMock()
    mock_llm.call_json.return_value = judgment
    return mock_llm


def test_evaluator_returns_met_for_denied_ideation():
    mock_llm = _stub_llm("MET", "Patient explicitly denied suicidal ideation.", confidence=0.95)
    ev = ROHSuicidalIdeationEvaluator(llm=mock_llm)
    data = _make_data(denied=True)
    result = ev.evaluate("ROH-1", "criterion text", data)

    assert result.result == "MET"
    assert result.reasoning == "Patient explicitly denied suicidal ideation."
    assert result.confidence == 0.95
    assert isinstance(result.evidence_references, list)


def test_evaluator_returns_not_met_for_active_ideation_with_plan():
    mock_llm = _stub_llm("NOT_MET", "Active SI with plan documented.", confidence=0.98)
    ev = ROHSuicidalIdeationEvaluator(llm=mock_llm)
    ideation = SuicidalIdeation(present=True, intent=True, plan="overdose on medications")
    data = _make_data(ideation=ideation)
    result = ev.evaluate("ROH-1", "criterion text", data)

    assert result.result == "NOT_MET"
    assert result.confidence == 0.98


def test_evaluator_returns_insufficient_info_when_llm_says_so():
    mock_llm = _stub_llm("INSUFFICIENT_INFO", "Insufficient data to determine.", confidence=0.5)
    ev = ROHSuicidalIdeationEvaluator(llm=mock_llm)
    ideation = SuicidalIdeation(present=True)
    data = _make_data(ideation=ideation)
    result = ev.evaluate("ROH-1", "criterion text", data)

    assert result.result == "INSUFFICIENT_INFO"


def test_evaluator_passes_cache_key_to_llm():
    """LLM is called with a cache_key derived from suicidality data hash."""
    from llm.schemas import LLMCall

    mock_llm = _stub_llm("MET", "ok", 0.9)
    ev = ROHSuicidalIdeationEvaluator(llm=mock_llm)
    data = _make_data(denied=True)

    ev.evaluate("ROH-1", "criterion text", data)

    assert mock_llm.call_json.called
    call_args = mock_llm.call_json.call_args
    req: LLMCall = call_args[0][0]
    assert req.cache_key is not None
    assert req.cache_key.startswith("roh/suicidal_ideation/")
