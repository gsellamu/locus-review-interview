"""ROHSelfCareCapacityEvaluator: stubbed LLM, EvaluatorResult shape."""

from unittest.mock import MagicMock

from extraction_pipeline.contracts.roh.self_care_judgment import SelfCareJudgmentOutput
from review_enablement.evaluation.base import _Judgment
from review_enablement.evaluation.evaluators.roh.self_care import ROHSelfCareCapacityEvaluator
from review_enablement.schemas.dimensions.roh import LocusROHReviewData


def _make_data(**kwargs):
    scj = SelfCareJudgmentOutput(**kwargs)
    return LocusROHReviewData(
        dimension="ROH", review_context="INITIAL", case_id="test", self_care_judgment=scj
    )


def _stub_llm(result, reasoning, confidence=0.9):
    judgment = _Judgment(result=result, reasoning=reasoning, confidence=confidence)
    mock = MagicMock()
    mock.call_json.return_value = judgment
    return mock


def test_evaluator_returns_met_when_can_meet_needs():
    ev = ROHSelfCareCapacityEvaluator(llm=_stub_llm("MET", "Patient can meet basic needs.", 0.95))
    result = ev.evaluate("ROH-6", "text", _make_data(can_meet_basic_needs=True))
    assert result.result == "MET"
    assert result.confidence == 0.95


def test_evaluator_returns_not_met_when_cannot_meet_needs():
    ev = ROHSelfCareCapacityEvaluator(llm=_stub_llm("NOT_MET", "Cannot meet basic needs.", 0.92))
    result = ev.evaluate("ROH-6", "text", _make_data(can_meet_basic_needs=False))
    assert result.result == "NOT_MET"
