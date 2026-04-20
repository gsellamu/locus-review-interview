"""ROHJudgmentImpulseControlEvaluator: short-circuit test + LLM path."""

from unittest.mock import MagicMock

from extraction_pipeline.contracts.roh.self_care_judgment import SelfCareJudgmentOutput
from review_enablement.evaluation.base import _Judgment
from review_enablement.evaluation.evaluators.roh.judgment import ROHJudgmentImpulseControlEvaluator
from review_enablement.schemas.dimensions.roh import LocusROHReviewData


def _make_data(**kwargs):
    scj = SelfCareJudgmentOutput(**kwargs)
    return LocusROHReviewData(
        dimension="ROH", review_context="INITIAL", case_id="test", self_care_judgment=scj
    )


def test_judgment_short_circuit_bypasses_llm_for_severely_impaired_judgment():
    """severely_impaired judgment → NOT_MET without any LLM call."""
    mock_llm = MagicMock()
    ev = ROHJudgmentImpulseControlEvaluator(llm=mock_llm)
    data = _make_data(judgment="severely_impaired")
    result = ev.evaluate("ROH-7", "text", data)
    assert result.result == "NOT_MET"
    assert result.confidence == 1.0
    mock_llm.call_json.assert_not_called()
    mock_llm.call.assert_not_called()


def test_judgment_short_circuit_bypasses_llm_for_severely_impaired_impulse_control():
    """severely_impaired impulse_control → NOT_MET without any LLM call."""
    mock_llm = MagicMock()
    ev = ROHJudgmentImpulseControlEvaluator(llm=mock_llm)
    data = _make_data(impulse_control="severely_impaired")
    result = ev.evaluate("ROH-7", "text", data)
    assert result.result == "NOT_MET"
    assert result.confidence == 1.0
    mock_llm.call_json.assert_not_called()


def test_judgment_calls_llm_for_limited_impairment():
    """limited judgment → falls through to LLM."""
    stub = _Judgment(
        result="NOT_MET", reasoning="Limited judgment requires structure.", confidence=0.85
    )
    mock_llm = MagicMock()
    mock_llm.call_json.return_value = stub
    ev = ROHJudgmentImpulseControlEvaluator(llm=mock_llm)
    data = _make_data(judgment="limited")
    result = ev.evaluate("ROH-7", "text", data)
    assert result.result == "NOT_MET"
    mock_llm.call_json.assert_called_once()
