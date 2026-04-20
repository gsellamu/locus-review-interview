"""ROHAggressionHistoryEvaluator: stubbed LLM, required_fields dotted path."""

from unittest.mock import MagicMock

from extraction_pipeline.contracts.roh.psychosis_aggression import (
    AggressionHistory,
    CommandHallucinations,
    PsychosisAggressionOutput,
)
from review_enablement.evaluation.base import _Judgment
from review_enablement.evaluation.evaluators.roh.aggression import ROHAggressionHistoryEvaluator
from review_enablement.evaluation.tree_evaluator import CriteriaTreeEvaluator
from review_enablement.guidelines.nodes import CriteriaNodeDef
from review_enablement.schemas.dimensions.roh import LocusROHReviewData


def _make_data(agg=None, ch=None):
    pa = PsychosisAggressionOutput(aggression=agg, command_hallucinations=ch)
    return LocusROHReviewData(
        dimension="ROH", review_context="INITIAL", case_id="test", psychosis_aggression=pa
    )


def _stub_llm(result, reasoning, confidence=0.9):
    judgment = _Judgment(result=result, reasoning=reasoning, confidence=confidence)
    mock = MagicMock()
    mock.call_json.return_value = judgment
    return mock


def test_evaluator_returns_met_when_no_aggression():
    agg = AggressionHistory(recent_incidents=False)
    ev = ROHAggressionHistoryEvaluator(llm=_stub_llm("MET", "No aggression.", 0.99))
    result = ev.evaluate("ROH-5", "text", _make_data(agg=agg))
    assert result.result == "MET"


def test_evaluator_returns_not_met_for_recent_aggression():
    agg = AggressionHistory(
        recent_incidents=True, severity="physical_injury", timeframe="current_episode"
    )
    ev = ROHAggressionHistoryEvaluator(
        llm=_stub_llm("NOT_MET", "Recent physical aggression.", 0.96)
    )
    result = ev.evaluate("ROH-5", "text", _make_data(agg=agg))
    assert result.result == "NOT_MET"


def test_aggression_insufficient_info_when_extraction_missing():
    """ROH-5 short-circuits to INSUFFICIENT_INFO when aggression sub-field is None."""
    mock_llm = MagicMock()
    pa = PsychosisAggressionOutput(
        aggression=None, command_hallucinations=CommandHallucinations(present=False)
    )
    data = LocusROHReviewData(
        dimension="ROH", review_context="INITIAL", case_id="test", psychosis_aggression=pa
    )
    tree = CriteriaNodeDef(code="ROH-5", text="No recent aggression.", kind="criterion")
    tree_eval = CriteriaTreeEvaluator(llm=mock_llm)
    result = tree_eval.evaluate_tree(tree, data)
    assert result.result == "INSUFFICIENT_INFO"
    mock_llm.call_json.assert_not_called()
