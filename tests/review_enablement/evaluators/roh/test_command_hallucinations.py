"""ROHCommandHallucinationsEvaluator: stubbed LLM, required_fields dotted path."""

from unittest.mock import MagicMock

from extraction_pipeline.contracts.roh.psychosis_aggression import (
    AggressionHistory,
    CommandHallucinations,
    PsychosisAggressionOutput,
)
from review_enablement.evaluation.base import _Judgment
from review_enablement.evaluation.evaluators.roh.command_hallucinations import (
    ROHCommandHallucinationsEvaluator,
)
from review_enablement.evaluation.tree_evaluator import CriteriaTreeEvaluator
from review_enablement.guidelines.nodes import CriteriaNodeDef
from review_enablement.schemas.dimensions.roh import LocusROHReviewData


def _make_data(ch=None, agg=None):
    pa = PsychosisAggressionOutput(command_hallucinations=ch, aggression=agg)
    return LocusROHReviewData(
        dimension="ROH", review_context="INITIAL", case_id="test", psychosis_aggression=pa
    )


def _stub_llm(result, reasoning, confidence=0.9):
    judgment = _Judgment(result=result, reasoning=reasoning, confidence=confidence)
    mock = MagicMock()
    mock.call_json.return_value = judgment
    return mock


def test_evaluator_returns_met_when_no_ch():
    ch = CommandHallucinations(present=False)
    ev = ROHCommandHallucinationsEvaluator(llm=_stub_llm("MET", "No CH.", 0.99))
    result = ev.evaluate("ROH-4", "text", _make_data(ch=ch))
    assert result.result == "MET"


def test_evaluator_returns_not_met_when_unresistible_ch():
    ch = CommandHallucinations(present=True, directs_harm_to_others=True, patient_can_resist=False)
    ev = ROHCommandHallucinationsEvaluator(
        llm=_stub_llm("NOT_MET", "CH directing harm, cannot resist.", 0.97)
    )
    result = ev.evaluate("ROH-4", "text", _make_data(ch=ch))
    assert result.result == "NOT_MET"


def test_command_hallucinations_insufficient_info_when_extraction_missing():
    """ROH-4 short-circuits to INSUFFICIENT_INFO when command_hallucinations sub-field is None."""
    mock_llm = MagicMock()
    pa = PsychosisAggressionOutput(
        command_hallucinations=None, aggression=AggressionHistory(recent_incidents=False)
    )
    data = LocusROHReviewData(
        dimension="ROH", review_context="INITIAL", case_id="test", psychosis_aggression=pa
    )
    tree = CriteriaNodeDef(
        code="ROH-4", text="No command hallucinations directing harm.", kind="criterion"
    )
    tree_eval = CriteriaTreeEvaluator(llm=mock_llm)
    result = tree_eval.evaluate_tree(tree, data)
    assert result.result == "INSUFFICIENT_INFO"
    mock_llm.call_json.assert_not_called()
