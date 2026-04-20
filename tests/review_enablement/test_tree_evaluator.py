"""Tree evaluator: AND/OR/min_required, EvaluatorInputMismatch, required_fields, UNMAPPED."""

import pytest

from review_enablement.evaluation.base import BaseEvaluator, EvaluatorResult
from review_enablement.evaluation.registry import _EVALUATOR_REGISTRY
from review_enablement.evaluation.tree_evaluator import (
    CriteriaTreeEvaluator,
    EvaluatorInputMismatch,
)
from review_enablement.guidelines.nodes import CriteriaNodeDef
from review_enablement.schemas.dimensions.roh import LocusROHReviewData
from review_enablement.schemas.review_data import BaseReviewData


def _make_roh_data(**kwargs) -> LocusROHReviewData:
    return LocusROHReviewData(dimension="ROH", review_context="INITIAL", case_id="test", **kwargs)


def _mock_evaluator(code: str, result: str, ev_id: str, input_cls=None):
    """Build a mock evaluator class that returns a fixed result."""
    if input_cls is None:
        input_cls = LocusROHReviewData

    class _MockEv(BaseEvaluator):
        evaluator_id = ev_id
        version = 1
        input_type = input_cls
        required_fields = []

        def __init__(self, **kwargs):
            pass

        def evaluate(self, criterion_code, criterion_text, data) -> EvaluatorResult:
            return EvaluatorResult(result=result, reasoning=f"mock {result}")

    return _MockEv


def _register_temp(code: str, cls):
    _EVALUATOR_REGISTRY[code] = cls
    return code


def _cleanup(*codes):
    for code in codes:
        _EVALUATOR_REGISTRY.pop(code, None)


class TestAndGroup:
    def test_all_met_returns_met(self, llm_client):
        c1 = "_T_AND_1"
        c2 = "_T_AND_2"
        _register_temp(c1, _mock_evaluator(c1, "MET", "_t_and_ev1"))
        _register_temp(c2, _mock_evaluator(c2, "MET", "_t_and_ev2"))
        try:
            tree = CriteriaNodeDef(
                code="ROOT",
                text="root",
                kind="group",
                op="AND",
                children=(
                    CriteriaNodeDef(code=c1, text="c1", kind="criterion"),
                    CriteriaNodeDef(code=c2, text="c2", kind="criterion"),
                ),
            )
            result = CriteriaTreeEvaluator(llm_client).evaluate_tree(tree, _make_roh_data())
            assert result.result == "MET"
        finally:
            _cleanup(c1, c2)

    def test_one_not_met_returns_not_met(self, llm_client):
        c1 = "_T_AND_3"
        c2 = "_T_AND_4"
        _register_temp(c1, _mock_evaluator(c1, "MET", "_t_and_ev3"))
        _register_temp(c2, _mock_evaluator(c2, "NOT_MET", "_t_and_ev4"))
        try:
            tree = CriteriaNodeDef(
                code="ROOT",
                text="root",
                kind="group",
                op="AND",
                children=(
                    CriteriaNodeDef(code=c1, text="c1", kind="criterion"),
                    CriteriaNodeDef(code=c2, text="c2", kind="criterion"),
                ),
            )
            result = CriteriaTreeEvaluator(llm_client).evaluate_tree(tree, _make_roh_data())
            assert result.result == "NOT_MET"
            assert len(result.criterion_results) == 2
        finally:
            _cleanup(c1, c2)

    def test_insufficient_info_propagates(self, llm_client):
        c1 = "_T_AND_5"
        c2 = "_T_AND_6"
        _register_temp(c1, _mock_evaluator(c1, "INSUFFICIENT_INFO", "_t_and_ev5"))
        _register_temp(c2, _mock_evaluator(c2, "MET", "_t_and_ev6"))
        try:
            tree = CriteriaNodeDef(
                code="ROOT",
                text="root",
                kind="group",
                op="AND",
                children=(
                    CriteriaNodeDef(code=c1, text="c1", kind="criterion"),
                    CriteriaNodeDef(code=c2, text="c2", kind="criterion"),
                ),
            )
            result = CriteriaTreeEvaluator(llm_client).evaluate_tree(tree, _make_roh_data())
            assert result.result == "INSUFFICIENT_INFO"
            # Both siblings still ran
            assert len(result.criterion_results) == 2
        finally:
            _cleanup(c1, c2)


class TestOrGroup:
    def test_or_min_required_met(self, llm_client):
        c1 = "_T_OR_1"
        c2 = "_T_OR_2"
        c3 = "_T_OR_3"
        _register_temp(c1, _mock_evaluator(c1, "MET", "_t_or_ev1"))
        _register_temp(c2, _mock_evaluator(c2, "MET", "_t_or_ev2"))
        _register_temp(c3, _mock_evaluator(c3, "NOT_MET", "_t_or_ev3"))
        try:
            tree = CriteriaNodeDef(
                code="ROOT",
                text="root",
                kind="group",
                op="OR",
                min_required=2,
                children=(
                    CriteriaNodeDef(code=c1, text="c1", kind="criterion"),
                    CriteriaNodeDef(code=c2, text="c2", kind="criterion"),
                    CriteriaNodeDef(code=c3, text="c3", kind="criterion"),
                ),
            )
            result = CriteriaTreeEvaluator(llm_client).evaluate_tree(tree, _make_roh_data())
            assert result.result == "MET"
        finally:
            _cleanup(c1, c2, c3)

    def test_or_min_required_not_met(self, llm_client):
        c1 = "_T_OR_4"
        c2 = "_T_OR_5"
        _register_temp(c1, _mock_evaluator(c1, "MET", "_t_or_ev4"))
        _register_temp(c2, _mock_evaluator(c2, "NOT_MET", "_t_or_ev5"))
        try:
            tree = CriteriaNodeDef(
                code="ROOT",
                text="root",
                kind="group",
                op="OR",
                min_required=2,
                children=(
                    CriteriaNodeDef(code=c1, text="c1", kind="criterion"),
                    CriteriaNodeDef(code=c2, text="c2", kind="criterion"),
                ),
            )
            result = CriteriaTreeEvaluator(llm_client).evaluate_tree(tree, _make_roh_data())
            assert result.result == "NOT_MET"
        finally:
            _cleanup(c1, c2)


class TestInputTypeMismatch:
    def test_raises_evaluator_input_mismatch(self, llm_client):
        code = "_T_MISMATCH_1"
        # Evaluator expects BaseReviewData (not LocusROHReviewData specifically — any subtype)
        # We want it to fail: pass a BaseReviewData where LocusROHReviewData expected.
        # Register an evaluator that requires LocusROHReviewData but pass BaseReviewData.
        ev_cls = _mock_evaluator(code, "MET", "_t_mismatch_ev1", input_cls=LocusROHReviewData)
        _register_temp(code, ev_cls)
        try:
            tree = CriteriaNodeDef(code=code, text="c", kind="criterion")
            wrong_data = BaseReviewData(dimension="ROH", review_context="INITIAL", case_id="test")
            with pytest.raises(EvaluatorInputMismatch):
                CriteriaTreeEvaluator(llm_client).evaluate_tree(tree, wrong_data)
        finally:
            _cleanup(code)


class TestRequiredFields:
    def test_insufficient_info_when_required_field_none(self, llm_client):
        code = "_T_REQ_1"

        class _ReqEv(BaseEvaluator):
            evaluator_id = "_t_req_ev1"
            version = 1
            input_type = LocusROHReviewData
            required_fields = ["suicidality"]

            def __init__(self, **kwargs):
                pass

            def evaluate(self, criterion_code, criterion_text, data) -> EvaluatorResult:
                return EvaluatorResult(result="MET", reasoning="should not reach")

        _register_temp(code, _ReqEv)
        try:
            data = _make_roh_data()  # suicidality is None
            tree = CriteriaNodeDef(code=code, text="c", kind="criterion")
            result = CriteriaTreeEvaluator(llm_client).evaluate_tree(tree, data)
            assert result.result == "INSUFFICIENT_INFO"
            assert "suicidality" in result.criterion_results[0].reasoning
        finally:
            _cleanup(code)

    def test_sibling_still_runs_when_one_insufficient(self, llm_client):
        c1 = "_T_REQ_SIB_1"
        c2 = "_T_REQ_SIB_2"

        class _ReqEv(BaseEvaluator):
            evaluator_id = "_t_req_sib_ev1"
            version = 1
            input_type = LocusROHReviewData
            required_fields = ["suicidality"]

            def __init__(self, **kwargs):
                pass

            def evaluate(self, criterion_code, criterion_text, data) -> EvaluatorResult:
                return EvaluatorResult(result="MET", reasoning="should not reach")

        _register_temp(c1, _ReqEv)
        _register_temp(c2, _mock_evaluator(c2, "MET", "_t_req_sib_ev2"))
        try:
            data = _make_roh_data()  # suicidality=None, c1 will short-circuit
            tree = CriteriaNodeDef(
                code="ROOT",
                text="root",
                kind="group",
                op="AND",
                children=(
                    CriteriaNodeDef(code=c1, text="c1", kind="criterion"),
                    CriteriaNodeDef(code=c2, text="c2", kind="criterion"),
                ),
            )
            result = CriteriaTreeEvaluator(llm_client).evaluate_tree(tree, data)
            assert len(result.criterion_results) == 2
            codes_and_results = {cr.code: cr.result for cr in result.criterion_results}
            assert codes_and_results[c1] == "INSUFFICIENT_INFO"
            assert codes_and_results[c2] == "MET"
        finally:
            _cleanup(c1, c2)

    def test_dotted_required_field_resolves(self, llm_client):
        """Dotted path 'psychosis_aggression.command_hallucinations' must resolve None correctly."""
        code = "_T_DOT_1"

        class _DotEv(BaseEvaluator):
            evaluator_id = "_t_dot_ev1"
            version = 1
            input_type = LocusROHReviewData
            required_fields = ["psychosis_aggression.command_hallucinations"]

            def __init__(self, **kwargs):
                pass

            def evaluate(self, criterion_code, criterion_text, data) -> EvaluatorResult:
                return EvaluatorResult(result="MET", reasoning="reached")

        _register_temp(code, _DotEv)
        try:
            from extraction_pipeline.contracts.roh.psychosis_aggression import (
                PsychosisAggressionOutput,
            )

            # command_hallucinations=None by default
            data = _make_roh_data(psychosis_aggression=PsychosisAggressionOutput())
            tree = CriteriaNodeDef(code=code, text="c", kind="criterion")
            result = CriteriaTreeEvaluator(llm_client).evaluate_tree(tree, data)
            assert result.result == "INSUFFICIENT_INFO"
        finally:
            _cleanup(code)


class TestUnmapped:
    def test_unmapped_criterion_returns_unmapped(self, llm_client):
        code = "_T_UNMAPPED_UNIQUE_99"
        _EVALUATOR_REGISTRY.pop(code, None)
        tree = CriteriaNodeDef(code=code, text="c", kind="criterion")
        result = CriteriaTreeEvaluator(llm_client).evaluate_tree(tree, _make_roh_data())
        assert result.result == "UNMAPPED"
        assert result.criterion_results[0].evaluator_id == ""
