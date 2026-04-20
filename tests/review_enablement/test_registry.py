"""Evaluator registry: uniqueness and duplicate detection."""

import pytest


def test_all_evaluators_have_unique_evaluator_ids():
    import review_enablement.evaluation.evaluators  # noqa: F401 trigger registration
    from review_enablement.evaluation.registry import all_evaluators

    evaluators = all_evaluators()
    ids = [cls.evaluator_id for cls in evaluators]
    assert len(ids) == len(set(ids)), f"Duplicate evaluator_id found: {ids}"


def test_all_7_roh_criteria_registered():
    import review_enablement.evaluation.evaluators  # noqa: F401
    from review_enablement.evaluation.registry import _EVALUATOR_REGISTRY

    expected = {"ROH-1", "ROH-2", "ROH-3", "ROH-4", "ROH-5", "ROH-6", "ROH-7"}
    assert expected.issubset(set(_EVALUATOR_REGISTRY.keys()))


def test_duplicate_criterion_code_raises():
    from review_enablement.evaluation.base import BaseEvaluator, EvaluatorResult
    from review_enablement.evaluation.registry import _EVALUATOR_REGISTRY, register_evaluator
    from review_enablement.schemas.review_data import BaseReviewData

    # Use a code that doesn't exist yet to avoid polluting the real registry
    test_code = "_TEST_DUPLICATE_XYZ"

    @register_evaluator(test_code)
    class _Ev1(BaseEvaluator):
        evaluator_id = "_test_ev1"
        input_type = BaseReviewData

        def __init__(self, **kwargs):
            pass

        def evaluate(self, code, text, data) -> EvaluatorResult:
            return EvaluatorResult(result="MET", reasoning="test")

    with pytest.raises(ValueError, match="Duplicate evaluator"):

        @register_evaluator(test_code)
        class _Ev2(BaseEvaluator):
            evaluator_id = "_test_ev2"
            input_type = BaseReviewData

            def __init__(self, **kwargs):
                pass

            def evaluate(self, code, text, data) -> EvaluatorResult:
                return EvaluatorResult(result="MET", reasoning="test")

    # Clean up test code so it doesn't pollute other tests
    _EVALUATOR_REGISTRY.pop(test_code, None)
