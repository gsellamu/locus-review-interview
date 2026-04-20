from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Literal

from review_enablement.evaluation.registry import get_evaluator
from review_enablement.guidelines.nodes import CriteriaNodeDef
from review_enablement.schemas.review_data import BaseReviewData

if TYPE_CHECKING:
    from llm.client import LLMClient


class EvaluatorInputMismatch(Exception):
    pass


@dataclass
class CriterionResult:
    code: str
    text: str
    result: Literal["MET", "NOT_MET", "INSUFFICIENT_INFO", "UNMAPPED"]
    evaluator_id: str = ""
    reasoning: str = ""
    evidence_references: list[str] = field(default_factory=list)
    confidence: float | None = None


@dataclass
class TreeEvaluationResult:
    result: Literal["MET", "NOT_MET", "INSUFFICIENT_INFO", "UNMAPPED"]
    criterion_results: list[CriterionResult] = field(default_factory=list)
    reasoning: str = ""


def _resolve_dotted(data: object, path: str) -> object:
    """Traverse dotted attribute path, transparently resolving @computed_field."""
    for part in path.split("."):
        if data is None:
            return None
        data = getattr(data, part, None)
    return data


def _check_required_fields(data: BaseReviewData, required_fields: list[str]) -> list[str]:
    missing = []
    for path in required_fields:
        if _resolve_dotted(data, path) is None:
            missing.append(path)
    return missing


def _combine(
    node: CriteriaNodeDef, child_results: list[TreeEvaluationResult]
) -> TreeEvaluationResult:
    all_criterion = []
    for cr in child_results:
        all_criterion.extend(cr.criterion_results)

    results = [cr.result for cr in child_results]

    if node.op == "AND":
        if any(r == "NOT_MET" for r in results):
            combined = "NOT_MET"
        elif any(r == "INSUFFICIENT_INFO" for r in results):
            combined = "INSUFFICIENT_INFO"
        elif any(r == "UNMAPPED" for r in results):
            combined = "UNMAPPED"
        else:
            combined = "MET"
    elif node.op == "OR":
        min_req = node.min_required or 1
        met_count = sum(1 for r in results if r == "MET")
        if met_count >= min_req:
            combined = "MET"
        elif any(r == "NOT_MET" for r in results):
            combined = "NOT_MET"
        elif any(r == "INSUFFICIENT_INFO" for r in results):
            combined = "INSUFFICIENT_INFO"
        else:
            combined = "UNMAPPED"
    else:
        combined = "UNMAPPED"

    return TreeEvaluationResult(result=combined, criterion_results=all_criterion)


class CriteriaTreeEvaluator:
    def __init__(self, llm: LLMClient) -> None:
        self.llm = llm

    def evaluate_tree(self, root: CriteriaNodeDef, data: BaseReviewData) -> TreeEvaluationResult:
        if root.is_criterion:
            cr = self._evaluate_criterion(root, data)
            return TreeEvaluationResult(
                result=cr.result, criterion_results=[cr], reasoning=cr.reasoning
            )
        child_results = [self.evaluate_tree(c, data) for c in root.children]
        return _combine(root, child_results)

    def _evaluate_criterion(self, node: CriteriaNodeDef, data: BaseReviewData) -> CriterionResult:
        evaluator_cls = get_evaluator(node.code)
        if evaluator_cls is None:
            return CriterionResult(
                code=node.code,
                text=node.text,
                result="UNMAPPED",
                reasoning=f"No evaluator registered for criterion {node.code}",
            )

        if not isinstance(data, evaluator_cls.input_type):
            raise EvaluatorInputMismatch(
                f"{evaluator_cls.evaluator_id} requires "
                f"{evaluator_cls.input_type.__name__}, got {type(data).__name__} "
                f"(criterion {node.code})"
            )

        missing = _check_required_fields(data, evaluator_cls.required_fields)
        if missing:
            paths = ", ".join(missing)
            return CriterionResult(
                code=node.code,
                text=node.text,
                result="INSUFFICIENT_INFO",
                evaluator_id=evaluator_cls.versioned_id(),
                reasoning=f"Required field(s) not available: {paths}",
            )

        ev_result = evaluator_cls(llm=self.llm).evaluate(node.code, node.text, data)
        return CriterionResult(
            code=node.code,
            text=node.text,
            result=ev_result.result,
            evaluator_id=evaluator_cls.versioned_id(),
            reasoning=ev_result.reasoning,
            evidence_references=ev_result.evidence_references,
            confidence=ev_result.confidence,
        )
