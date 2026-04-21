from __future__ import annotations

import json
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, ClassVar, Generic, Literal, TypeVar

from pydantic import BaseModel

from review_enablement.schemas.review_data import BaseReviewData

if TYPE_CHECKING:
    from llm.client import LLMClient


@dataclass
class EvaluatorResult:
    result: Literal["MET", "NOT_MET", "INSUFFICIENT_INFO"]
    reasoning: str
    evidence_references: list[str] = field(default_factory=list)
    confidence: float | None = None


TReviewData = TypeVar("TReviewData", bound=BaseReviewData)


class BaseEvaluator(Generic[TReviewData], ABC):
    evaluator_id: ClassVar[str]
    version: ClassVar[int] = 1
    input_type: ClassVar[type[BaseReviewData]]
    required_fields: ClassVar[list[str]] = []

    def __init__(self, llm: LLMClient | None = None) -> None:
        self.llm = llm

    @classmethod
    def versioned_id(cls) -> str:
        return f"{cls.evaluator_id}@v{cls.version}"

    @abstractmethod
    def evaluate(
        self, criterion_code: str, criterion_text: str, data: TReviewData
    ) -> EvaluatorResult: ...


class _Judgment(BaseModel):
    result: Literal["MET", "NOT_MET", "INSUFFICIENT_INFO"]
    reasoning: str
    cited_evidence: list[str] = []
    confidence: float


class BaseLLMEvaluator(BaseEvaluator[TReviewData]):
    """Template-method base for LLM evaluators: subclasses set ``system_prompt``,
    ``cache_key_prefix``, and implement ``_subject(data)``. Override ``evaluate()``
    if you need a rule short-circuit before the LLM call."""

    llm: LLMClient  # narrowed from Optional; LLM evaluators require a client
    system_prompt: ClassVar[str]
    cache_key_prefix: ClassVar[str]
    judgment_schema: ClassVar[type[BaseModel]] = _Judgment

    @abstractmethod
    def _subject(self, data: TReviewData) -> BaseModel:
        """Return the data slice this evaluator operates on."""
        ...

    def evaluate(
        self, criterion_code: str, criterion_text: str, data: TReviewData
    ) -> EvaluatorResult:
        from llm.client import stable_hash
        from llm.schemas import LLMCall

        subject = self._subject(data)
        schema_def = json.dumps(self.judgment_schema.model_json_schema(), indent=2)
        user = (
            f"Criterion {criterion_code}: {criterion_text}\n\n"
            f"Extracted data:\n{subject.model_dump_json(indent=2)}\n\n"
            "Evaluate whether the criterion is MET, NOT_MET, or INSUFFICIENT_INFO.\n\n"
            f"Respond with JSON matching this schema:\n{schema_def}"
        )
        req = LLMCall(
            system=self.system_prompt,
            user=user,
            response_format="json",
            cache_key=f"{self.cache_key_prefix}/{stable_hash(subject)}",
        )
        judgment = self.llm.call_json(req, self.judgment_schema)
        return EvaluatorResult(
            result=judgment.result,
            reasoning=judgment.reasoning,
            evidence_references=judgment.cited_evidence,
            confidence=judgment.confidence,
        )
