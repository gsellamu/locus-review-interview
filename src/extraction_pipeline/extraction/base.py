from __future__ import annotations

import hashlib
import time
from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, ClassVar, Generic, TypeVar, get_args, get_origin

from pydantic import BaseModel, ConfigDict

if TYPE_CHECKING:
    from llm.client import LLMClient

from extraction_pipeline.extraction.schemas import (
    ModuleExtractionResult,
    QuestionDefinition,
    QuestionExtractionResult,
)

TModuleOutput = TypeVar("TModuleOutput", bound=BaseModel)


class EmptyOutput(BaseModel):
    """Sentinel for evidence-only extraction modules — no structured fields."""

    model_config = ConfigDict(frozen=True)


class BaseExtractionModule(ABC, Generic[TModuleOutput]):
    module_id: ClassVar[str]
    module_name: ClassVar[str]
    questions: ClassVar[list[QuestionDefinition]]
    output_schema: ClassVar[type[BaseModel]]

    def __init_subclass__(cls, **kwargs: object) -> None:
        super().__init_subclass__(**kwargs)

        resolved: type[BaseModel] | None = None
        for base in getattr(cls, "__orig_bases__", ()):
            origin = get_origin(base)
            if origin is None:
                continue
            # Check if origin is BaseExtractionModule or a subclass
            try:
                if not (
                    origin is BaseExtractionModule
                    or (isinstance(origin, type) and issubclass(origin, BaseExtractionModule))
                ):
                    continue
            except TypeError:
                continue
            args = get_args(base)
            if not args:
                continue
            arg = args[0]
            # If the arg is still a TypeVar, the subclass is itself generic — fall back
            if isinstance(arg, TypeVar):
                resolved = EmptyOutput
            elif isinstance(arg, type) and issubclass(arg, BaseModel):
                resolved = arg
            break

        if resolved is not None:
            cls.output_schema = resolved
        elif not hasattr(cls, "output_schema"):
            cls.output_schema = EmptyOutput

    def get_system_prompt(self) -> str:
        questions_text = "\n".join(f"- {q.question_id}: {q.question}" for q in self.questions)
        return (
            f"You are a clinical information extractor for the {self.module_name} domain.\n"
            f"Answer each question based solely on the provided clinical note.\n"
            f"Questions:\n{questions_text}"
        )

    def get_user_prompt(self, note_text: str) -> str:
        return f"Clinical note:\n\n{note_text}"

    def extract(self, note_text: str, llm: LLMClient) -> ModuleExtractionResult:
        from llm.schemas import LLMCall

        start = time.monotonic()
        errors: list[str] = []
        question_results: list[QuestionExtractionResult] = []

        system = self.get_system_prompt()
        user = self.get_user_prompt(note_text)

        from llm.client import stable_hash

        note_hash = stable_hash(note_text)
        for q in self.questions:
            q_user = f"{user}\n\nQuestion ({q.question_id}): {q.question}"
            prompt_hash = hashlib.sha256((system + q.question).encode()).hexdigest()[:8]
            try:
                resp = llm.call(
                    LLMCall(
                        system=system,
                        user=q_user,
                        cache_key=f"extraction/{self.module_id}/{note_hash}/{prompt_hash}/{q.question_id}",
                    )
                )
                question_results.append(
                    QuestionExtractionResult(
                        question_id=q.question_id,
                        answer=resp.text,
                    )
                )
            except Exception as exc:
                if q.required:
                    errors.append(f"{q.question_id}: {exc}")
                question_results.append(
                    QuestionExtractionResult(
                        question_id=q.question_id,
                        answer=None,
                        error=str(exc),
                    )
                )

        output = None
        if not errors:
            try:
                output = self.post_process(question_results)
            except Exception as exc:
                errors.append(f"post_process: {exc}")

        elapsed = time.monotonic() - start
        return ModuleExtractionResult(
            module_id=self.module_id,
            question_results=question_results,
            output=output,
            errors=errors,
            processing_time_seconds=elapsed,
        )

    @abstractmethod
    def post_process(
        self, question_results: list[QuestionExtractionResult]
    ) -> TModuleOutput | None:
        """Fold question-level results into the module's typed output."""
