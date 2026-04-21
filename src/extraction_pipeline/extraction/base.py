from __future__ import annotations

import hashlib
import json
import time
from abc import ABC
from typing import TYPE_CHECKING, ClassVar, Generic, TypeVar, get_args, get_origin

from pydantic import BaseModel

if TYPE_CHECKING:
    from llm.client import LLMClient

from extraction_pipeline.extraction.schemas import (
    ModuleExtractionResult,
    QuestionDefinition,
)

TModuleOutput = TypeVar("TModuleOutput", bound=BaseModel)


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
            if isinstance(arg, TypeVar):
                continue
            elif isinstance(arg, type) and issubclass(arg, BaseModel):
                resolved = arg
            break

        if resolved is not None:
            cls.output_schema = resolved

    def get_system_prompt(self) -> str:
        questions_text = "\n".join(f"- {q.question_id}: {q.question}" for q in self.questions)
        return (
            f"You are a clinical information extractor for the {self.module_name} domain.\n"
            f"Answer each question based solely on the provided clinical note.\n"
            f"Questions:\n{questions_text}"
        )

    def extract(self, note_text: str, llm: LLMClient) -> ModuleExtractionResult:
        """Single-call structured extraction using ``call_json`` + ``output_schema``.

        Builds one prompt from the module's questions and clinical note, then
        validates the LLM response against the typed output contract directly.
        """
        from llm.client import stable_hash
        from llm.schemas import LLMCall

        start = time.monotonic()
        system = self.get_system_prompt()
        questions_block = "\n".join(
            f"- {q.question_id}: {q.question}" for q in self.questions
        )
        schema_json = json.dumps(self.output_schema.model_json_schema(), indent=2)
        user = (
            f"Clinical note:\n\n{note_text}\n\n"
            f"Answer these questions:\n{questions_block}\n\n"
            f"Respond with JSON matching this schema:\n{schema_json}"
        )
        note_hash = stable_hash(note_text)
        prompt_hash = hashlib.sha256(
            (system + questions_block).encode()
        ).hexdigest()[:8]
        req = LLMCall(
            system=system,
            user=user,
            response_format="json",
            cache_key=f"extraction/{self.module_id}/{note_hash}/{prompt_hash}/structured",
        )
        try:
            output = llm.call_json(req, self.output_schema)
            elapsed = time.monotonic() - start
            return ModuleExtractionResult(
                module_id=self.module_id,
                output=output,
                processing_time_seconds=elapsed,
            )
        except Exception as exc:
            elapsed = time.monotonic() - start
            return ModuleExtractionResult(
                module_id=self.module_id,
                errors=[f"structured_extract: {exc}"],
                processing_time_seconds=elapsed,
            )
