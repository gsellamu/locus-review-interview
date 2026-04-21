from pydantic import BaseModel

from extraction_pipeline.extraction.base import BaseExtractionModule
from extraction_pipeline.extraction.schemas import QuestionDefinition


class _ConcreteOutput(BaseModel):
    value: str


class _ConcreteModule(BaseExtractionModule[_ConcreteOutput]):
    module_id = "_test_concrete"
    module_name = "Test Concrete"
    questions = [QuestionDefinition(question_id="q1", question="Test question?")]

    def get_system_prompt(self) -> str:
        return "Test system prompt."


def test_concrete_output_schema_resolved():
    assert _ConcreteModule.output_schema is _ConcreteOutput


def test_output_schema_is_always_basemodel_subclass():
    assert issubclass(_ConcreteModule.output_schema, BaseModel)
