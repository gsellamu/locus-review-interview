import pytest
from pydantic import BaseModel, ValidationError

from extraction_pipeline.extraction.base import BaseExtractionModule, EmptyOutput
from extraction_pipeline.extraction.schemas import QuestionDefinition


class _ConcreteOutput(BaseModel):
    value: str


class _ConcreteModule(BaseExtractionModule[_ConcreteOutput]):
    module_id = "_test_concrete"
    module_name = "Test Concrete"
    questions = [QuestionDefinition(question_id="q1", question="Test question?")]

    def post_process(self, question_results):
        return _ConcreteOutput(value="ok")


class _GenericSubModule(BaseExtractionModule):
    module_id = "_test_generic"
    module_name = "Test Generic"
    questions = []

    def post_process(self, question_results):
        return None


def test_concrete_output_schema_resolved():
    assert _ConcreteModule.output_schema is _ConcreteOutput


def test_generic_subclass_falls_back_to_empty_output():
    # A subclass that doesn't parameterize TModuleOutput falls back to EmptyOutput
    assert _GenericSubModule.output_schema is EmptyOutput


def test_empty_output_is_frozen():
    output = EmptyOutput()
    with pytest.raises(ValidationError):
        output.new_field = "x"  # type: ignore[attr-defined]


def test_empty_output_is_basemodel_subclass():
    assert issubclass(EmptyOutput, BaseModel)


def test_output_schema_is_always_basemodel_subclass():
    assert issubclass(_ConcreteModule.output_schema, BaseModel)
    assert issubclass(_GenericSubModule.output_schema, BaseModel)
