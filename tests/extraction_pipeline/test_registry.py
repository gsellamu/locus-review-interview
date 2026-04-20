import pytest
from pydantic import BaseModel

import extraction_pipeline.extraction.modules  # noqa: F401 — triggers registration
from extraction_pipeline.extraction.registry import all_modules, register_module


def test_all_modules_returns_five():
    modules = all_modules()
    assert len(modules) == 5


def test_all_module_ids_unique():
    modules = all_modules()
    ids = [m.module_id for m in modules]
    assert len(ids) == len(set(ids))


def test_every_output_schema_is_basemodel_subclass():
    for module_cls in all_modules():
        assert issubclass(module_cls.output_schema, BaseModel), (
            f"{module_cls.module_id}.output_schema is not a BaseModel subclass"
        )


def test_every_output_schema_is_not_none():
    for module_cls in all_modules():
        assert module_cls.output_schema is not None, f"{module_cls.module_id}.output_schema is None"


def test_duplicate_module_id_raises():
    from pydantic import BaseModel

    from extraction_pipeline.extraction.base import BaseExtractionModule

    class _DupOutput(BaseModel):
        pass

    with pytest.raises(ValueError, match="Duplicate module_id"):

        @register_module
        class _DupModule(BaseExtractionModule[_DupOutput]):
            module_id = "suicidality"  # already registered
            module_name = "Duplicate"
            questions = []

            def post_process(self, question_results):
                return None
