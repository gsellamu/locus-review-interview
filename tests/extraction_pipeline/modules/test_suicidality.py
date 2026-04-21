from unittest.mock import MagicMock

import pytest
from pydantic import ValidationError

from extraction_pipeline.contracts.roh.suicidality import (
    SuicidalIdeation,
    SuicidalityOutput,
)
from extraction_pipeline.extraction.modules.suicidality import SuicidalityModule


def _mock_llm(output: SuicidalityOutput) -> MagicMock:
    mock = MagicMock()
    mock.call_json.return_value = output
    return mock


def test_structured_extract_with_active_si():
    output = SuicidalityOutput(
        ideation=SuicidalIdeation(
            present=True, intent=True, means_available=True,
            plan="overdose on medication",
        ),
        denied_explicitly=False,
    )
    mock_llm = _mock_llm(output)
    module = SuicidalityModule()
    result = module.extract("some clinical note", mock_llm)
    assert result.output is not None
    assert result.output.ideation is not None
    assert result.output.ideation.present is True
    assert result.output.denied_explicitly is False
    mock_llm.call_json.assert_called_once()


def test_structured_extract_with_denial():
    output = SuicidalityOutput(ideation=None, denied_explicitly=True)
    mock_llm = _mock_llm(output)
    module = SuicidalityModule()
    result = module.extract("some clinical note", mock_llm)
    assert result.output is not None
    assert result.output.denied_explicitly is True


def test_structured_extract_no_si_no_denial():
    output = SuicidalityOutput(ideation=None, denied_explicitly=False)
    mock_llm = _mock_llm(output)
    module = SuicidalityModule()
    result = module.extract("some clinical note", mock_llm)
    assert result.output is not None
    assert result.output.ideation is None
    assert result.output.denied_explicitly is False


def test_model_dump_and_validate_round_trip():
    output = SuicidalityOutput(
        ideation=SuicidalIdeation(present=True, means_available=True),
        denied_explicitly=False,
    )
    dumped = output.model_dump()
    reloaded = SuicidalityOutput.model_validate(dumped)
    assert reloaded.ideation is not None
    assert reloaded.ideation.present == output.ideation.present


def test_schema_drift_raises_validation_error():
    corrupted = {"ideation": {"present": "not_a_bool"}, "denied_explicitly": False}
    with pytest.raises(ValidationError):
        SuicidalityOutput.model_validate(corrupted)


def test_output_schema_is_suicidality_output():
    assert SuicidalityModule.output_schema is SuicidalityOutput
