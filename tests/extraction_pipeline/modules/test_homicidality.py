from unittest.mock import MagicMock

from extraction_pipeline.contracts.roh.homicidality import (
    HomicidalIdeation,
    HomicidalityOutput,
)
from extraction_pipeline.extraction.modules.homicidality import HomicidalityModule


def _mock_llm(output: HomicidalityOutput) -> MagicMock:
    mock = MagicMock()
    mock.call_json.return_value = output
    return mock


def test_structured_extract_with_active_hi():
    output = HomicidalityOutput(
        ideation=HomicidalIdeation(present=True, target="family member", intent=True),
        denied_explicitly=False,
    )
    mock_llm = _mock_llm(output)
    module = HomicidalityModule()
    result = module.extract("some clinical note", mock_llm)
    assert result.output is not None
    assert result.output.ideation is not None
    assert result.output.ideation.present is True
    mock_llm.call_json.assert_called_once()


def test_structured_extract_denied():
    output = HomicidalityOutput(ideation=None, denied_explicitly=True)
    mock_llm = _mock_llm(output)
    module = HomicidalityModule()
    result = module.extract("some clinical note", mock_llm)
    assert result.output is not None
    assert result.output.denied_explicitly is True


def test_model_dump_round_trip():
    output = HomicidalityOutput(
        ideation=HomicidalIdeation(present=True, target="family member"),
        denied_explicitly=False,
    )
    dumped = output.model_dump()
    reloaded = HomicidalityOutput.model_validate(dumped)
    assert reloaded.ideation is not None
    assert reloaded.ideation.present == output.ideation.present


def test_output_schema_is_homicidality_output():
    assert HomicidalityModule.output_schema is HomicidalityOutput
