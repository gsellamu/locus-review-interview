from unittest.mock import MagicMock

from extraction_pipeline.contracts.roh.self_harm_history import (
    PastAttempt,
    SelfHarmHistoryOutput,
)
from extraction_pipeline.extraction.modules.self_harm_history import SelfHarmHistoryModule


def _mock_llm(output: SelfHarmHistoryOutput) -> MagicMock:
    mock = MagicMock()
    mock.call_json.return_value = output
    return mock


def test_structured_extract_with_attempts():
    output = SelfHarmHistoryOutput(
        any_lifetime_attempts=True,
        attempts=[
            PastAttempt(
                method="overdose",
                days_ago=180,
                lethality="moderate",
                required_medical_care=True,
            )
        ],
        denied_explicitly=False,
    )
    mock_llm = _mock_llm(output)
    module = SelfHarmHistoryModule()
    result = module.extract("some clinical note", mock_llm)
    assert result.output is not None
    assert result.output.any_lifetime_attempts is True
    assert len(result.output.attempts) >= 1
    mock_llm.call_json.assert_called_once()


def test_structured_extract_denied():
    output = SelfHarmHistoryOutput(
        any_lifetime_attempts=False,
        denied_explicitly=True,
    )
    mock_llm = _mock_llm(output)
    module = SelfHarmHistoryModule()
    result = module.extract("some clinical note", mock_llm)
    assert result.output is not None
    assert result.output.denied_explicitly is True
    assert result.output.any_lifetime_attempts is False


def test_model_dump_round_trip():
    output = SelfHarmHistoryOutput(
        any_lifetime_attempts=True,
        attempts=[PastAttempt(method="overdose", required_medical_care=True)],
        denied_explicitly=False,
    )
    dumped = output.model_dump()
    reloaded = SelfHarmHistoryOutput.model_validate(dumped)
    assert reloaded.any_lifetime_attempts == output.any_lifetime_attempts


def test_output_schema_is_self_harm_history_output():
    assert SelfHarmHistoryModule.output_schema is SelfHarmHistoryOutput
