from unittest.mock import MagicMock

from extraction_pipeline.contracts.roh.psychosis_aggression import (
    AggressionHistory,
    CommandHallucinations,
    PsychosisAggressionOutput,
)
from extraction_pipeline.extraction.modules.psychosis_aggression import (
    PsychosisAggressionModule,
)


def _mock_llm(output: PsychosisAggressionOutput) -> MagicMock:
    mock = MagicMock()
    mock.call_json.return_value = output
    return mock


def test_structured_extract_with_command_hallucinations():
    output = PsychosisAggressionOutput(
        command_hallucinations=CommandHallucinations(
            present=True, directs_harm_to_others=True, patient_can_resist=False,
        ),
        aggression=AggressionHistory(recent_incidents=False),
    )
    mock_llm = _mock_llm(output)
    module = PsychosisAggressionModule()
    result = module.extract("some clinical note", mock_llm)
    assert result.output is not None
    assert result.output.command_hallucinations is not None
    assert result.output.command_hallucinations.present is True
    mock_llm.call_json.assert_called_once()


def test_structured_extract_with_aggression():
    output = PsychosisAggressionOutput(
        command_hallucinations=CommandHallucinations(present=False),
        aggression=AggressionHistory(
            recent_incidents=True, severity="verbal", timeframe="current_episode",
        ),
    )
    mock_llm = _mock_llm(output)
    module = PsychosisAggressionModule()
    result = module.extract("some clinical note", mock_llm)
    assert result.output is not None
    assert result.output.aggression is not None
    assert result.output.aggression.recent_incidents is True


def test_structured_extract_neither_present():
    output = PsychosisAggressionOutput(
        command_hallucinations=CommandHallucinations(present=False),
        aggression=AggressionHistory(recent_incidents=False),
    )
    mock_llm = _mock_llm(output)
    module = PsychosisAggressionModule()
    result = module.extract("some clinical note", mock_llm)
    assert result.output is not None
    assert result.output.command_hallucinations.present is False
    assert result.output.aggression.recent_incidents is False


def test_model_dump_round_trip():
    output = PsychosisAggressionOutput(
        command_hallucinations=CommandHallucinations(
            present=True, directs_harm_to_others=True,
        ),
        aggression=AggressionHistory(
            recent_incidents=True, severity="verbal", timeframe="current_episode",
        ),
    )
    dumped = output.model_dump()
    reloaded = PsychosisAggressionOutput.model_validate(dumped)
    assert (reloaded.command_hallucinations is not None) == (
        output.command_hallucinations is not None
    )


def test_output_schema_is_psychosis_aggression_output():
    assert PsychosisAggressionModule.output_schema is PsychosisAggressionOutput
