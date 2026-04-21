from unittest.mock import MagicMock

from extraction_pipeline.contracts.roh.self_care_judgment import SelfCareJudgmentOutput
from extraction_pipeline.extraction.modules.self_care_judgment import SelfCareJudgmentModule


def _mock_llm(output: SelfCareJudgmentOutput) -> MagicMock:
    mock = MagicMock()
    mock.call_json.return_value = output
    return mock


def test_structured_extract_intact():
    output = SelfCareJudgmentOutput(
        can_meet_basic_needs=True,
        insight="intact",
        judgment="intact",
        impulse_control="intact",
    )
    mock_llm = _mock_llm(output)
    module = SelfCareJudgmentModule()
    result = module.extract("some clinical note", mock_llm)
    assert result.output is not None
    assert result.output.can_meet_basic_needs is True
    assert result.output.insight == "intact"
    assert result.output.judgment == "intact"
    assert result.output.impulse_control == "intact"
    mock_llm.call_json.assert_called_once()


def test_structured_extract_impaired():
    output = SelfCareJudgmentOutput(
        can_meet_basic_needs=False,
        insight="absent",
        judgment="severely_impaired",
        impulse_control="severely_impaired",
    )
    mock_llm = _mock_llm(output)
    module = SelfCareJudgmentModule()
    result = module.extract("some clinical note", mock_llm)
    assert result.output is not None
    assert result.output.can_meet_basic_needs is False
    assert result.output.insight == "absent"
    assert result.output.judgment == "severely_impaired"
    assert result.output.impulse_control == "severely_impaired"


def test_structured_extract_limited():
    output = SelfCareJudgmentOutput(
        can_meet_basic_needs=None,
        insight="limited",
        judgment="limited",
        impulse_control="limited",
    )
    mock_llm = _mock_llm(output)
    module = SelfCareJudgmentModule()
    result = module.extract("some clinical note", mock_llm)
    assert result.output is not None
    assert result.output.insight == "limited"
    assert result.output.judgment == "limited"
    assert result.output.impulse_control == "limited"


def test_model_dump_round_trip():
    output = SelfCareJudgmentOutput(
        can_meet_basic_needs=True,
        insight="intact",
        judgment="intact",
        impulse_control="intact",
    )
    dumped = output.model_dump()
    reloaded = SelfCareJudgmentOutput.model_validate(dumped)
    assert reloaded.can_meet_basic_needs == output.can_meet_basic_needs
    assert reloaded.insight == output.insight


def test_output_schema_is_self_care_judgment_output():
    assert SelfCareJudgmentModule.output_schema is SelfCareJudgmentOutput
