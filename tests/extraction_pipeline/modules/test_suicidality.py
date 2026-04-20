import pytest
from pydantic import ValidationError

from extraction_pipeline.contracts.roh.suicidality import SuicidalityOutput
from extraction_pipeline.extraction.modules.suicidality import SuicidalityModule
from extraction_pipeline.extraction.schemas import QuestionExtractionResult


def _make_results(si_answer: str, denial_answer: str = "") -> list[QuestionExtractionResult]:
    return [
        QuestionExtractionResult(question_id="si_present", answer=si_answer),
        QuestionExtractionResult(question_id="si_denial", answer=denial_answer),
    ]


def test_post_process_with_active_si():
    results = _make_results("Yes, patient reports active suicidal ideation with intent to act.")
    module = SuicidalityModule()
    output = module.post_process(results)
    assert isinstance(output, SuicidalityOutput)
    assert output.ideation is not None
    assert output.ideation.present is True
    assert output.denied_explicitly is False


def test_post_process_with_denial():
    results = _make_results(
        "No suicidal ideation documented.",
        "Yes, patient explicitly denies SI.",
    )
    module = SuicidalityModule()
    output = module.post_process(results)
    assert isinstance(output, SuicidalityOutput)
    assert output.denied_explicitly is True


def test_post_process_no_si_no_denial():
    results = _make_results("No suicidal ideation present.", "")
    module = SuicidalityModule()
    output = module.post_process(results)
    assert isinstance(output, SuicidalityOutput)
    assert output.ideation is None
    assert output.denied_explicitly is False


def test_model_dump_and_validate_round_trip():
    results = _make_results("Yes, patient reports active suicidal ideation, means available.")
    module = SuicidalityModule()
    output = module.post_process(results)
    assert output is not None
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
