
from extraction_pipeline.contracts.roh.homicidality import HomicidalityOutput
from extraction_pipeline.extraction.modules.homicidality import HomicidalityModule
from extraction_pipeline.extraction.schemas import QuestionExtractionResult


def _make_results(hi_answer: str, denial_answer: str = "") -> list[QuestionExtractionResult]:
    return [
        QuestionExtractionResult(question_id="hi_present", answer=hi_answer),
        QuestionExtractionResult(question_id="hi_denial", answer=denial_answer),
    ]


def test_post_process_with_active_hi():
    results = _make_results("Yes, patient endorses homicidal ideation with a specific target.")
    module = HomicidalityModule()
    output = module.post_process(results)
    assert isinstance(output, HomicidalityOutput)
    assert output.ideation is not None
    assert output.ideation.present is True


def test_post_process_denied():
    results = _make_results("No homicidal ideation.", "Yes, patient denies HI.")
    module = HomicidalityModule()
    output = module.post_process(results)
    assert isinstance(output, HomicidalityOutput)
    assert output.denied_explicitly is True


def test_model_dump_round_trip():
    results = _make_results("Yes, patient reports homicidal ideation toward a family member.")
    module = HomicidalityModule()
    output = module.post_process(results)
    assert output is not None
    dumped = output.model_dump()
    reloaded = HomicidalityOutput.model_validate(dumped)
    assert reloaded.ideation is not None
    assert reloaded.ideation.present == output.ideation.present


def test_output_schema_is_homicidality_output():
    assert HomicidalityModule.output_schema is HomicidalityOutput
