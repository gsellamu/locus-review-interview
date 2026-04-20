
from extraction_pipeline.contracts.roh.self_harm_history import SelfHarmHistoryOutput
from extraction_pipeline.extraction.modules.self_harm_history import SelfHarmHistoryModule
from extraction_pipeline.extraction.schemas import QuestionExtractionResult


def _make_results(attempts_answer: str, denial_answer: str = "") -> list[QuestionExtractionResult]:
    return [
        QuestionExtractionResult(question_id="attempts_present", answer=attempts_answer),
        QuestionExtractionResult(question_id="attempts_denial", answer=denial_answer),
    ]


def test_post_process_with_attempts():
    results = _make_results(
        "Yes, patient has one prior suicide attempt by overdose approximately 6 months ago."
    )
    module = SelfHarmHistoryModule()
    output = module.post_process(results)
    assert isinstance(output, SelfHarmHistoryOutput)
    assert output.any_lifetime_attempts is True
    assert len(output.attempts) >= 1


def test_post_process_denied():
    results = _make_results("No prior attempts.", "Yes, patient denies any history of attempts.")
    module = SelfHarmHistoryModule()
    output = module.post_process(results)
    assert isinstance(output, SelfHarmHistoryOutput)
    assert output.denied_explicitly is True
    assert output.any_lifetime_attempts is False


def test_model_dump_round_trip():
    results = _make_results("Yes, one attempt last year by overdose, required hospitalization.")
    module = SelfHarmHistoryModule()
    output = module.post_process(results)
    assert output is not None
    dumped = output.model_dump()
    reloaded = SelfHarmHistoryOutput.model_validate(dumped)
    assert reloaded.any_lifetime_attempts == output.any_lifetime_attempts


def test_output_schema_is_self_harm_history_output():
    assert SelfHarmHistoryModule.output_schema is SelfHarmHistoryOutput
