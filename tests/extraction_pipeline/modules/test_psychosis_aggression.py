
from extraction_pipeline.contracts.roh.psychosis_aggression import PsychosisAggressionOutput
from extraction_pipeline.extraction.modules.psychosis_aggression import PsychosisAggressionModule
from extraction_pipeline.extraction.schemas import QuestionExtractionResult


def _make_results(ch_answer: str, agg_answer: str) -> list[QuestionExtractionResult]:
    return [
        QuestionExtractionResult(question_id="command_hallucinations", answer=ch_answer),
        QuestionExtractionResult(question_id="aggression_history", answer=agg_answer),
    ]


def test_post_process_with_command_hallucinations():
    results = _make_results(
        "Yes, patient reports command hallucinations directing harm to others. Cannot resist.",
        "No recent aggression documented.",
    )
    module = PsychosisAggressionModule()
    output = module.post_process(results)
    assert isinstance(output, PsychosisAggressionOutput)
    assert output.command_hallucinations is not None
    assert output.command_hallucinations.present is True


def test_post_process_with_aggression():
    results = _make_results(
        "No command hallucinations.",
        "Yes, patient had recent verbal aggression during current episode.",
    )
    module = PsychosisAggressionModule()
    output = module.post_process(results)
    assert isinstance(output, PsychosisAggressionOutput)
    assert output.aggression is not None
    assert output.aggression.recent_incidents is True


def test_post_process_neither_present():
    results = _make_results(
        "No command hallucinations documented.",
        "No recent aggression or dangerous behavior.",
    )
    module = PsychosisAggressionModule()
    output = module.post_process(results)
    assert isinstance(output, PsychosisAggressionOutput)
    # Module always produces non-None sub-fields; present=False when nothing documented.
    assert output.command_hallucinations is not None
    assert output.command_hallucinations.present is False
    assert output.aggression is not None
    assert output.aggression.recent_incidents is False


def test_model_dump_round_trip():
    results = _make_results(
        "Yes, command hallucinations present directing harm to others.",
        "Yes, verbal aggression during current episode.",
    )
    module = PsychosisAggressionModule()
    output = module.post_process(results)
    assert output is not None
    dumped = output.model_dump()
    reloaded = PsychosisAggressionOutput.model_validate(dumped)
    assert (reloaded.command_hallucinations is not None) == (
        output.command_hallucinations is not None
    )


def test_output_schema_is_psychosis_aggression_output():
    assert PsychosisAggressionModule.output_schema is PsychosisAggressionOutput
