
from extraction_pipeline.contracts.roh.self_care_judgment import SelfCareJudgmentOutput
from extraction_pipeline.extraction.modules.self_care_judgment import SelfCareJudgmentModule
from extraction_pipeline.extraction.schemas import QuestionExtractionResult


def _make_results(sc_answer: str, ij_answer: str) -> list[QuestionExtractionResult]:
    return [
        QuestionExtractionResult(question_id="self_care", answer=sc_answer),
        QuestionExtractionResult(question_id="insight_judgment", answer=ij_answer),
    ]


def test_post_process_intact():
    results = _make_results(
        "Yes, patient can meet basic needs independently.",
        "Insight intact. Judgment intact. Impulse control intact.",
    )
    module = SelfCareJudgmentModule()
    output = module.post_process(results)
    assert isinstance(output, SelfCareJudgmentOutput)
    assert output.can_meet_basic_needs is True
    assert output.insight == "intact"
    assert output.judgment == "intact"
    assert output.impulse_control == "intact"


def test_post_process_impaired():
    results = _make_results(
        "No, patient unable to care for self.",
        "Insight absent. Judgment severely impaired. Impulse control severely impaired.",
    )
    module = SelfCareJudgmentModule()
    output = module.post_process(results)
    assert isinstance(output, SelfCareJudgmentOutput)
    assert output.can_meet_basic_needs is False
    assert output.insight == "absent"
    assert output.judgment == "severely_impaired"
    assert output.impulse_control == "severely_impaired"


def test_post_process_limited():
    results = _make_results(
        "Unknown self-care capacity.",
        "Limited insight. Limited judgment. Limited impulse control.",
    )
    module = SelfCareJudgmentModule()
    output = module.post_process(results)
    assert isinstance(output, SelfCareJudgmentOutput)
    assert output.insight == "limited"
    assert output.judgment == "limited"
    assert output.impulse_control == "limited"


def test_model_dump_round_trip():
    results = _make_results(
        "Yes, patient can meet basic needs.",
        "Insight intact. Judgment intact. Impulse control intact.",
    )
    module = SelfCareJudgmentModule()
    output = module.post_process(results)
    assert output is not None
    dumped = output.model_dump()
    reloaded = SelfCareJudgmentOutput.model_validate(dumped)
    assert reloaded.can_meet_basic_needs == output.can_meet_basic_needs
    assert reloaded.insight == output.insight


def test_output_schema_is_self_care_judgment_output():
    assert SelfCareJudgmentModule.output_schema is SelfCareJudgmentOutput
