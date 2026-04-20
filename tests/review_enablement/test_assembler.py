"""Assembler: happy path, missing-field provenance, ValidationError on corrupted data."""

import pytest

import extraction_pipeline.extraction.modules  # noqa: F401 trigger module registration


@pytest.mark.django_db
def test_assembler_happy_path():
    from cases.models import Case, ClinicalDocument
    from extraction_pipeline.contracts.roh.homicidality import HomicidalityOutput
    from extraction_pipeline.contracts.roh.psychosis_aggression import PsychosisAggressionOutput
    from extraction_pipeline.contracts.roh.self_care_judgment import SelfCareJudgmentOutput
    from extraction_pipeline.contracts.roh.self_harm_history import SelfHarmHistoryOutput
    from extraction_pipeline.contracts.roh.suicidality import SuicidalityOutput
    from review_enablement.assembler import ReviewDataAssembler
    from review_enablement.models import ExtractionModuleResult, ExtractionRun, RunStatus
    from review_enablement.schemas.dimensions.roh import LocusROHReviewData

    case = Case.objects.create(case_id="test-assembler-happy", review_context="INITIAL")
    doc = ClinicalDocument.objects.create(case=case, text="note text")
    run = ExtractionRun.objects.create(case=case, status=RunStatus.COMPLETED, document_ids=[doc.pk])

    module_data = {
        "suicidality": SuicidalityOutput(denied_explicitly=True).model_dump(),
        "homicidality": HomicidalityOutput(denied_explicitly=True).model_dump(),
        "self_harm_history": SelfHarmHistoryOutput(any_lifetime_attempts=False).model_dump(),
        "psychosis_aggression": PsychosisAggressionOutput().model_dump(),
        "self_care_judgment": SelfCareJudgmentOutput(can_meet_basic_needs=True).model_dump(),
    }
    for module_id, fields in module_data.items():
        ExtractionModuleResult.objects.create(
            extraction_run=run,
            module_id=module_id,
            module_name=module_id,
            status=RunStatus.COMPLETED,
            extracted_fields=fields,
        )

    result = ReviewDataAssembler().assemble(case, run)
    assert isinstance(result, LocusROHReviewData)
    assert result.suicidality is not None
    assert result.homicidality is not None
    assert result.self_harm_history is not None
    assert all(fs.source_type == "extracted" for fs in result.field_sources.values())


@pytest.mark.django_db
def test_assembler_missing_field_provenance():
    from cases.models import Case, ClinicalDocument
    from review_enablement.assembler import ReviewDataAssembler
    from review_enablement.models import ExtractionRun, RunStatus

    case = Case.objects.create(case_id="test-assembler-missing", review_context="INITIAL")
    doc = ClinicalDocument.objects.create(case=case, text="note text")
    run = ExtractionRun.objects.create(case=case, status=RunStatus.COMPLETED, document_ids=[doc.pk])
    # No module results — everything should be "missing"

    result = ReviewDataAssembler().assemble(case, run)
    assert result.suicidality is None
    for field_name, fs in result.field_sources.items():
        assert fs.source_type == "missing", f"{field_name} should be missing"


@pytest.mark.django_db
def test_assembler_raises_on_corrupted_extracted_fields():
    from pydantic import ValidationError

    from cases.models import Case, ClinicalDocument
    from review_enablement.assembler import ReviewDataAssembler
    from review_enablement.models import ExtractionModuleResult, ExtractionRun, RunStatus

    case = Case.objects.create(case_id="test-assembler-corrupt", review_context="INITIAL")
    doc = ClinicalDocument.objects.create(case=case, text="note text")
    run = ExtractionRun.objects.create(case=case, status=RunStatus.COMPLETED, document_ids=[doc.pk])
    ExtractionModuleResult.objects.create(
        extraction_run=run,
        module_id="suicidality",
        module_name="suicidality",
        status=RunStatus.COMPLETED,
        extracted_fields={"ideation": {"present": "not_a_bool"}},  # corrupted
    )

    with pytest.raises(ValidationError):
        ReviewDataAssembler().assemble(case, run)


@pytest.mark.django_db
def test_assembler_empty_dict_is_missing_not_extracted():
    """extracted_fields={} on a COMPLETED row must be treated as missing, not as valid data."""
    from cases.models import Case, ClinicalDocument
    from review_enablement.assembler import ReviewDataAssembler
    from review_enablement.models import ExtractionModuleResult, ExtractionRun, RunStatus

    case = Case.objects.create(case_id="test-assembler-empty-dict", review_context="INITIAL")
    doc = ClinicalDocument.objects.create(case=case, text="x")
    run = ExtractionRun.objects.create(case=case, status=RunStatus.COMPLETED, document_ids=[doc.pk])
    ExtractionModuleResult.objects.create(
        extraction_run=run,
        module_id="suicidality",
        module_name="suicidality",
        status=RunStatus.COMPLETED,
        extracted_fields={},
    )

    data = ReviewDataAssembler().assemble(case, run)
    assert data.suicidality is None
    assert data.field_sources["suicidality"].source_type == "missing"
    assert data.field_sources["suicidality"].source_id == "suicidality"


@pytest.mark.django_db
def test_assembler_failed_module_is_missing():
    """A module result with status=FAILED must be skipped and treated as missing."""
    from cases.models import Case, ClinicalDocument
    from extraction_pipeline.contracts.roh.suicidality import SuicidalityOutput
    from review_enablement.assembler import ReviewDataAssembler
    from review_enablement.models import ExtractionModuleResult, ExtractionRun, RunStatus

    case = Case.objects.create(case_id="test-assembler-failed", review_context="INITIAL")
    doc = ClinicalDocument.objects.create(case=case, text="x")
    run = ExtractionRun.objects.create(case=case, status=RunStatus.COMPLETED, document_ids=[doc.pk])
    ExtractionModuleResult.objects.create(
        extraction_run=run,
        module_id="suicidality",
        module_name="suicidality",
        status=RunStatus.FAILED,
        extracted_fields=SuicidalityOutput(denied_explicitly=True).model_dump(),
    )

    data = ReviewDataAssembler().assemble(case, run)
    assert data.suicidality is None
    assert data.field_sources["suicidality"].source_type == "missing"
