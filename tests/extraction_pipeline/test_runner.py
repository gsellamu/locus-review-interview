"""
Runner integration test — verifies end-to-end extraction against the roh_high_risk fixture.
Run with LLM_MODE=cache (force-set in conftest.py).
"""

from pathlib import Path

import pytest

try:
    from review_enablement.models import (  # noqa: F401
        ExtractionModuleResult,
        ExtractionRun,
        RunStatus,
    )

    _PHASE3_AVAILABLE = True
except ImportError:
    _PHASE3_AVAILABLE = False

pytestmark = pytest.mark.skipif(
    not _PHASE3_AVAILABLE,
    reason="Phase 3 models not yet available — skipping runner integration test.",
)

REPO_ROOT = Path(__file__).resolve().parent.parent.parent


@pytest.fixture
def runner(llm_client):
    from extraction_pipeline.extraction.runner import ExtractionPipelineRunner

    return ExtractionPipelineRunner(llm_client)


@pytest.mark.django_db
def test_runner_creates_extraction_run_with_module_results(runner):
    from cases.models import Case, ClinicalDocument
    from review_enablement.models import ExtractionModuleResult, RunStatus

    note_text = (REPO_ROOT / "fixtures" / "notes" / "roh_high_risk.txt").read_text()
    case = Case.objects.create(case_id="test-runner-case")
    document = ClinicalDocument.objects.create(case=case, text=note_text)

    extraction_run = runner.run(document)

    assert extraction_run.status == RunStatus.COMPLETED
    module_results = ExtractionModuleResult.objects.filter(extraction_run=extraction_run)
    assert module_results.count() == 5

    expected_ids = {
        "suicidality",
        "homicidality",
        "self_harm_history",
        "psychosis_aggression",
        "self_care_judgment",
    }
    assert set(module_results.values_list("module_id", flat=True)) == expected_ids

    for result in module_results:
        assert result.status == RunStatus.COMPLETED, f"{result.module_id} failed: {result.errors}"
        assert result.extracted_fields, f"{result.module_id} produced empty extracted_fields"
