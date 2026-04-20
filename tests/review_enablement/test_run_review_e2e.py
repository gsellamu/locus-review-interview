"""
End-to-end snapshot test for run_review against the three fixture notes.

Each note has a paired .expected.json that declares the expected dimension_score
and per-criterion results. These tests verify that:
  - The extraction + assembly + evaluation pipeline runs to completion.
  - Per-criterion results match the expected fixture.
  - The ROH dimension score matches (or is None for the ambiguous case).

All tests run with LLM_MODE=cache (set in conftest.py) and must not hit
the network — verified by running with ANTHROPIC_API_KEY=garbage.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
NOTES_DIR = REPO_ROOT / "fixtures" / "notes"


def _load_expected(note_stem: str) -> dict:
    return json.loads((NOTES_DIR / f"{note_stem}.expected.json").read_text())


def _run_review_for_note(note_stem: str, case_id: str) -> tuple[dict, int | None]:
    """Seed the note, run full extraction+evaluation, return (criteria_dict, score)."""
    from cases.models import Case, ClinicalDocument
    from extraction_pipeline.extraction.runner import ExtractionPipelineRunner
    from llm.client import LLMClient
    from review_enablement.assembler import ReviewDataAssembler
    from review_enablement.evaluation.evaluators import roh as _roh_evaluators  # noqa: F401
    from review_enablement.evaluation.tree_evaluator import CriteriaTreeEvaluator
    from review_enablement.guidelines.roh import ROH_TREE
    from review_enablement.scoring.roh import RiskOfHarmScorer

    note_text = (NOTES_DIR / f"{note_stem}.txt").read_text()

    case, _ = Case.objects.get_or_create(
        case_id=case_id,
        defaults={"review_context": "INITIAL"},
    )
    doc = ClinicalDocument.objects.create(case=case, text=note_text)

    llm = LLMClient()
    extraction_run = ExtractionPipelineRunner(llm).run(doc)
    review_data = ReviewDataAssembler().assemble(case, extraction_run)
    tree_result = CriteriaTreeEvaluator(llm).evaluate_tree(ROH_TREE, review_data)

    criteria = {cr.code: cr.result for cr in tree_result.criterion_results}
    scoring = RiskOfHarmScorer().score(criteria)
    return criteria, scoring.score


@pytest.mark.django_db
def test_roh_high_risk_snapshot():
    expected = _load_expected("roh_high_risk")
    criteria, score = _run_review_for_note("roh_high_risk", "e2e-high-risk")

    assert criteria == expected["criteria"], f"Criteria mismatch: {criteria}"
    assert score == expected["dimension_score"], f"Score mismatch: {score}"


@pytest.mark.django_db
def test_roh_low_risk_snapshot():
    expected = _load_expected("roh_low_risk")
    criteria, score = _run_review_for_note("roh_low_risk", "e2e-low-risk")

    assert criteria == expected["criteria"], f"Criteria mismatch: {criteria}"
    assert score == expected["dimension_score"], f"Score mismatch: {score}"


@pytest.mark.django_db
def test_roh_ambiguous_snapshot():
    expected = _load_expected("roh_ambiguous")
    criteria, score = _run_review_for_note("roh_ambiguous", "e2e-ambiguous")

    assert criteria == expected["criteria"], f"Criteria mismatch: {criteria}"
    assert score == expected["dimension_score"]

    # The deliberate INSUFFICIENT_INFO on ROH-1 is what makes this ambiguous.
    assert criteria["ROH-1"] == "INSUFFICIENT_INFO", (
        "ROH-1 should be INSUFFICIENT_INFO because means availability is not documented in the note"
    )
