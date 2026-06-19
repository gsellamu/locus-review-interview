"""Drives the real production pipeline for one note and captures predictions.

We deliberately run the *actual* path used by ``run_review`` — extraction →
assemble → criteria tree → scorer — so the benchmark measures the system as it
really behaves, not a reimplementation. Each run happens inside a transaction
that is rolled back, so repeated benchmarking never pollutes db.sqlite3.

``notes_dir`` is a parameter so the harness can point at either the shipped
fixtures (fixtures/notes) or the generated synthetic dataset.
"""

from __future__ import annotations

import json
from pathlib import Path

from tests.eval_harness.models import CriterionObservation, NoteRun

REPO_ROOT = Path(__file__).resolve().parents[2]
SHIPPED_NOTES_DIR = REPO_ROOT / "fixtures" / "notes"


class _Rollback(Exception):
    """Internal sentinel used to roll back the per-run transaction."""


def discover_notes(notes_dir: Path) -> list[str]:
    """Every note id with both ``<id>.txt`` and ``<id>.expected.json``.

    Scales automatically: drop 50 paired files into the dir and they are all
    picked up — no code change.
    """
    ids: list[str] = []
    for expected_path in sorted(notes_dir.glob("*.expected.json")):
        note_id = expected_path.name[: -len(".expected.json")]
        if (notes_dir / f"{note_id}.txt").exists():
            ids.append(note_id)
    return ids


def load_expected(note_id: str, notes_dir: Path) -> dict:
    return json.loads((notes_dir / f"{note_id}.expected.json").read_text())


def run_note(note_id: str, repeat_index: int, notes_dir: Path) -> NoteRun:
    """Run the full pipeline for one note once; return typed observations.

    Imports are function-local (like runner.py / run_review) so this module is
    importable before ``django.setup()`` has run.
    """
    from django.db import transaction

    from cases.models import Case, ClinicalDocument
    from extraction_pipeline.extraction.runner import ExtractionPipelineRunner
    from llm.client import LLMClient
    from review_enablement.assembler import ReviewDataAssembler
    from review_enablement.evaluation.evaluators import roh as _roh  # noqa: F401 register
    from review_enablement.evaluation.tree_evaluator import CriteriaTreeEvaluator
    from review_enablement.guidelines.roh import ROH_TREE
    from review_enablement.scoring.roh import RiskOfHarmScorer

    note_text = (notes_dir / f"{note_id}.txt").read_text()
    expected = load_expected(note_id, notes_dir)
    expected_criteria: dict[str, str] = expected.get("criteria", {})
    expected_score = expected.get("dimension_score")

    captured: dict[str, NoteRun] = {}

    try:
        with transaction.atomic():
            case = Case.objects.create(
                case_id=f"eval-{note_id}-{repeat_index}",
                review_context="INITIAL",
            )
            doc = ClinicalDocument.objects.create(case=case, text=note_text)

            llm = LLMClient()
            extraction_run = ExtractionPipelineRunner(llm).run(doc)
            review_data = ReviewDataAssembler().assemble(case, extraction_run)
            tree = CriteriaTreeEvaluator(llm).evaluate_tree(ROH_TREE, review_data)

            observations = [
                CriterionObservation(
                    note_id=note_id,
                    repeat_index=repeat_index,
                    code=cr.code,
                    predicted=cr.result,
                    expected=expected_criteria.get(cr.code),
                    confidence=cr.confidence,
                    evaluator_id=cr.evaluator_id,
                    reasoning=cr.reasoning,
                )
                for cr in tree.criterion_results
            ]
            criteria_map = {cr.code: cr.result for cr in tree.criterion_results}
            predicted_score = RiskOfHarmScorer().score(criteria_map).score

            captured["run"] = NoteRun(
                note_id=note_id,
                repeat_index=repeat_index,
                predicted_score=predicted_score,
                expected_score=expected_score,
                observations=observations,
            )
            raise _Rollback
    except _Rollback:
        pass

    return captured["run"]


def run_all(note_ids: list[str], repeats: int, notes_dir: Path) -> list[NoteRun]:
    """Run every note ``repeats`` times. Returns a flat list of NoteRun rows."""
    runs: list[NoteRun] = []
    for note_id in note_ids:
        for repeat_index in range(repeats):
            runs.append(run_note(note_id, repeat_index, notes_dir))
    return runs
