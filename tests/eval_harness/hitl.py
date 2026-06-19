"""Confidence-floor enforcement + Human-In-The-Loop (HITL) review.

The pipeline / LLM produces a result + confidence per criterion. This module:

  1. Enforces a confidence FLOOR (default 0.9): any MET/NOT_MET decision below the
     floor is downgraded to INSUFFICIENT_INFO and routed to a human — rather than
     trusting a low-confidence call. Downgrades only ever move toward caution.
  2. Builds a review queue (the items a clinician must check — reason + semantics),
     prioritized by the gold-reference risk band.
  3. Applies human decisions (a JSON file of overrides) back onto the results and
     recomputes scores — closing the loop.

Scores are always recomputed with the *real* RiskOfHarmScorer so flooring/HITL
stay consistent with production scoring.
"""

from __future__ import annotations

import json
from pathlib import Path

from tests.eval_harness.models import (
    CriterionObservation,
    FloorEffect,
    HITLOutcome,
    NoteRun,
    ReviewItem,
)

_DOWNGRADABLE = {"MET", "NOT_MET"}


def _rescore(observations: list[CriterionObservation]) -> int | None:
    from review_enablement.scoring.roh import RiskOfHarmScorer

    criteria = {o.code: o.predicted for o in observations}
    return RiskOfHarmScorer().score(criteria).score


def _gold_band(observations: list[CriterionObservation]) -> int | None:
    return _rescore(observations)


def apply_confidence_floor(
    note_runs: list[NoteRun], floor: float
) -> tuple[list[NoteRun], list[ReviewItem]]:
    """Downgrade sub-floor MET/NOT_MET decisions to INSUFFICIENT_INFO.

    Returns (adjusted_runs, review_items). Each adjusted run carries recomputed
    predicted_score reflecting the downgrades.
    """
    adjusted: list[NoteRun] = []
    review: list[ReviewItem] = []

    for run in note_runs:
        band = _gold_band(run.observations)
        new_obs: list[CriterionObservation] = []
        for o in run.observations:
            below = o.confidence is not None and o.confidence < floor
            if below and o.predicted in _DOWNGRADABLE:
                new_obs.append(o.model_copy(update={"predicted": "INSUFFICIENT_INFO"}))
                review.append(
                    ReviewItem(
                        item_id=f"{o.note_id}#{o.repeat_index}#{o.code}",
                        note_id=o.note_id,
                        repeat_index=o.repeat_index,
                        code=o.code,
                        original_predicted=o.predicted,
                        confidence=o.confidence,
                        reasoning=o.reasoning,
                        gold_band=band,
                        expected=o.expected,
                        suggested_action=(
                            f"Confidence {o.confidence:.2f} < floor {floor:.2f}; "
                            f"verify reason and confirm or override '{o.predicted}'."
                        ),
                    )
                )
            else:
                new_obs.append(o)
        adjusted.append(
            NoteRun(
                note_id=run.note_id,
                repeat_index=run.repeat_index,
                predicted_score=_rescore(new_obs),
                expected_score=run.expected_score,
                observations=new_obs,
            )
        )
    # High-risk priority first (band 5 → 1 → None last), then by note.
    review.sort(key=lambda r: (-(r.gold_band or 0), r.note_id, r.code))
    return adjusted, review


def _false_negatives(note_runs: list[NoteRun]) -> int:
    return sum(1 for r in note_runs for o in r.observations if o.is_false_negative)


def floor_effect(
    original: list[NoteRun], adjusted: list[NoteRun], floor: float
) -> FloorEffect:
    orig_obs = [o for r in original for o in r.observations]
    with_conf = [o for o in orig_obs if o.confidence is not None]
    downgraded = sum(
        1 for o in with_conf if o.confidence < floor and o.predicted in _DOWNGRADABLE
    )
    # Accuracy of decisions kept at/above the floor (graded only).
    retained = [
        o for o in with_conf
        if not (o.confidence < floor and o.predicted in _DOWNGRADABLE) and o.gradable
    ]
    retained_acc = (
        sum(1 for o in retained if o.correct) / len(retained) if retained else None
    )
    score_changes = sum(
        1 for a, b in zip(original, adjusted, strict=True)
        if a.predicted_score != b.predicted_score
    )
    return FloorEffect(
        floor=floor,
        downgraded_count=downgraded,
        escalation_rate=(downgraded / len(with_conf)) if with_conf else None,
        retained_accuracy=retained_acc,
        false_negatives_before=_false_negatives(original),
        false_negatives_after=_false_negatives(adjusted),
        score_changes=score_changes,
    )


def write_review_queue(review: list[ReviewItem], out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "review_queue.json"
    path.write_text(json.dumps([r.model_dump() for r in review], indent=2) + "\n")
    return path


def auto_resolve_with_truth(review: list[ReviewItem]) -> dict[str, dict]:
    """Test/demo reviewer: a 'perfect clinician' who resolves each item to ground
    truth. In production a human edits the decisions file instead."""
    decisions: dict[str, dict] = {}
    for r in review:
        if r.expected is not None:
            decisions[r.item_id] = {"result": r.expected, "reviewer": "auto-truth"}
    return decisions


def apply_reviews(
    adjusted: list[NoteRun], decisions: dict[str, dict]
) -> tuple[list[NoteRun], HITLOutcome]:
    """Apply human override decisions and recompute scores."""
    applied = 0
    final: list[NoteRun] = []
    for run in adjusted:
        new_obs: list[CriterionObservation] = []
        for o in run.observations:
            key = f"{o.note_id}#{o.repeat_index}#{o.code}"
            decision = decisions.get(key)
            if decision and decision.get("result"):
                applied += 1
                new_obs.append(o.model_copy(update={"predicted": decision["result"]}))
            else:
                new_obs.append(o)
        final.append(
            NoteRun(
                note_id=run.note_id,
                repeat_index=run.repeat_index,
                predicted_score=_rescore(new_obs),
                expected_score=run.expected_score,
                observations=new_obs,
            )
        )

    graded = [o for r in final for o in r.observations if o.gradable]
    acc = (sum(1 for o in graded if o.correct) / len(graded)) if graded else None
    # Items still INSUFFICIENT_INFO with no decision remain open for a human.
    unresolved = sum(
        1 for r in final for o in r.observations
        if o.predicted == "INSUFFICIENT_INFO"
        and f"{o.note_id}#{o.repeat_index}#{o.code}" not in decisions
    )
    outcome = HITLOutcome(
        decisions_applied=applied,
        accuracy_after_review=acc,
        false_negatives_after_review=_false_negatives(final),
        unresolved_review_items=unresolved,
    )
    return final, outcome


def load_decisions(path: Path) -> dict[str, dict]:
    if not path.exists():
        return {}
    data = json.loads(path.read_text())
    # Accept either {item_id: {...}} or a list of {item_id, result, ...}.
    if isinstance(data, list):
        return {d["item_id"]: d for d in data if d.get("item_id")}
    return data
