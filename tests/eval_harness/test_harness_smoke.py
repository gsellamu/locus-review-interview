"""Smoke + unit tests for the eval harness.

- Pure-metric tests need no DB and run instantly.
- The pipeline test runs the real pipeline over the 3 shipped fixtures in cache
  mode (LLM_MODE=cache via conftest) and asserts determinism + perfect accuracy
  (the shipped fixtures are ground-truth-aligned by construction).
"""

from __future__ import annotations

import pytest

from tests.eval_harness import metrics, pipeline
from tests.eval_harness.models import CriterionObservation, NoteRun


def _obs(note, code, predicted, expected, conf, rep=0):
    return CriterionObservation(
        note_id=note, repeat_index=rep, code=code,
        predicted=predicted, expected=expected, confidence=conf,
    )


def test_accuracy_and_false_negatives():
    obs = [
        _obs("n1", "ROH-1", "NOT_MET", "NOT_MET", 0.9),   # correct
        _obs("n2", "ROH-1", "MET", "NOT_MET", 0.8),       # FALSE NEGATIVE
        _obs("n3", "ROH-2", "MET", "MET", 0.95),          # correct
        _obs("n4", "ROH-2", "NOT_MET", "MET", 0.6),       # false positive
    ]
    runs = [NoteRun(note_id="n1", repeat_index=0, predicted_score=4,
                    expected_score=4, observations=obs)]
    rep = metrics.accuracy_report(obs, runs)
    assert rep.n_graded == 4
    assert rep.n_correct == 2
    assert rep.overall_accuracy == 0.5
    assert rep.false_negative_count == 1  # only n2 (true NOT_MET predicted MET)
    assert rep.false_negative_rate == 0.5  # 1 of 2 true-NOT_MET observations


def test_calibration_perfect_is_low_ece():
    # confidence exactly equals correctness rate per bin -> ECE ~ 0
    obs = [_obs("n", "ROH-1", "MET", "MET", 1.0) for _ in range(10)]
    cal = metrics.calibration_report(obs, n_bins=10)
    assert cal.n_with_confidence == 10
    assert cal.ece is not None
    assert cal.ece < 0.05
    assert cal.brier is not None and cal.brier < 0.05


def test_calibration_overconfident_is_high_ece():
    # all wrong but high confidence -> large calibration error
    obs = [_obs("n", "ROH-1", "MET", "NOT_MET", 0.95) for _ in range(10)]
    cal = metrics.calibration_report(obs, n_bins=10)
    assert cal.ece is not None and cal.ece > 0.8


def test_consistency_flip_rate():
    runs = [
        NoteRun(note_id="n", repeat_index=0, predicted_score=1, expected_score=1,
                observations=[_obs("n", "ROH-1", "MET", "MET", 0.9, rep=0)]),
        NoteRun(note_id="n", repeat_index=1, predicted_score=1, expected_score=1,
                observations=[_obs("n", "ROH-1", "MET", "MET", 0.9, rep=1)]),
        NoteRun(note_id="n", repeat_index=2, predicted_score=4, expected_score=1,
                observations=[_obs("n", "ROH-1", "NOT_MET", "MET", 0.7, rep=2)]),
    ]
    stats = metrics.consistency_stats(runs)
    assert len(stats) == 1
    s = stats[0]
    assert s.modal_result == "MET"
    assert s.flip_rate == pytest.approx(1 / 3)
    assert metrics.overall_consistency(stats) == pytest.approx(2 / 3)


def test_confidence_floor_recommendation():
    # low-confidence items are the wrong ones -> a floor should recover accuracy
    obs = [_obs("n", "ROH-1", "MET", "MET", 0.95) for _ in range(8)]
    obs += [_obs("n", "ROH-1", "MET", "NOT_MET", 0.50) for _ in range(2)]
    rec = metrics.recommend_confidence_floor(obs, target_accuracy=0.95)
    assert rec.recommended_floor is not None
    assert rec.recommended_floor > 0.50
    assert rec.accuracy_at_or_above_floor == 1.0


def test_linear_forecast_trend():
    fc = metrics.linear_forecast("acc", [0.80, 0.85, 0.90])
    assert fc is not None
    assert fc.slope == pytest.approx(0.05)
    assert fc.next_prediction == pytest.approx(0.95)
    assert fc.r_squared > 0.99


_CODES = ["ROH-1", "ROH-2", "ROH-3", "ROH-4", "ROH-5", "ROH-6", "ROH-7"]


def _seven(note, overrides):
    """Build a 7-criterion NoteRun; overrides maps code -> (predicted, expected, conf)."""
    from review_enablement.scoring.roh import RiskOfHarmScorer

    obs = []
    for code in _CODES:
        predicted, expected, conf = overrides.get(code, ("MET", "MET", 0.99))
        obs.append(_obs(note, code, predicted, expected, conf))
    score = RiskOfHarmScorer().score({o.code: o.predicted for o in obs}).score
    exp_score = RiskOfHarmScorer().score({o.code: o.expected for o in obs}).score
    return NoteRun(note_id=note, repeat_index=0, predicted_score=score,
                   expected_score=exp_score, observations=obs)


def test_floor_downgrades_low_confidence_and_cuts_false_negatives():
    from tests.eval_harness import hitl

    # ROH-1: a low-confidence false negative (predicted MET, truly NOT_MET).
    run = _seven("n", {"ROH-1": ("MET", "NOT_MET", 0.60)})
    adjusted, review = hitl.apply_confidence_floor([run], floor=0.9)

    downgraded = [o for o in adjusted[0].observations if o.code == "ROH-1"][0]
    assert downgraded.predicted == "INSUFFICIENT_INFO"
    assert len(review) == 1 and review[0].code == "ROH-1"

    effect = hitl.floor_effect([run], adjusted, floor=0.9)
    assert effect.downgraded_count == 1
    assert effect.false_negatives_before == 1
    assert effect.false_negatives_after == 0  # escalation removed the silent miss
    assert effect.retained_accuracy == 1.0    # the 6 high-confidence calls were right


def test_hitl_apply_reviews_recovers_accuracy():
    from tests.eval_harness import hitl

    run = _seven("n", {"ROH-1": ("MET", "NOT_MET", 0.60)})
    adjusted, review = hitl.apply_confidence_floor([run], floor=0.9)
    decisions = hitl.auto_resolve_with_truth(review)  # perfect clinician
    final, outcome = hitl.apply_reviews(adjusted, decisions)

    assert outcome.decisions_applied == 1
    assert outcome.accuracy_after_review == 1.0
    assert outcome.false_negatives_after_review == 0


def test_gold_reference_table():
    from tests.eval_harness import gold_reference

    gold = gold_reference.build_gold_reference()
    scores = {row["score"] for row in gold["score_table"]}
    assert {1, 2, 3, 4, 5, None} <= scores
    assert "ROH-1" in gold["decisive_criteria"]
    # all criteria MET -> lowest risk score 1; a decisive INSUFFICIENT -> None
    assert gold_reference.expected_band({c: "MET" for c in _CODES}) == 1
    decisive_insf = {c: "MET" for c in _CODES}
    decisive_insf["ROH-1"] = "INSUFFICIENT_INFO"
    assert gold_reference.expected_band(decisive_insf) is None


@pytest.mark.django_db
def test_shipped_pipeline_is_accurate_and_deterministic():
    note_ids = pipeline.discover_notes(pipeline.SHIPPED_NOTES_DIR)
    assert set(note_ids) >= {"roh_high_risk", "roh_low_risk", "roh_ambiguous"}

    runs = pipeline.run_all(note_ids, repeats=2, notes_dir=pipeline.SHIPPED_NOTES_DIR)
    observations = [o for r in runs for o in r.observations]

    acc = metrics.accuracy_report(observations, runs)
    assert acc.overall_accuracy == 1.0  # shipped fixtures match expected.json
    assert acc.false_negative_count == 0

    stats = metrics.consistency_stats(runs)
    assert all(s.flip_rate == 0 for s in stats)  # cache mode => deterministic
