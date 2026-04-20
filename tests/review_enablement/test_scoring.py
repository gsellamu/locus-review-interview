"""RiskOfHarmScorer: ROH 1-5 mapping and INSUFFICIENT_INFO on decisive criteria."""

import pytest

from review_enablement.scoring.roh import RiskOfHarmScorer


@pytest.fixture
def scorer():
    return RiskOfHarmScorer()


def _all_met():
    return {f"ROH-{i}": "MET" for i in range(1, 8)}


def test_score_1_all_met(scorer):
    result = scorer.score(_all_met())
    assert result.score == 1
    assert result.rule == "All criteria met"


def test_score_2_roh7_not_met(scorer):
    r = _all_met()
    r["ROH-7"] = "NOT_MET"
    result = scorer.score(r)
    assert result.score == 2


def test_score_3_roh5_not_met(scorer):
    r = _all_met()
    r["ROH-5"] = "NOT_MET"
    result = scorer.score(r)
    assert result.score == 3


def test_score_4_roh1_not_met(scorer):
    r = _all_met()
    r["ROH-1"] = "NOT_MET"
    result = scorer.score(r)
    assert result.score == 4
    assert "suicidal ideation" in result.rule.lower()


def test_score_4_roh2_not_met(scorer):
    r = _all_met()
    r["ROH-2"] = "NOT_MET"
    result = scorer.score(r)
    assert result.score == 4


def test_score_5_roh4_not_met(scorer):
    r = _all_met()
    r["ROH-4"] = "NOT_MET"
    result = scorer.score(r)
    assert result.score == 5
    assert "command hallucinations" in result.rule.lower()


def test_score_5_roh1_and_roh3_not_met(scorer):
    r = _all_met()
    r["ROH-1"] = "NOT_MET"
    r["ROH-3"] = "NOT_MET"
    result = scorer.score(r)
    assert result.score == 5
    assert "active attempt" in result.rule.lower()


def test_score_none_on_roh1_insufficient(scorer):
    r = _all_met()
    r["ROH-1"] = "INSUFFICIENT_INFO"
    result = scorer.score(r)
    assert result.score is None
    assert "ROH-1" in result.reason


def test_score_none_on_roh3_insufficient(scorer):
    r = _all_met()
    r["ROH-3"] = "INSUFFICIENT_INFO"
    result = scorer.score(r)
    assert result.score is None


def test_score_none_on_roh4_insufficient(scorer):
    r = _all_met()
    r["ROH-4"] = "INSUFFICIENT_INFO"
    result = scorer.score(r)
    assert result.score is None
