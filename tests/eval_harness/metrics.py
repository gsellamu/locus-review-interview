"""Pure metric functions — no Django, no third-party deps (stdlib only).

Everything here is deterministic and unit-testable in isolation. The harness
orchestrator feeds it observations + note runs and gets back typed reports.
"""

from __future__ import annotations

import statistics
from collections import Counter, defaultdict

from tests.eval_harness.models import (
    AccuracyReport,
    CalibrationBin,
    CalibrationReport,
    ConfidenceFloorRecommendation,
    ConsistencyStat,
    CriterionObservation,
    NoteRun,
    TrendForecast,
)


# --------------------------------------------------------------------------- #
# Accuracy
# --------------------------------------------------------------------------- #
def accuracy_report(
    observations: list[CriterionObservation], note_runs: list[NoteRun]
) -> AccuracyReport:
    graded = [o for o in observations if o.gradable]
    n_correct = sum(1 for o in graded if o.correct)

    per_code_total: dict[str, int] = defaultdict(int)
    per_code_correct: dict[str, int] = defaultdict(int)
    for o in graded:
        per_code_total[o.code] += 1
        if o.correct:
            per_code_correct[o.code] += 1
    per_criterion = {
        code: per_code_correct[code] / per_code_total[code]
        for code in sorted(per_code_total)
    }

    true_not_met = [o for o in graded if o.expected == "NOT_MET"]
    fn = [o for o in true_not_met if o.is_false_negative]
    under = [o for o in true_not_met if o.is_under_detection]

    scores_graded = note_runs  # every note carries an expected score (may be None)
    score_correct = sum(1 for r in scores_graded if r.score_correct)

    return AccuracyReport(
        n_graded=len(graded),
        n_correct=n_correct,
        overall_accuracy=(n_correct / len(graded)) if graded else None,
        per_criterion=per_criterion,
        false_negative_count=len(fn),
        false_negative_rate=(len(fn) / len(true_not_met)) if true_not_met else None,
        under_detection_count=len(under),
        score_accuracy=(score_correct / len(scores_graded)) if scores_graded else None,
        n_scores_graded=len(scores_graded),
    )


# --------------------------------------------------------------------------- #
# Confidence calibration
# --------------------------------------------------------------------------- #
def calibration_report(
    observations: list[CriterionObservation], n_bins: int = 10
) -> CalibrationReport:
    """Reliability bins + ECE/MCE/Brier over confidence vs. correctness.

    Only graded observations that carry a confidence are used (rule evaluators
    sometimes emit confidence=None; the required-fields gate always does).
    """
    graded = [o for o in observations if o.gradable]
    pts = [(o.confidence, 1.0 if o.correct else 0.0) for o in graded if o.confidence is not None]

    if not pts:
        return CalibrationReport(
            bins=[], ece=None, mce=None, brier=None,
            n_graded=len(graded), n_with_confidence=0,
        )

    edges = [i / n_bins for i in range(n_bins + 1)]
    bins: list[CalibrationBin] = []
    total = len(pts)
    ece = 0.0
    mce = 0.0
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        # Last bin is closed on the right so confidence==1.0 lands somewhere.
        in_bin = [
            (c, y) for (c, y) in pts
            if (lo <= c < hi) or (i == n_bins - 1 and c == hi)
        ]
        if in_bin:
            mean_conf = statistics.fmean(c for c, _ in in_bin)
            acc = statistics.fmean(y for _, y in in_bin)
            gap = abs(mean_conf - acc)
            ece += (len(in_bin) / total) * gap
            mce = max(mce, gap)
        else:
            mean_conf = None
            acc = None
        bins.append(
            CalibrationBin(
                lower=lo, upper=hi, count=len(in_bin),
                mean_confidence=mean_conf, accuracy=acc,
            )
        )

    brier = statistics.fmean((c - y) ** 2 for c, y in pts)
    return CalibrationReport(
        bins=bins, ece=ece, mce=mce, brier=brier,
        n_graded=len(graded), n_with_confidence=len(pts),
    )


def confidence_histogram(
    observations: list[CriterionObservation], n_bins: int = 10
) -> list[int]:
    """Counts of all confidence values per equal-width [0,1] bin (graded or not)."""
    counts = [0] * n_bins
    for o in observations:
        if o.confidence is None:
            continue
        idx = min(int(o.confidence * n_bins), n_bins - 1)
        counts[idx] += 1
    return counts


# --------------------------------------------------------------------------- #
# Consistency (run-to-run stability)
# --------------------------------------------------------------------------- #
def consistency_stats(note_runs: list[NoteRun]) -> list[ConsistencyStat]:
    """For each (note, criterion), how stable is the result across repeats?

    flip_rate = fraction of repeats whose result differs from the modal result.
    In cache mode this should be 0 (determinism check); in live mode it exposes
    real LLM variance.
    """
    grouped: dict[tuple[str, str], list[CriterionObservation]] = defaultdict(list)
    for run in note_runs:
        for o in run.observations:
            grouped[(o.note_id, o.code)].append(o)

    stats: list[ConsistencyStat] = []
    for (note_id, code), obs in sorted(grouped.items()):
        results = [o.predicted for o in obs]
        counts = Counter(results)
        modal_result, modal_n = counts.most_common(1)[0]
        flip_rate = 1.0 - (modal_n / len(results))
        confs = [o.confidence for o in obs if o.confidence is not None]
        stats.append(
            ConsistencyStat(
                note_id=note_id,
                code=code,
                n_runs=len(obs),
                modal_result=modal_result,
                distinct_results=sorted(counts),
                flip_rate=flip_rate,
                confidence_mean=statistics.fmean(confs) if confs else None,
                confidence_stdev=(
                    statistics.pstdev(confs) if len(confs) > 1 else (0.0 if confs else None)
                ),
            )
        )
    return stats


def overall_consistency(stats: list[ConsistencyStat]) -> float | None:
    if not stats:
        return None
    return 1.0 - statistics.fmean(s.flip_rate for s in stats)


# --------------------------------------------------------------------------- #
# Confidence-floor recommendation (feeds the GAP-1 design decision)
# --------------------------------------------------------------------------- #
def recommend_confidence_floor(
    observations: list[CriterionObservation], target_accuracy: float = 0.95
) -> ConfidenceFloorRecommendation:
    """Lowest confidence threshold T such that predictions with conf>=T hit the
    target accuracy. Below T you'd downgrade to INSUFFICIENT_INFO (GAP 1).
    """
    pts = sorted(
        ((o.confidence, bool(o.correct)) for o in observations
         if o.gradable and o.confidence is not None),
        key=lambda p: p[0],
    )
    if not pts:
        return ConfidenceFloorRecommendation(
            target_accuracy=target_accuracy, recommended_floor=None,
            accuracy_at_or_above_floor=None, coverage_at_or_above_floor=None,
            note="No graded observations with confidence — cannot recommend a floor.",
        )

    total = len(pts)
    candidate_floors = sorted({c for c, _ in pts})
    best: tuple[float, float, float] | None = None  # (floor, accuracy, coverage)
    for floor in candidate_floors:
        kept = [ok for c, ok in pts if c >= floor]
        if not kept:
            continue
        acc = sum(kept) / len(kept)
        coverage = len(kept) / total
        if acc >= target_accuracy:
            best = (floor, acc, coverage)
            break  # candidate_floors ascending → first qualifying floor is lowest

    if best is None:
        return ConfidenceFloorRecommendation(
            target_accuracy=target_accuracy, recommended_floor=None,
            accuracy_at_or_above_floor=None, coverage_at_or_above_floor=None,
            note=(
                "No floor reaches the target accuracy on this sample — the LLM's "
                "self-reported confidence is not yet a reliable gate here. Add more "
                "labeled notes and/or improve prompts before trusting a floor."
            ),
        )

    floor, acc, coverage = best
    return ConfidenceFloorRecommendation(
        target_accuracy=target_accuracy,
        recommended_floor=floor,
        accuracy_at_or_above_floor=acc,
        coverage_at_or_above_floor=coverage,
        note=(
            f"Predictions with confidence >= {floor:.2f} are {acc:.1%} accurate and "
            f"cover {coverage:.1%} of decisions. Downgrade the rest to "
            f"INSUFFICIENT_INFO (human review) to hold the {target_accuracy:.0%} bar."
        ),
    )


# --------------------------------------------------------------------------- #
# Trend forecasting (least squares over historical runs)
# --------------------------------------------------------------------------- #
def linear_forecast(metric: str, history: list[float]) -> TrendForecast | None:
    """Fit y = slope*x + intercept over run index; predict the next run.

    Needs >= 2 historical points. Pure least squares — no numpy.
    """
    series = [v for v in history if v is not None]
    n = len(series)
    if n < 2:
        return None
    xs = list(range(n))
    mean_x = statistics.fmean(xs)
    mean_y = statistics.fmean(series)
    sxx = sum((x - mean_x) ** 2 for x in xs)
    sxy = sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, series, strict=True))
    if sxx == 0:
        return None
    slope = sxy / sxx
    intercept = mean_y - slope * mean_x
    ss_tot = sum((y - mean_y) ** 2 for y in series)
    ss_res = sum((y - (slope * x + intercept)) ** 2 for x, y in zip(xs, series, strict=True))
    r_squared = 1.0 - (ss_res / ss_tot) if ss_tot > 0 else 1.0
    next_pred = slope * n + intercept
    return TrendForecast(
        metric=metric,
        slope=slope,
        intercept=intercept,
        r_squared=r_squared,
        history=series,
        next_prediction=next_pred,
    )
