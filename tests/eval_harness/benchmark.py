"""CLI entry point for the LOCUS ROH eval harness.

    python -m tests.eval_harness.benchmark --repeats 5
    LLM_MODE=live LLM_PROVIDER=gemini python -m tests.eval_harness.benchmark --repeats 5

Exit code is 0 unless a --fail-under / --require-deterministic gate is breached,
so this doubles as a CI quality gate.
"""

from __future__ import annotations

import argparse
import os
import sys
from datetime import datetime, timezone

from tests.eval_harness.bootstrap import ensure_django, quiet_logging


def _build_result(args: argparse.Namespace, notes_dir, out_dir):
    """Run the pipeline + compute every metric, enforce the confidence floor, and
    run the HITL pass. Imports are local so Django is configured first."""
    from pathlib import Path

    from tests.eval_harness import hitl, metrics, pipeline
    from tests.eval_harness.models import BenchmarkResult

    note_ids = pipeline.discover_notes(notes_dir)
    if args.notes:
        wanted = set(args.notes)
        note_ids = [n for n in note_ids if n in wanted]
    if not note_ids:
        raise SystemExit(
            f"No paired <id>.txt / <id>.expected.json notes found in {notes_dir}. "
            "Run `make dataset` (or python -m tests.eval_harness.generate_dataset) first."
        )

    note_runs = pipeline.run_all(note_ids, args.repeats, notes_dir)
    observations = [o for run in note_runs for o in run.observations]

    accuracy = metrics.accuracy_report(observations, note_runs)
    calibration = metrics.calibration_report(observations, n_bins=args.bins)
    consistency = metrics.consistency_stats(note_runs)
    consistency_overall = metrics.overall_consistency(consistency)
    floor_rec = metrics.recommend_confidence_floor(
        observations, target_accuracy=args.target_accuracy
    )

    # --- Confidence-floor enforcement + HITL --------------------------------
    adjusted, review = hitl.apply_confidence_floor(note_runs, args.floor)
    effect = hitl.floor_effect(note_runs, adjusted, args.floor)
    hitl.write_review_queue(review, out_dir)

    decisions: dict[str, dict] = {}
    if args.auto_review:
        decisions = hitl.auto_resolve_with_truth(review)
    elif args.apply_reviews:
        decisions = hitl.load_decisions(Path(args.apply_reviews))
    hitl_outcome = hitl.apply_reviews(adjusted, decisions)[1] if decisions else None

    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return BenchmarkResult(
        run_id=run_id,
        timestamp=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        mode=os.environ.get("LLM_MODE", "cache"),
        provider=os.environ.get("LLM_PROVIDER") or None,
        n_notes=len(note_ids),
        n_repeats=args.repeats,
        accuracy=accuracy,
        calibration=calibration,
        consistency=consistency,
        consistency_overall=consistency_overall,
        floor_recommendation=floor_rec,
        floor=args.floor,
        floor_effect=effect,
        review_item_count=len(review),
        hitl=hitl_outcome,
        forecasts=[],  # filled by report.write_reports from history
        observations=observations,
        note_runs=note_runs,
    )


def _print_summary(result, paths: dict) -> None:
    a = result.accuracy
    print("\n" + "=" * 64)
    print(f"  EVAL HARNESS  ·  {result.run_id}  ·  mode={result.mode}")
    print("=" * 64)
    print(f"  notes={result.n_notes}  repeats={result.n_repeats}  "
          f"graded_obs={a.n_graded}")
    print(f"  criterion accuracy : {_p(a.overall_accuracy)}")
    print(f"  score accuracy     : {_p(a.score_accuracy)}")
    print(f"  consistency        : {_p(result.consistency_overall)}")
    print(f"  ECE / Brier        : {_f(result.calibration.ece)} / {_f(result.calibration.brier)}")
    print(f"  false negatives    : {a.false_negative_count} "
          f"(rate {_p(a.false_negative_rate)})")
    rec = result.floor_recommendation
    print(f"  conf floor (>={rec.target_accuracy:.0%}) : "
          f"{rec.recommended_floor if rec.recommended_floor is not None else 'none found'}")
    fe = result.floor_effect
    print(f"  floor {fe.floor:.2f} enforced  : downgraded {fe.downgraded_count} "
          f"(escalation {_p(fe.escalation_rate)}); retained acc {_p(fe.retained_accuracy)}")
    print(f"  false neg before/after floor: {fe.false_negatives_before} -> "
          f"{fe.false_negatives_after}")
    print(f"  HITL review queue   : {result.review_item_count} item(s)")
    if result.hitl is not None:
        h = result.hitl
        print(f"  after HITL review   : acc {_p(h.accuracy_after_review)}, "
              f"FN {h.false_negatives_after_review}, applied {h.decisions_applied}")
    print("-" * 64)
    for label, path in paths.items():
        print(f"  {label:4} -> {path}")
    print("=" * 64 + "\n")


def _p(x: float | None) -> str:
    return "n/a" if x is None else f"{x:.1%}"


def _f(x: float | None) -> str:
    return "n/a" if x is None else f"{x:.3f}"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="LOCUS ROH accuracy/confidence/consistency harness"
    )
    parser.add_argument("--repeats", type=int, default=1,
                        help="runs per note (>1 measures consistency; use in live mode)")
    parser.add_argument("--bins", type=int, default=10, help="calibration/histogram bins")
    parser.add_argument("--target-accuracy", type=float, default=0.9,
                        help="accuracy bar for the confidence-floor recommendation")
    parser.add_argument("--floor", type=float, default=0.9,
                        help="confidence floor to enforce (sub-floor -> INSUFFICIENT_INFO)")
    parser.add_argument("--apply-reviews", default=None,
                        help="path to a HITL decisions JSON to apply (overrides)")
    parser.add_argument("--auto-review", action="store_true",
                        help="demo HITL: resolve every queued item to ground truth")
    parser.add_argument("--notes", nargs="*", default=None,
                        help="optional subset of note ids (default: all discovered)")
    parser.add_argument("--out-dir", default=None,
                        help="results dir (default tests/eval_harness/results)")
    parser.add_argument("--use-shipped", action="store_true",
                        help="benchmark the 3 shipped fixtures/notes instead of the dataset")
    parser.add_argument("--fail-under", type=float, default=None,
                        help="exit 1 if criterion accuracy < this (CI gate)")
    parser.add_argument("--require-deterministic", action="store_true",
                        help="exit 1 if any result flips across repeats (CI gate)")
    parser.add_argument("--no-png", action="store_true", help="skip optional matplotlib PNGs")
    args = parser.parse_args(argv)

    ensure_django()
    quiet_logging()

    from pathlib import Path

    from tests.eval_harness import dataset, pipeline
    from tests.eval_harness import report as report_mod

    if args.use_shipped:
        notes_dir = pipeline.SHIPPED_NOTES_DIR  # uses the default shipped cache layout
    else:
        notes_dir = dataset.DATASET_NOTES
        dataset.activate_dataset_cache()  # repoint LLM cache at the synthetic corpus

    out_dir = Path(args.out_dir) if args.out_dir else report_mod.DEFAULT_OUT

    # Refresh the gold-reference table so it's available as guidance + artifact.
    from tests.eval_harness import gold_reference

    gold_reference.write_gold_reference(dataset.DATASET_DIR)

    result = _build_result(args, notes_dir, out_dir)
    paths = report_mod.write_reports(result, out_dir)
    if not args.no_png:
        report_mod.optional_matplotlib_pngs(result, out_dir)
    _print_summary(result, paths)

    exit_code = 0
    acc = result.accuracy.overall_accuracy
    if args.fail_under is not None and (acc is None or acc < args.fail_under):
        print(f"GATE FAILED: criterion accuracy {_p(acc)} < --fail-under {args.fail_under:.1%}")
        exit_code = 1
    if args.require_deterministic:
        flips = [s for s in result.consistency if s.flip_rate > 0]
        if flips:
            print(f"GATE FAILED: {len(flips)} (note, criterion) cells flipped across repeats.")
            exit_code = 1
    return exit_code


if __name__ == "__main__":
    sys.exit(main())
