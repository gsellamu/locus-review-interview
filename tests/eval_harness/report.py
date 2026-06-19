"""Persist results, derive trends/forecasts from history, render reports.

Artifacts written to the output dir (default tests/eval_harness/results/):
  - run-<run_id>.json     full BenchmarkResult (machine-readable)
  - history.jsonl         one summary line per run (the trend source of truth)
  - report-<run_id>.md    human report: ASCII histogram, tables, trend, forecast
  - report-<run_id>.html  same, with inline-SVG charts (no deps to view)
  - latest.md / latest.html  copies of the most recent report
"""

from __future__ import annotations

import json
import statistics
from pathlib import Path

from tests.eval_harness import charts
from tests.eval_harness.metrics import linear_forecast
from tests.eval_harness.models import BenchmarkResult, TrendForecast

DEFAULT_OUT = Path(__file__).resolve().parent / "results"

# Summary fields tracked across runs for trend/forecast.
_TREND_METRICS = [
    "overall_accuracy",
    "score_accuracy",
    "mean_confidence",
    "ece",
    "brier",
    "consistency_overall",
    "false_negative_rate",
]


def _summary_line(result: BenchmarkResult) -> dict:
    confs = [o.confidence for o in result.observations if o.confidence is not None]
    return {
        "run_id": result.run_id,
        "timestamp": result.timestamp,
        "mode": result.mode,
        "n_notes": result.n_notes,
        "n_repeats": result.n_repeats,
        "overall_accuracy": result.accuracy.overall_accuracy,
        "score_accuracy": result.accuracy.score_accuracy,
        "false_negative_rate": result.accuracy.false_negative_rate,
        "mean_confidence": statistics.fmean(confs) if confs else None,
        "ece": result.calibration.ece,
        "brier": result.calibration.brier,
        "consistency_overall": result.consistency_overall,
    }


def append_history(result: BenchmarkResult, out_dir: Path) -> list[dict]:
    out_dir.mkdir(parents=True, exist_ok=True)
    history_path = out_dir / "history.jsonl"
    history: list[dict] = []
    if history_path.exists():
        for line in history_path.read_text().splitlines():
            line = line.strip()
            if line:
                history.append(json.loads(line))
    history.append(_summary_line(result))
    history_path.write_text("\n".join(json.dumps(h) for h in history) + "\n")
    return history


def build_forecasts(history: list[dict]) -> list[TrendForecast]:
    forecasts: list[TrendForecast] = []
    for metric in _TREND_METRICS:
        series = [h.get(metric) for h in history]
        fc = linear_forecast(metric, [v for v in series if v is not None])
        if fc is not None:
            forecasts.append(fc)
    return forecasts


# --------------------------------------------------------------------------- #
# Markdown
# --------------------------------------------------------------------------- #
def _fmt(x: float | None, pct: bool = False) -> str:
    if x is None:
        return "n/a"
    return f"{x:.1%}" if pct else f"{x:.3f}"


def render_markdown(result: BenchmarkResult, history: list[dict]) -> str:
    a = result.accuracy
    cal = result.calibration
    lines: list[str] = []
    add = lines.append

    add(f"# LOCUS ROH — Eval Harness Report  ·  `{result.run_id}`")
    add("")
    add(
        f"- **Mode:** `{result.mode}`"
        + (f" (provider `{result.provider}`)" if result.provider else "")
        + f"  ·  **Notes:** {result.n_notes}  ·  **Repeats:** {result.n_repeats}"
    )
    add(f"- **Generated:** {result.timestamp}")
    if result.mode == "cache":
        add(
            "- ⚠️ **cache mode** measures *determinism* + fixture calibration only. "
            "Run `make benchmark-live` for true accuracy/consistency against the live LLM."
        )
    add("")

    add("## 1. Headline")
    acc = a.overall_accuracy
    cons = result.consistency_overall
    add("| Metric | Value | >95% target |")
    add("|---|---|---|")
    add(f"| Criterion accuracy | {_fmt(acc, pct=True)} | {_pass(acc, 0.95)} |")
    add(f"| Score accuracy | {_fmt(a.score_accuracy, pct=True)} | "
        f"{_pass(a.score_accuracy, 0.95)} |")
    add(f"| Consistency (1 - flip rate) | {_fmt(cons, pct=True)} | {_pass(cons, 0.95)} |")
    add(f"| Confidence calibration (ECE, lower=better) | {_fmt(cal.ece)} | — |")
    add(f"| Brier score (lower=better) | {_fmt(cal.brier)} | — |")
    add(f"| **Under-detection (false negatives)** | {a.false_negative_count} "
        f"(rate {_fmt(a.false_negative_rate, pct=True)}) | 0 is the goal |")
    add("")

    add("## 2. Accuracy by criterion")
    add("| Criterion | Accuracy |")
    add("|---|---|")
    for code, v in a.per_criterion.items():
        add(f"| {code} | {_fmt(v, pct=True)} |")
    add("")
    add(f"- Graded observations: **{a.n_graded}**, correct: **{a.n_correct}**.")
    add(f"- Score predictions graded: **{a.n_scores_graded}**.")
    if a.under_detection_count:
        add(
            f"- ⚠️ **{a.under_detection_count}** true-NOT_MET criteria were not flagged "
            f"as NOT_MET (of which {a.false_negative_count} were called outright safe/MET)."
        )
    add("")

    add("## 3. Confidence histogram")
    add("```")
    add(charts.ascii_histogram(_hist_counts(result)))
    add("```")
    add("")

    add("## 4. Calibration (reliability table)")
    add("Perfect calibration ⇒ accuracy ≈ mean confidence in each bin.")
    add("")
    add("| Conf bin | n | mean conf | accuracy | gap |")
    add("|---|---|---|---|---|")
    for b in cal.bins:
        if b.count == 0:
            continue
        add(
            f"| [{b.lower:.1f}, {b.upper:.1f}) | {b.count} | {_fmt(b.mean_confidence)} | "
            f"{_fmt(b.accuracy)} | {_fmt(b.gap)} |"
        )
    add("")
    add(f"- **ECE:** {_fmt(cal.ece)}  ·  **MCE:** {_fmt(cal.mce)}  ·  **Brier:** {_fmt(cal.brier)}")
    add(f"- Observations with a confidence value: **{cal.n_with_confidence}** / "
        f"{cal.n_graded} graded.")
    add("")

    add("## 5. Consistency (run-to-run)")
    flips = [s for s in result.consistency if s.flip_rate > 0]
    if not flips:
        add(f"All {len(result.consistency)} (note, criterion) cells were stable across "
            f"{result.n_repeats} repeats — flip rate 0.")
        if result.mode == "cache":
            add("(Expected in cache mode: confirms the pipeline is deterministic.)")
    else:
        add("| Note | Criterion | modal | flip rate | distinct | conf σ |")
        add("|---|---|---|---|---|---|")
        for s in flips:
            add(
                f"| {s.note_id} | {s.code} | {s.modal_result} | {_fmt(s.flip_rate, pct=True)} | "
                f"{', '.join(s.distinct_results)} | {_fmt(s.confidence_stdev)} |"
            )
    add("")

    add("## 6. Confidence-floor recommendation (GAP-1)")
    rec = result.floor_recommendation
    add(f"- Target accuracy: **{rec.target_accuracy:.0%}**")
    floor_str = rec.recommended_floor if rec.recommended_floor is not None else "none found"
    add(f"- Recommended floor: **{floor_str}**")
    if rec.recommended_floor is not None:
        add(f"- Accuracy at/above floor: **{_fmt(rec.accuracy_at_or_above_floor, pct=True)}** "
            f"· coverage: **{_fmt(rec.coverage_at_or_above_floor, pct=True)}**")
    add(f"- {rec.note}")
    add("")

    add("## 6b. Confidence floor enforcement + HITL")
    fe = result.floor_effect
    add(f"- Enforced floor: **{fe.floor:.2f}** — sub-floor MET/NOT_MET decisions are "
        "downgraded to INSUFFICIENT_INFO and routed to human review.")
    add(f"- Downgraded: **{fe.downgraded_count}** "
        f"(escalation rate {_fmt(fe.escalation_rate, pct=True)}).")
    add(f"- Accuracy of decisions kept at/above the floor: "
        f"**{_fmt(fe.retained_accuracy, pct=True)}**.")
    add(f"- False negatives: **{fe.false_negatives_before} → {fe.false_negatives_after}** "
        "after flooring (escalation removes silent under-detection).")
    add(f"- HITL review queue: **{result.review_item_count}** item(s) → `review_queue.json` "
        "(prioritized by gold-reference risk band).")
    if result.hitl is not None:
        h = result.hitl
        add(f"- After applying **{h.decisions_applied}** human decision(s): accuracy "
            f"**{_fmt(h.accuracy_after_review, pct=True)}**, "
            f"FN **{h.false_negatives_after_review}**, "
            f"unresolved **{h.unresolved_review_items}**.")
    add("")

    add("## 7. Trend & prediction (across runs)")
    add(f"History depth: **{len(history)}** run(s).")
    if len(history) < 2:
        add("- Need ≥2 runs to fit a trend. Run the benchmark again to start forecasting.")
    else:
        add("")
        add("| Metric | series | next-run forecast | slope/run | R² |")
        add("|---|---|---|---|---|")
        for fc in result.forecasts:
            spark = charts.sparkline(fc.history)
            add(
                f"| {fc.metric} | `{spark}` | **{fc.next_prediction:.3f}** | "
                f"{fc.slope:+.4f} | {fc.r_squared:.2f} |"
            )
    add("")
    add("---")
    add("_Generated by tests/eval_harness · `make benchmark` (cache) · "
        "`make benchmark-live` (live)._")
    return "\n".join(lines)


def _pass(value: float | None, target: float) -> str:
    if value is None:
        return "n/a"
    return "✅" if value >= target else "❌"


def _hist_counts(result: BenchmarkResult) -> list[int]:
    from tests.eval_harness.metrics import confidence_histogram

    return confidence_histogram(result.observations)


# --------------------------------------------------------------------------- #
# HTML (inline SVG)
# --------------------------------------------------------------------------- #
def render_html(result: BenchmarkResult, history: list[dict]) -> str:
    hist_counts = _hist_counts(result)
    hist_svg = charts.svg_bar_chart(hist_counts, "Confidence distribution")

    cal_conf = [b.mean_confidence or 0.0 for b in result.calibration.bins]
    cal_acc = [b.accuracy if b.accuracy is not None else None for b in result.calibration.bins]
    cal_svg = charts.svg_line_chart(
        {"mean confidence": cal_conf, "accuracy": [c or 0.0 for c in cal_acc]},
        "Reliability curve (confidence vs accuracy)",
    )

    trend_series: dict[str, list[float]] = {}
    for metric in ("overall_accuracy", "mean_confidence", "ece", "consistency_overall"):
        vals = [h.get(metric) for h in history]
        if any(v is not None for v in vals):
            trend_series[metric] = [v if v is not None else 0.0 for v in vals]
    trend_svg = charts.svg_line_chart(trend_series, "Trend across runs")

    md_html = render_markdown(result, history).replace("&", "&amp;").replace("<", "&lt;")
    return f"""<!doctype html>
<html><head><meta charset="utf-8"><title>Eval Harness {result.run_id}</title>
<style>
body {{ font-family: system-ui, sans-serif; margin: 24px; max-width: 900px; }}
svg {{ border: 1px solid #eee; margin: 8px 0; background: #fff; }}
pre {{ background: #f6f8fa; padding: 12px; overflow-x: auto; white-space: pre-wrap; }}
.charts {{ display: flex; flex-wrap: wrap; gap: 12px; }}
</style></head><body>
<h1>LOCUS ROH — Eval Harness</h1>
<p><b>{result.run_id}</b> · mode <code>{result.mode}</code> ·
{result.n_notes} notes × {result.n_repeats} repeats · {result.timestamp}</p>
<div class="charts">{hist_svg}{cal_svg}{trend_svg}</div>
<h2>Full report</h2>
<pre>{md_html}</pre>
</body></html>
"""


# --------------------------------------------------------------------------- #
# Orchestration entry
# --------------------------------------------------------------------------- #
def write_reports(result: BenchmarkResult, out_dir: Path) -> dict[str, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    history = append_history(result, out_dir)
    result.forecasts = build_forecasts(history)

    json_path = out_dir / f"run-{result.run_id}.json"
    json_path.write_text(result.model_dump_json(indent=2))

    md = render_markdown(result, history)
    html = render_html(result, history)
    md_path = out_dir / f"report-{result.run_id}.md"
    html_path = out_dir / f"report-{result.run_id}.html"
    md_path.write_text(md)
    html_path.write_text(html)
    (out_dir / "latest.md").write_text(md)
    (out_dir / "latest.html").write_text(html)

    return {"json": json_path, "md": md_path, "html": html_path}


def optional_matplotlib_pngs(result: BenchmarkResult, out_dir: Path) -> list[Path]:
    """If matplotlib is installed, also emit PNGs. Silently skip otherwise."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return []

    paths: list[Path] = []
    counts = _hist_counts(result)
    fig, ax = plt.subplots()
    ax.bar([f"{i / len(counts):.1f}" for i in range(len(counts))], counts, color="#4c78a8")
    ax.set_title("Confidence distribution")
    p = out_dir / f"histogram-{result.run_id}.png"
    fig.savefig(p, dpi=120, bbox_inches="tight")
    plt.close(fig)
    paths.append(p)
    return paths
