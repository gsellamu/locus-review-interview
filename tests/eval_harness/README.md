# Eval Harness — accuracy, confidence calibration & consistency

A QA benchmarking suite that measures how good (and how *trustworthy*) the
system's ROH criterion decisions are — with a focus on the confidence the LLM
reports and whether it can be relied on.

> Folder note: the package is `tests/eval_harness/` (underscore), not
> `tests/eval-harness/` — a hyphen is not a legal Python module name, so the
> package would not be importable.

## What it measures

| Dimension | Metric(s) | Why |
|---|---|---|
| **Accuracy** | overall + per-criterion accuracy; **false-negative / under-detection rate**; score accuracy | Are the calls right? Under-detection is the costly error in a payer setting, so it is tracked on its own. |
| **Confidence calibration** | reliability table, **ECE**, MCE, **Brier**, confidence histogram | Does a 0.9 confidence actually mean 90% right? A score you can't trust is worse than none. |
| **Consistency** | per-(note, criterion) flip rate across N repeats; overall stability | Same input → same output? In cache mode this proves determinism; in live mode it exposes real LLM variance. |
| **Prediction** | confidence→accuracy floor recommendation; least-squares trend forecast across runs | Turns the data into a decision: what confidence floor holds the bar, and where are metrics trending. |
| **Floor enforcement (0.9)** | downgrade sub-floor decisions → INSUFFICIENT_INFO; FN before/after; escalation rate | Don't trust a low-confidence call — escalate it. Directly cuts under-detection. |
| **HITL** | review queue (prioritized by gold band) + apply human overrides → recomputed score/accuracy | Confidence + reason checked by a human; score changed; loop closed. |
| **Gold reference** | scores 1–5 + condition variations, derived from the real scorer | Canonical "criteria → score" table; add-on guidance + HITL prioritization. |
| **Clinical standards** | top-3 evidence-based ROH standards (LLM live; verifiable placeholder offline) | Add-on clinical guidance. **LLM output requires clinician verification.** |

## Quick start

```bash
# Offline (no API key): 50 labeled notes → benchmark → floor 0.9 → HITL queue → reports
make benchmark

# Demo the HITL loop end-to-end (resolve queued items to truth, show recovery)
make benchmark-hitl

# Build just the gold-reference score table / clinical-standards artifact
make gold-ref
LLM_MODE=live
make standards            # LLM_MODE=live ... make standards  → real LLM (else placeholder)

# Tune the enforced floor / repeats / dataset size
make benchmark FLOOR=0.95 REPEATS=5 DATASET_COUNT=200

# Bigger dataset
make dataset DATASET_COUNT=200 && make benchmark

# Live benchmark over the 3 real clinical notes (needs LLM_PROVIDER + API key)
make benchmark-live REPEATS=5

# Clean generated artifacts
make benchmark-clean
```

Outputs land in `tests/eval_harness/results/`:
`latest.html` (inline-SVG histogram + reliability + trend charts), `latest.md`,
`report-<run>.md/.html`, `run-<run>.json`, and `history.jsonl` (the trend source).

## Why a synthetic dataset?

The repo ships only **3** real notes, and a cache whose answers equal the ground
truth makes accuracy a meaningless 100%. So `generate_dataset.py` builds **50**
(configurable) labeled notes across clinical archetypes, computes ground truth
analytically + via the real `RiskOfHarmScorer`, and writes offline LLM fixtures
in which a **seeded, controlled fraction of LLM judgments are deliberately wrong**
— biased toward false negatives. Rule-decided criteria (ROH-3; ROH-7 when
severely impaired) are never corrupted, mirroring reality. Same `--seed` →
identical dataset.

The dataset + its cache live under `tests/eval_harness/dataset/` (gitignored,
reproducible) and never touch the committed `fixtures/`. The harness repoints the
LLM cache there at runtime — `src/` is never modified.

For a **real** accuracy/consistency picture, point it at real labeled notes and
run `make benchmark-live`.

## How it runs the system

It drives the *actual* pipeline (`extraction → assemble → criteria tree →
scorer`) inside a rolled-back transaction, so it benchmarks real behavior without
polluting `db.sqlite3`.

## Files

| File | Role |
|---|---|
| `benchmark.py` | CLI entry point + CI gate (`--fail-under`, `--require-deterministic`, `--floor`, `--apply-reviews`) |
| `generate_dataset.py` | builds the synthetic labeled corpus + offline cache |
| `pipeline.py` | runs the real pipeline per note, returns typed observations |
| `metrics.py` | pure metric functions (accuracy, calibration, consistency, forecast, floor) |
| `hitl.py` | floor enforcement, review-queue, apply human overrides, recompute scores |
| `gold_reference.py` | gold-reference score table (scores 1–5 + condition variations) |
| `clinical_standards.py` | top-3 ROH clinical standards (LLM live / verifiable placeholder) |
| `report.py` | persists JSON/history, builds forecasts, renders MD + HTML |
| `charts.py` | dependency-free ASCII + inline-SVG charts (matplotlib optional) |
| `models.py` | typed result contracts (Pydantic) |
| `dataset.py` | dataset locations + runtime cache isolation |
| `bootstrap.py` | Django setup for standalone runs |
| `test_harness_smoke.py` | unit tests for metrics/floor/HITL/gold-ref + a determinism gate (runs under `make test`) |

## The HITL loop (how a human changes a score)

```bash
make benchmark                                   # writes results/review_queue.json
# a clinician edits a decisions file, e.g. results/decisions.json:
#   [{"item_id": "synth_0007#0#ROH-1", "result": "NOT_MET", "reviewer": "dr_x"}]
python -m tests.eval_harness.benchmark --apply-reviews tests/eval_harness/results/decisions.json
```
Items land in the queue when confidence < floor (0.9), prioritized by the
gold-reference risk band. Applying decisions overrides the result and **recomputes
the score with the real scorer**. `--auto-review` simulates a perfect reviewer
(resolves to ground truth) for demos/tests.

## Use as a CI quality gate

```bash
python -m tests.eval_harness.benchmark --fail-under 0.90 --require-deterministic
```
Exits non-zero if criterion accuracy drops below 90% or any result flips across
repeats — wire it into CI to catch regressions in model quality, not just code.
