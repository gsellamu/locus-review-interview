# LOCUS Review Enablement — Interview Repo

A standalone Django project implementing a miniature version of the Onos review-enablement pipeline, specialized for **LOCUS Risk of Harm (ROH)** scoring. Candidates extend this codebase during the live coding interview.

---

## 5-Minute Setup

```bash
git clone <repo-url> locus-review-interview
cd locus-review-interview

# Install dependencies + migrate + seed the three demo cases
# (demo-high, demo-low, demo-ambiguous)
make setup

# Option A — run entirely offline using cached LLM responses (no key needed)
export LLM_MODE=cache
make run

# Option B — run live with Gemini's free tier (recommended for candidates)
export LLM_PROVIDER=gemini
export GEMINI_API_KEY=...       # get one at https://aistudio.google.com (no credit card)
export LLM_MODE=live
make run

# Option C — run live with an Anthropic key
export LLM_PROVIDER=anthropic    # (or omit — anthropic is the default)
export ANTHROPIC_API_KEY=sk-ant-...
export LLM_MODE=live
make run
```

See `.env.example` for the full list of supported providers (anthropic / gemini / openai / groq / openrouter), their API-key env vars, and default models. Cache mode (Option A) works with any provider since fixtures are served without calling the API.

`make run` calls `python manage.py run_review demo-high` and prints a summary like:

```
Case: demo-high                          Context: INITIAL
Extraction run #1 (COMPLETED, 5 modules, 0.0s)
  ...
Evaluation run #1 (COMPLETED)
  ROH-1  NOT_MET  Active SI with plan; means available per note.
  ROH-2  MET      No HI documented.
  ...
  Risk of Harm score: 4  (rule: "Serious suicidal ideation with plan/means")
```

---

## Architecture Overview

```
ClinicalDocument (plain text note on Case)
        |
        v
extraction_pipeline
  BaseExtractionModule[TOutput]
    SuicidalityModule      -> SuicidalityOutput
    HomicidalityModule     -> HomicidalityOutput
    SelfHarmHistoryModule  -> SelfHarmHistoryOutput
    PsychosisAggressionModule -> PsychosisAggressionOutput
    SelfCareJudgmentModule -> SelfCareJudgmentOutput
  ExtractionPipelineRunner: clinical note -> LLM (structured JSON) -> typed output contract
        |
        v  ExtractionRun + ExtractionModuleResult (N rows)
        |
review_enablement
  ReviewDataAssembler: (dim, context) -> LocusROHReviewData
  CriteriaTreeEvaluator: walks CriteriaNodeDef tree
    enforces input_type + required_fields before calling evaluator
  Evaluators (@register_evaluator)
    ROH-1 ROHSuicidalIdeationEvaluator     (LLM)
    ROH-2 ROHHomicidalIdeationEvaluator    (LLM)
    ROH-3 ROHSuicideAttemptHistoryEvaluator (rule)
    ROH-4 ROHCommandHallucinationsEvaluator (LLM)
    ROH-5 ROHAggressionHistoryEvaluator    (LLM)
    ROH-6 ROHSelfCareCapacityEvaluator     (LLM)
    ROH-7 ROHJudgmentImpulseControlEvaluator (hybrid: rule then LLM)
  RiskOfHarmScorer: criterion results -> ROH 1-5
        |
        v  EvaluationRun + CriterionEvaluation rows
```

Each extraction module issues a single structured LLM call and validates the response against its Pydantic output schema. Evaluators receive a typed `LocusROHReviewData` view of those contracts and return `MET / NOT_MET / INSUFFICIENT_INFO`. The scorer maps criterion results to a 1–5 ROH score.

---

## Repo Tour

| Path | Purpose |
|---|---|
| `src/llm/` | Multi-provider LLM client (anthropic / gemini / openai / groq / openrouter) with cache/record/live modes |
| `src/extraction_pipeline/` | Extraction modules, registry, runner, output contracts |
| `src/review_enablement/` | Assembler, evaluators, criteria tree, scorer, Django models |
| `src/cases/` | Case + ClinicalDocument models |
| `src/cases/management/commands/seed_case.py` | `seed_case` Django management command |
| `src/review_enablement/management/commands/run_review.py` | `run_review` Django management command |
| `fixtures/notes/` | Three hand-written clinical notes + expected-outcome JSON |
| `fixtures/cached_llm_responses/` | Deterministic LLM response cache for offline/test use |
| `scripts/generate_fixtures.py` | Script to regenerate cached responses after note changes |
| `tests/` | Test suite covering modules, evaluators, assembler, tree, scoring, e2e (136 tests) |

---

## Development

Prerequisites: Python 3.12+ (mypy is configured for `python_version = "3.12"`), plus the packages in `requirements.txt` (Django 5, Pydantic 2, Anthropic / Google GenAI / OpenAI SDKs, pytest, ruff, mypy).

```bash
make test   # pytest -xvs tests/  (runs with LLM_MODE=cache via tests/conftest.py — no network)
make fmt    # ruff format src/ tests/
make lint   # ruff check src/ tests/  &&  mypy src/
make run    # python manage.py run_review $(CASE)   (CASE defaults to demo-high)
```

`make setup` seeds three cases from `fixtures/notes/`: `demo-high`, `demo-low`, `demo-ambiguous`. Override `CASE=` on `make run` to switch between them.

Environment variables live in `.env.example` (copied to `.env` for local use): `LLM_PROVIDER`, `LLM_MODE` (`cache` / `record` / `live`), `LLM_MODEL`, and the per-provider API key vars.

---

## Regenerating Fixtures

If you change a clinical note or an extraction module, regenerate the cached LLM responses using the generation script (works offline, no API charges):

```bash
python scripts/generate_fixtures.py
```

This is the canonical way to regenerate fixtures — it is deterministic and does not require a live API key.

To spot-check a specific case against a live Anthropic key (record mode):

```bash
LLM_MODE=record python manage.py run_review demo-high
```

See `scripts/generate_fixtures.py` for the full workflow including computing evaluator data hashes.

### Provider-aware cache layout

When `LLM_PROVIDER` is set, the client scopes cache files into a provider subdirectory so provider-specific recordings do not overwrite the shared baseline that ships in the repo:

- `LLM_MODE=cache` + `LLM_PROVIDER=<name>`: reads prefer `fixtures/cached_llm_responses/<name>/<key>.json`, falling back to the shared `fixtures/cached_llm_responses/<key>.json`.
- `LLM_MODE=cache` with no `LLM_PROVIDER`: uses the shared layout directly (today's behavior — shipped fixtures continue to work untouched).
- `LLM_MODE=record` + `LLM_PROVIDER=<name>`: writes land in `fixtures/cached_llm_responses/<name>/...`.
- `LLM_MODE=record` with no `LLM_PROVIDER`: writes land at the top-level shared path (today's behavior).

On a total cache miss the client raises `LLMCacheMiss` listing both paths it checked so you can tell whether to regenerate fixtures or unset `LLM_PROVIDER`. `scripts/generate_fixtures.py` honors the same rules — setting `LLM_PROVIDER` before running it will emit fixtures under the provider subdir.
