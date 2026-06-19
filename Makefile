.PHONY: setup test fmt lint run dataset benchmark benchmark-live benchmark-hitl \
	benchmark-clean gold-ref standards

setup:  ## Install deps, migrate, seed demo cases
	python -m pip install -r requirements.txt
	python manage.py migrate
	python manage.py seed_case fixtures/notes/roh_high_risk.txt --case-id=demo-high
	python manage.py seed_case fixtures/notes/roh_low_risk.txt --case-id=demo-low
	python manage.py seed_case fixtures/notes/roh_ambiguous.txt --case-id=demo-ambiguous

test:
	python -m pytest -xvs tests/

fmt:
	ruff format src/ tests/

lint:
	ruff check src/ tests/
	mypy src/

CASE ?= demo-high
run:  ## Run an end-to-end review; override with CASE=demo-low, CASE=demo-ambiguous, etc.
	python manage.py run_review $(CASE)

# ----------------------------------------------------------------------------
# Eval harness: accuracy / confidence-calibration / consistency benchmarking
# ----------------------------------------------------------------------------
REPEATS ?= 1
DATASET_COUNT ?= 50
FLOOR ?= 0.9

dataset:  ## Generate the synthetic labeled benchmark dataset (deterministic)
	python -m tests.eval_harness.generate_dataset --count $(DATASET_COUNT)

gold-ref:  ## Generate the gold-reference ROH score table (scores 1-5 + variations)
	python -m tests.eval_harness.gold_reference

standards:  ## Fetch top-3 clinical ROH standards (LLM if live; placeholder offline)
	python -m tests.eval_harness.clinical_standards

benchmark: dataset gold-ref standards  ## Offline benchmark + floor + HITL queue (no key)
	python manage.py migrate
	python -m tests.eval_harness.benchmark --repeats $(REPEATS) --floor $(FLOOR)
	@echo "Report: tests/eval_harness/results/latest.html  ·  Queue: tests/eval_harness/results/review_queue.json"

benchmark-hitl: dataset gold-ref  ## Demo HITL: resolve queued items to truth, show recovery
	python manage.py migrate
	python -m tests.eval_harness.benchmark --repeats $(REPEATS) --floor $(FLOOR) --auto-review

benchmark-live:  ## Live benchmark over the 3 real notes (needs a provider API key)
	python manage.py migrate
	LLM_MODE=live python -m tests.eval_harness.benchmark --use-shipped --repeats $(REPEATS) --floor $(FLOOR)
	@echo "Report: tests/eval_harness/results/latest.html"

benchmark-clean:  ## Remove generated dataset + results
	rm -rf tests/eval_harness/dataset tests/eval_harness/results
