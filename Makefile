.PHONY: setup test fmt lint run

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
