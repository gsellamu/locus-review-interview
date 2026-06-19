"""LOCUS ROH evaluation harness.

Automated benchmarking of the accuracy, confidence-calibration, and run-to-run
consistency of the criterion results the system (and the LLM behind it) produces.

Run it via ``make benchmark`` / ``make benchmark-live`` or directly:

    python -m tests.eval_harness.benchmark --repeats 5

See ``tests/eval_harness/README.md`` for the full story.
"""
