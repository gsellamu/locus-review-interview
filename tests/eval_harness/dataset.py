"""Synthetic-dataset locations + cache isolation.

The generated 50-note corpus and its offline LLM cache live entirely under
``tests/eval_harness/dataset/`` so they never mix with the shipped fixtures in
``fixtures/`` (which are committed). ``activate_dataset_cache()`` repoints the
LLM client's cache directory at the dataset's cache at runtime — a test-only
monkeypatch; ``src/`` is never modified.
"""

from __future__ import annotations

from pathlib import Path

DATASET_DIR = Path(__file__).resolve().parent / "dataset"
DATASET_NOTES = DATASET_DIR / "notes"
DATASET_CACHE = DATASET_DIR / "cache"


def activate_dataset_cache(cache_dir: Path = DATASET_CACHE) -> None:
    """Point llm.client at ``cache_dir`` for cache reads/writes.

    Call after ``ensure_django()`` and before running the pipeline. Safe and
    idempotent. With no LLM_PROVIDER set, the client uses the shared layout
    rooted at this dir, which is exactly where the generator writes.
    """
    import llm.client as client

    client._CACHE_DIR = cache_dir
