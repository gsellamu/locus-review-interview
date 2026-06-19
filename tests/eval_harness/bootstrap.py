"""Django bootstrapping for standalone (non-pytest) harness runs.

Mirrors scripts/generate_fixtures.py: set the settings module + src path, then
``django.setup()`` exactly once. Safe to call under pytest (where Django is
already configured) — it is a no-op once the app registry is ready.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]


def ensure_django() -> None:
    """Configure Django once. Idempotent across standalone + pytest contexts."""
    os.environ.setdefault("DJANGO_SETTINGS_MODULE", "locus_interview.settings")
    # Default to offline; the caller may override via the LLM_MODE env var.
    os.environ.setdefault("LLM_MODE", "cache")

    src = str(REPO_ROOT / "src")
    if src not in sys.path:
        sys.path.insert(0, src)
    root = str(REPO_ROOT)
    if root not in sys.path:
        sys.path.insert(0, root)

    import django
    from django.apps import apps

    if not apps.ready:
        django.setup()


def quiet_logging() -> None:
    """Silence the app's per-module INFO logs so benchmark output stays readable."""
    import logging

    logging.getLogger("extraction_pipeline").setLevel(logging.WARNING)
    logging.getLogger("review_enablement").setLevel(logging.WARNING)
