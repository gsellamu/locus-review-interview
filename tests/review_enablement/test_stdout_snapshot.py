"""
Snapshot test for run_review stdout format.

Captures the command's stdout, strips volatile fields (run PKs, processing times),
and asserts the structure matches a committed expected snapshot.

Run with LLM_MODE=cache (forced in conftest.py).
"""

from __future__ import annotations

import re
from io import StringIO
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
NOTES_DIR = REPO_ROOT / "fixtures" / "notes"

_VOLATILE = [
    (r"\x1b\[[0-9;]*m", ""),
    (r"run #\d+", "run #<id>"),
    (r"\d+\.\d+s\b", "<t>s"),
]


def _normalize(text: str) -> str:
    for pattern, replacement in _VOLATILE:
        text = re.sub(pattern, replacement, text)
    return text


def _run_and_capture(case_id: str, note_stem: str) -> str:
    from django.core.management import call_command

    from cases.models import Case, ClinicalDocument

    note_text = (NOTES_DIR / f"{note_stem}.txt").read_text()
    case, _ = Case.objects.get_or_create(case_id=case_id, defaults={"review_context": "INITIAL"})
    ClinicalDocument.objects.create(case=case, text=note_text)

    buf = StringIO()
    call_command("run_review", case_id, stdout=buf)
    return buf.getvalue()


# ---- demo-high snapshot ----

EXPECTED_HIGH = _normalize(
    "Case: snap-stdout-high                         Context: INITIAL\n"
    "Extraction run #<id> (COMPLETED, 5 modules, <t>s)\n"
    "  \u2714 homicidality             \u2192 Current Homicidality\n"
    "  \u2714 psychosis_aggression     \u2192 Psychosis and Aggression\n"
    "  \u2714 self_care_judgment       \u2192 Self-Care Capacity and Judgment\n"
    "  \u2714 self_harm_history        \u2192 Self-Harm and Attempt History\n"
    "  \u2714 suicidality              \u2192 Current Suicidality\n"
    "\n"
    "Review data: LocusROHReviewData             field_sources: all extracted\n"
    "\n"
    "Evaluation run #<id> (COMPLETED)\n"
    "  ROH-1  NOT_MET              Active SI with specific plan (opioid overdose), "
    "confirmed means available in hom\n"
    "  ROH-2  MET                  Patient explicitly denies homicidal ideation.\n"
    "  ROH-3  MET                  No recent serious attempts; historical attempts only.\n"
    "  ROH-4  MET                  No command hallucinations documented.\n"
    "  ROH-5  MET                  No aggression or dangerous behavior documented.\n"
    "  ROH-6  MET                  Patient can meet basic self-care needs per the clinical note.\n"
    "  ROH-7  NOT_MET              Limited impulse control documented; patient reports "
    "difficulty resisting urge to\n"
    "  Tree: NOT_MET (AND root \u2014 2 children not met)\n"
    '  Risk of Harm score: 4  (rule: "Serious suicidal ideation with plan/means")\n'
)


@pytest.mark.django_db
def test_run_review_stdout_snapshot_high():
    out = _run_and_capture("snap-stdout-high", "roh_high_risk")
    assert _normalize(out) == EXPECTED_HIGH, f"Stdout mismatch:\n{_normalize(out)!r}"


# ---- demo-low snapshot ----

EXPECTED_LOW = _normalize(
    "Case: snap-stdout-low                          Context: INITIAL\n"
    "Extraction run #<id> (COMPLETED, 5 modules, <t>s)\n"
    "  \u2714 homicidality             \u2192 Current Homicidality\n"
    "  \u2714 psychosis_aggression     \u2192 Psychosis and Aggression\n"
    "  \u2714 self_care_judgment       \u2192 Self-Care Capacity and Judgment\n"
    "  \u2714 self_harm_history        \u2192 Self-Harm and Attempt History\n"
    "  \u2714 suicidality              \u2192 Current Suicidality\n"
    "\n"
    "Review data: LocusROHReviewData             field_sources: all extracted\n"
    "\n"
    "Evaluation run #<id> (COMPLETED)\n"
    "  ROH-1  MET                  Patient explicitly denies any suicidal ideation. "
    "No SI present.\n"
    "  ROH-2  MET                  Patient explicitly denies homicidal ideation.\n"
    "  ROH-3  MET                  No documented suicide attempts or serious self-harm.\n"
    "  ROH-4  MET                  No command hallucinations documented.\n"
    "  ROH-5  MET                  No aggression or dangerous behavior documented.\n"
    "  ROH-6  MET                  Patient independently meets all basic self-care needs.\n"
    "  ROH-7  MET                  Intact judgment and impulse control. Patient making "
    "sound decisions in daily lif\n"
    "  Tree: MET (AND root \u2014 0 children not met)\n"
    '  Risk of Harm score: 1  (rule: "All criteria met")\n'
)


@pytest.mark.django_db
def test_run_review_stdout_snapshot_low():
    out = _run_and_capture("snap-stdout-low", "roh_low_risk")
    assert _normalize(out) == EXPECTED_LOW, f"Stdout mismatch:\n{_normalize(out)!r}"
