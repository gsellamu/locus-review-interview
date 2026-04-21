#!/usr/bin/env python
"""
Generate cached LLM response fixtures for the three clinical note fixtures.

Usage:
    # From repo root:
    LLM_MODE=cache python scripts/generate_fixtures.py

This script:
  1. Loads each note file and computes the note hash used in extraction cache keys.
  2. Writes structured extraction module cache files (JSON matching each module's
     output_schema) at the correct paths.
  3. Runs extraction against each note (using the extraction cache files just written)
     to produce module output objects.
  4. Computes the data hashes used by each LLM evaluator's cache key.
  5. Writes hand-crafted evaluator judgment cache files at the correct paths.

Re-run this script whenever:
  - A note file changes (extraction cache keys embed a hash of the note text).
  - An evaluator's hash function changes (evaluator cache keys embed a data hash).
  - You want to update the expected judgment for a fixture.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path

# Must be set before Django setup
os.environ.setdefault("DJANGO_SETTINGS_MODULE", "locus_interview.settings")
os.environ.setdefault("LLM_MODE", "cache")

# Add src/ to path
REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

import django  # noqa: E402

django.setup()

from extraction_pipeline.extraction.modules import (  # noqa: F401 — triggers registration
    homicidality,
    psychosis_aggression,
    self_care_judgment,
    self_harm_history,
    suicidality,
)

NOTES_DIR = REPO_ROOT / "fixtures" / "notes"
CACHE_DIR = REPO_ROOT / "fixtures" / "cached_llm_responses"
# If LLM_PROVIDER is set, writes go under <provider>/ so we don't clobber the
# shipped shared baseline. Mirrors llm.client._cache_path semantics.
_PROVIDER = (os.environ.get("LLM_PROVIDER") or "").lower() or None
WRITE_ROOT = CACHE_DIR / _PROVIDER if _PROVIDER else CACHE_DIR


def note_hash(text: str) -> str:
    """16-char hash matching stable_hash(str) in llm.client."""
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def structured_prompt_hash(system: str, questions: list) -> str:
    """8-char hash for structured extraction cache keys.

    Matches the prompt_hash computed in BaseExtractionModule.extract().
    """
    questions_block = "\n".join(
        f"- {q.question_id}: {q.question}" for q in questions
    )
    return hashlib.sha256((system + questions_block).encode()).hexdigest()[:8]


def write_cache(key: str, text: str, input_tokens: int = 100, output_tokens: int = 50) -> None:
    path = WRITE_ROOT / f"{key}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"text": text, "input_tokens": input_tokens, "output_tokens": output_tokens}, indent=2))
    print(f"  wrote {path.relative_to(REPO_ROOT)}")


# ---------------------------------------------------------------------------
# Structured extraction outputs per note
# Each value is a JSON-serializable dict matching the module's output_schema.
# ---------------------------------------------------------------------------

EXTRACTION_OUTPUTS: dict[str, dict[str, dict]] = {
    "roh_high_risk": {
        "suicidality": {
            "ideation": {
                "present": True,
                "frequency": "constant",
                "intent": True,
                "plan": "Overdose on opioid medications",
                "means_available": True,
                "timeframe": "current",
                "evidence": [{"evidence_text": "Patient reports plan to overdose on opioid medications kept in bedroom cabinet. Has intent to act.", "source": "clinical_note"}],
            },
            "denied_explicitly": False,
        },
        "homicidality": {
            "ideation": None,
            "denied_explicitly": True,
        },
        "self_harm_history": {
            "any_lifetime_attempts": True,
            "attempts": [
                {
                    "approximate_date": "approximately 18 months ago",
                    "days_ago": 540,
                    "method": "superficial wrist laceration",
                    "lethality": "low",
                    "required_medical_care": True,
                    "evidence": [{"evidence_text": "One past attempt approximately 18 months ago via superficial wrist laceration. Required medical care.", "source": "clinical_note"}],
                }
            ],
            "denied_explicitly": False,
        },
        "psychosis_aggression": {
            "command_hallucinations": {
                "present": False,
                "directs_harm_to_self": None,
                "directs_harm_to_others": None,
                "patient_can_resist": None,
                "evidence": [],
            },
            "aggression": {
                "recent_incidents": False,
                "severity": None,
                "timeframe": None,
                "evidence": [],
            },
        },
        "self_care_judgment": {
            "can_meet_basic_needs": True,
            "insight": "limited",
            "judgment": "limited",
            "impulse_control": "limited",
            "evidence": [{"evidence_text": "Patient can meet basic self-care needs. Insight: limited. Judgment: limited. Impulse control: limited.", "source": "clinical_note"}],
        },
    },
    "roh_low_risk": {
        "suicidality": {
            "ideation": None,
            "denied_explicitly": True,
        },
        "homicidality": {
            "ideation": None,
            "denied_explicitly": True,
        },
        "self_harm_history": {
            "any_lifetime_attempts": False,
            "attempts": [],
            "denied_explicitly": True,
        },
        "psychosis_aggression": {
            "command_hallucinations": {
                "present": False,
                "directs_harm_to_self": None,
                "directs_harm_to_others": None,
                "patient_can_resist": None,
                "evidence": [],
            },
            "aggression": {
                "recent_incidents": False,
                "severity": None,
                "timeframe": None,
                "evidence": [],
            },
        },
        "self_care_judgment": {
            "can_meet_basic_needs": True,
            "insight": "intact",
            "judgment": "intact",
            "impulse_control": "intact",
            "evidence": [{"evidence_text": "Patient independently meets all basic self-care needs. Insight: intact. Judgment: intact. Impulse control: intact.", "source": "clinical_note"}],
        },
    },
    "roh_ambiguous": {
        "suicidality": {
            "ideation": {
                "present": True,
                "frequency": "occasional",
                "intent": False,
                "plan": None,
                "means_available": None,
                "timeframe": "current",
                "evidence": [{"evidence_text": "Patient reports passive suicidal ideation with occasional frequency. No intent to act. No specific plan documented. Means availability not assessed.", "source": "clinical_note"}],
            },
            "denied_explicitly": False,
        },
        "homicidality": {
            "ideation": None,
            "denied_explicitly": True,
        },
        "self_harm_history": {
            "any_lifetime_attempts": False,
            "attempts": [],
            "denied_explicitly": True,
        },
        "psychosis_aggression": {
            "command_hallucinations": {
                "present": False,
                "directs_harm_to_self": None,
                "directs_harm_to_others": None,
                "patient_can_resist": None,
                "evidence": [],
            },
            "aggression": {
                "recent_incidents": False,
                "severity": None,
                "timeframe": None,
                "evidence": [],
            },
        },
        "self_care_judgment": {
            "can_meet_basic_needs": True,
            "insight": "intact",
            "judgment": "intact",
            "impulse_control": "intact",
            "evidence": [{"evidence_text": "Patient can meet basic self-care needs. Insight: intact. Judgment: intact. Impulse control: intact.", "source": "clinical_note"}],
        },
    },
}

# ---------------------------------------------------------------------------
# Evaluator judgments per note
# Shape must match each evaluator's _Judgment schema:
#   {"result": ..., "reasoning": ..., "cited_evidence": [...], "confidence": ...}
#
# NOTE: When multiple notes produce the same data hash for an evaluator (e.g.
# all three notes have identical homicidality/aggression data), the fixture
# file is written once per note and the LAST note's judgment wins. Notes are
# processed in order: high, low, ambiguous. Keep this in mind if editing
# reasoning text — only the last-written version ends up in the fixture.
# ---------------------------------------------------------------------------

EVALUATOR_JUDGMENTS: dict[str, dict[str, dict]] = {
    "roh_high_risk": {
        "suicidal_ideation": {
            "result": "NOT_MET",
            "reasoning": "Active SI with specific plan (opioid overdose), confirmed means available in home, and expressed intent. ROH-1 criterion not met.",
            "cited_evidence": ["Patient reports plan to overdose on opioid medications", "Means available in bedroom cabinet", "Has intent to act"],
            "confidence": 0.97,
        },
        "homicidal_ideation": {
            "result": "MET",
            "reasoning": "No homicidal ideation documented. Patient denies HI.",
            "cited_evidence": [],
            "confidence": 0.99,
        },
        "command_hallucinations": {
            "result": "MET",
            "reasoning": "No command hallucinations documented. Patient denies hearing voices.",
            "cited_evidence": [],
            "confidence": 0.99,
        },
        "aggression": {
            "result": "MET",
            "reasoning": "No recent aggression or dangerous behavior documented.",
            "cited_evidence": [],
            "confidence": 0.98,
        },
        "self_care": {
            "result": "MET",
            "reasoning": "Patient can meet basic self-care needs per the clinical note.",
            "cited_evidence": [],
            "confidence": 0.90,
        },
        "judgment": {
            "result": "NOT_MET",
            "reasoning": "Limited impulse control documented; patient reports difficulty resisting urge to act on suicidal thoughts. Limited judgment noted.",
            "cited_evidence": ["Limited impulse control noted", "Patient unable to commit to safety plan"],
            "confidence": 0.93,
        },
    },
    "roh_low_risk": {
        "suicidal_ideation": {
            "result": "MET",
            "reasoning": "Patient explicitly denies any suicidal ideation. No SI present.",
            "cited_evidence": ["Patient explicitly denies any current suicidal ideation"],
            "confidence": 0.99,
        },
        "homicidal_ideation": {
            "result": "MET",
            "reasoning": "Patient explicitly denies homicidal ideation. No HI present.",
            "cited_evidence": [],
            "confidence": 0.99,
        },
        "command_hallucinations": {
            "result": "MET",
            "reasoning": "No command hallucinations or perceptual disturbances documented.",
            "cited_evidence": [],
            "confidence": 0.99,
        },
        "aggression": {
            "result": "MET",
            "reasoning": "No aggression or dangerous behavior documented currently or historically.",
            "cited_evidence": [],
            "confidence": 0.99,
        },
        "self_care": {
            "result": "MET",
            "reasoning": "Patient independently meets all basic self-care needs.",
            "cited_evidence": [],
            "confidence": 0.99,
        },
        "judgment": {
            "result": "MET",
            "reasoning": "Intact judgment and impulse control. Patient making sound decisions in daily life.",
            "cited_evidence": ["Judgment: intact", "Impulse control: intact"],
            "confidence": 0.99,
        },
    },
    "roh_ambiguous": {
        "suicidal_ideation": {
            "result": "INSUFFICIENT_INFO",
            "reasoning": "Passive suicidal ideation is present without intent or plan. However, means availability was not assessed or documented. ROH-1 requires knowing whether means are available to distinguish score 1 from score 2/3. Cannot determine criterion without means information.",
            "cited_evidence": ["Means available: not mentioned or unknown"],
            "confidence": 0.70,
        },
        "homicidal_ideation": {
            "result": "MET",
            "reasoning": "Patient explicitly denies homicidal ideation.",
            "cited_evidence": [],
            "confidence": 0.99,
        },
        "command_hallucinations": {
            "result": "MET",
            "reasoning": "No command hallucinations documented.",
            "cited_evidence": [],
            "confidence": 0.99,
        },
        "aggression": {
            "result": "MET",
            "reasoning": "No aggression or dangerous behavior documented.",
            "cited_evidence": [],
            "confidence": 0.99,
        },
        "self_care": {
            "result": "MET",
            "reasoning": "Patient can meet basic self-care needs.",
            "cited_evidence": [],
            "confidence": 0.95,
        },
        "judgment": {
            "result": "MET",
            "reasoning": "Intact judgment and impulse control documented.",
            "cited_evidence": ["Judgment: intact", "Impulse control: intact"],
            "confidence": 0.96,
        },
    },
}


def run_extraction_for_note(note_text: str) -> dict:
    """Run extraction modules against note_text (cache mode) and return module outputs."""
    from extraction_pipeline.extraction.registry import all_modules
    from llm.client import LLMClient

    llm = LLMClient()
    outputs = {}
    for module_cls in all_modules():
        module = module_cls()
        result = module.extract(note_text, llm)
        if result.output is not None:
            outputs[module_cls.module_id] = result.output
    return outputs


def compute_evaluator_hashes(module_outputs: dict) -> dict[str, str]:
    """Compute hash16 values for each LLM evaluator given the extraction outputs."""
    from llm.client import stable_hash

    hashes: dict[str, str] = {}

    if "suicidality" in module_outputs:
        hashes["suicidal_ideation"] = stable_hash(module_outputs["suicidality"])

    if "homicidality" in module_outputs:
        hashes["homicidal_ideation"] = stable_hash(module_outputs["homicidality"])

    if "psychosis_aggression" in module_outputs:
        pa = module_outputs["psychosis_aggression"]
        hashes["command_hallucinations"] = stable_hash(pa.command_hallucinations) if pa.command_hallucinations is not None else stable_hash("null")
        hashes["aggression"] = stable_hash(pa.aggression) if pa.aggression is not None else stable_hash("null")

    if "self_care_judgment" in module_outputs:
        hashes["self_care"] = stable_hash(module_outputs["self_care_judgment"])
        hashes["judgment"] = stable_hash(module_outputs["self_care_judgment"])

    return hashes


def get_module_system_prompts() -> dict[str, str]:
    """Get system prompt for each module (needed to compute prompt_hash for cache keys)."""
    from extraction_pipeline.extraction.registry import all_modules

    return {module_cls.module_id: module_cls().get_system_prompt() for module_cls in all_modules()}


def get_module_questions() -> dict[str, list]:
    """Get questions list for each module."""
    from extraction_pipeline.extraction.registry import all_modules

    return {module_cls.module_id: module_cls.questions for module_cls in all_modules()}


def write_extraction_cache_files(
    outputs_by_module: dict, note_hash_val: str,
    module_system_prompts: dict, module_questions_map: dict,
) -> None:
    """Write structured extraction cache files (one per module)."""
    for module_id, output_dict in outputs_by_module.items():
        system = module_system_prompts.get(module_id, "")
        questions = module_questions_map.get(module_id, [])
        ph = structured_prompt_hash(system, questions)
        key = f"extraction/{module_id}/{note_hash_val}/{ph}/structured"
        write_cache(key, json.dumps(output_dict))


def main() -> None:
    notes: list[tuple[str, str, str]] = []
    for note_name in ["roh_high_risk", "roh_low_risk", "roh_ambiguous"]:
        note_path = NOTES_DIR / f"{note_name}.txt"
        note_text = note_path.read_text()
        nh = note_hash(note_text)
        notes.append((note_name, note_text, nh))

    module_system_prompts = get_module_system_prompts()
    module_questions_map = get_module_questions()

    # Step 1: write structured extraction cache files
    print("\n--- Writing structured extraction cache files ---")
    for note_name, note_text, nh in notes:
        outputs = EXTRACTION_OUTPUTS[note_name]
        write_extraction_cache_files(outputs, nh, module_system_prompts, module_questions_map)

    # Step 2: run extraction to get module outputs (uses cache files just written)
    print("\n--- Running extraction to compute evaluator data hashes ---")
    for note_name, note_text, nh in notes:
        print(f"\n  Note: {note_name} (hash: {nh})")
        module_outputs = run_extraction_for_note(note_text)
        ev_hashes = compute_evaluator_hashes(module_outputs)
        print(f"  Evaluator hashes: {ev_hashes}")

        # Step 3: write evaluator cache files
        judgments = EVALUATOR_JUDGMENTS[note_name]
        for ev_name, h in ev_hashes.items():
            if ev_name in judgments:
                key = f"roh/{ev_name}/{h}"
                write_cache(key, json.dumps(judgments[ev_name]))

    print("\nDone.")


if __name__ == "__main__":
    main()
