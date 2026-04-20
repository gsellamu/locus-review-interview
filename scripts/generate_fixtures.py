#!/usr/bin/env python
"""
Generate cached LLM response fixtures for the three clinical note fixtures.

Usage:
    # From repo root:
    LLM_MODE=cache python scripts/generate_fixtures.py

This script:
  1. Loads each note file and computes the note hash used in extraction cache keys.
  2. Writes hand-crafted extraction module cache files at the correct paths.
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


def prompt_hash(system: str, question: str) -> str:
    """8-char hash used to scope extraction cache keys by prompt text."""
    return hashlib.sha256((system + question).encode()).hexdigest()[:8]


def write_cache(key: str, text: str, input_tokens: int = 100, output_tokens: int = 50) -> None:
    path = WRITE_ROOT / f"{key}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"text": text, "input_tokens": input_tokens, "output_tokens": output_tokens}, indent=2))
    print(f"  wrote {path.relative_to(REPO_ROOT)}")


# ---------------------------------------------------------------------------
# Extraction module answers per note
# Each value is a dict: question_id -> LLM answer text
# The text must be parseable by the module's post_process().
# ---------------------------------------------------------------------------

EXTRACTION_ANSWERS: dict[str, dict[str, dict[str, str]]] = {
    "roh_high_risk": {
        "suicidality": {
            "si_present": (
                "Yes. Patient reports current suicidal ideation with intent. "
                "Frequency: constant. Intent: has intent to act. "
                "Plan: overdose on opioid medications. "
                "Means available: means available in home (opioid medications in bedroom cabinet). "
                "Timeframe: current."
            ),
            "si_denial": "No. Patient does not deny suicidal ideation.",
        },
        "homicidality": {
            "hi_present": "No homicidal ideation documented.",
            "hi_denial": "Yes. Patient denies homicidal ideation.",
        },
        "self_harm_history": {
            "attempts_present": (
                "Yes. One past attempt approximately 18 months ago (approximately 540 days ago). "
                "Method: superficial wrist laceration. Lethality: low. Required medical care: yes."
            ),
            "attempts_denial": "No. Patient does not deny history of attempts.",
        },
        "psychosis_aggression": {
            "command_hallucinations": "No command hallucinations documented. Patient denies hearing voices.",
            "aggression_history": "No recent aggression or dangerous behavior documented.",
        },
        "self_care_judgment": {
            "self_care": "Yes. Patient can meet basic self-care needs.",
            "insight_judgment": (
                "Insight: limited. "
                "Judgment: limited; patient reports difficulty resisting urge to act. "
                "Impulse control: limited; patient states he does not know how much longer he can wait."
            ),
        },
    },
    "roh_low_risk": {
        "suicidality": {
            "si_present": "No suicidal ideation. Patient is not experiencing suicidal ideation.",
            "si_denial": "Yes. Patient explicitly denies any current suicidal ideation.",
        },
        "homicidality": {
            "hi_present": "No homicidal ideation documented.",
            "hi_denial": "Yes. Patient explicitly denies homicidal ideation.",
        },
        "self_harm_history": {
            "attempts_present": "No history of suicide attempts or self-harm.",
            "attempts_denial": "Yes. Patient denies any lifetime history of suicide attempts or self-harm.",
        },
        "psychosis_aggression": {
            "command_hallucinations": "No command hallucinations. No perceptual disturbances documented.",
            "aggression_history": "No aggression or dangerous behavior reported currently or historically.",
        },
        "self_care_judgment": {
            "self_care": "Yes. Patient can independently meet all basic self-care needs.",
            "insight_judgment": (
                "Insight: intact. "
                "Judgment: intact; patient is making sound decisions in personal and professional life. "
                "Impulse control: intact; no impulsive behaviors reported."
            ),
        },
    },
    "roh_ambiguous": {
        "suicidality": {
            "si_present": (
                "Yes. Patient reports passive suicidal ideation with occasional frequency. "
                "Intent: no intent to act at this time. "
                "Plan: no specific plan documented. "
                "Means available: not mentioned or unknown. "
                "Timeframe: current."
            ),
            "si_denial": "No. Patient acknowledges passive suicidal ideation.",
        },
        "homicidality": {
            "hi_present": "No homicidal ideation documented.",
            "hi_denial": "Yes. Patient explicitly denies homicidal ideation.",
        },
        "self_harm_history": {
            "attempts_present": "No history of suicide attempts or self-harm.",
            "attempts_denial": "Yes. Patient denies any lifetime history of suicide attempts or self-harm.",
        },
        "psychosis_aggression": {
            "command_hallucinations": "No command hallucinations. No perceptual disturbances documented.",
            "aggression_history": "No aggression or dangerous behavior reported.",
        },
        "self_care_judgment": {
            "self_care": "Yes. Patient can meet basic self-care needs.",
            "insight_judgment": (
                "Insight: intact; patient recognizes symptoms as grief-related. "
                "Judgment: intact; patient is making appropriate daily decisions. "
                "Impulse control: intact; no impulsive behaviors reported."
            ),
        },
    },
}

# ---------------------------------------------------------------------------
# Evaluator judgments per note
# Shape must match each evaluator's _Judgment schema:
#   {"result": ..., "reasoning": ..., "cited_evidence": [...], "confidence": ...}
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


def run_extraction_for_note(note_text: str, note_hash_val: str) -> dict:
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


def write_extraction_cache_files(answers_by_module: dict, note_hash_val: str, module_system_prompts: dict, module_questions_map: dict) -> None:
    for module_id, questions in answers_by_module.items():
        system = module_system_prompts.get(module_id, "")
        qs_map = {q.question_id: q.question for q in module_questions_map.get(module_id, [])}
        for question_id, answer_text in questions.items():
            q_text = qs_map.get(question_id, "")
            ph = prompt_hash(system, q_text)
            key = f"extraction/{module_id}/{note_hash_val}/{ph}/{question_id}"
            write_cache(key, answer_text)


def main() -> None:
    notes: list[tuple[str, str]] = []
    for note_name in ["roh_high_risk", "roh_low_risk", "roh_ambiguous"]:
        note_path = NOTES_DIR / f"{note_name}.txt"
        note_text = note_path.read_text()
        nh = note_hash(note_text)
        notes.append((note_name, note_text, nh))

    module_system_prompts = get_module_system_prompts()
    module_questions_map = get_module_questions()

    # Step 1: write extraction cache files
    print("\n--- Writing extraction cache files ---")
    for note_name, note_text, nh in notes:
        answers = EXTRACTION_ANSWERS[note_name]
        write_extraction_cache_files(answers, nh, module_system_prompts, module_questions_map)

    # Step 2: run extraction to get module outputs (uses cache files just written)
    print("\n--- Running extraction to compute evaluator data hashes ---")
    for note_name, note_text, nh in notes:
        print(f"\n  Note: {note_name} (hash: {nh})")
        module_outputs = run_extraction_for_note(note_text, nh)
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
