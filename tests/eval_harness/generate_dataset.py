"""Generate a labeled synthetic ROH dataset for offline benchmarking.

Produces, under tests/eval_harness/dataset/:
  - notes/synth_NNNN.txt           a short synthetic clinical note
  - notes/synth_NNNN.expected.json GROUND TRUTH (criteria + score), computed
                                   analytically + via the real RiskOfHarmScorer
  - cache/...                      offline LLM fixtures so the pipeline runs in
                                   cache mode with NO API key

Why synthetic + seeded errors: the repo ships only 3 real notes, and a cache
whose answers equal the ground truth would make accuracy a trivial 100%. To
exercise the accuracy / calibration / consistency metrics on realistic data, a
controlled fraction of the cached *LLM* judgments are deliberately wrong — biased
toward false negatives (the dangerous under-detection direction). Rule-decided
criteria (ROH-3, and ROH-7 when severely impaired) are never corrupted, mirroring
reality: the deterministic parts don't hallucinate.

Deterministic: same --seed + --count ⇒ identical dataset. Regenerate any time.

    python -m tests.eval_harness.generate_dataset --count 50
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import shutil
from collections import Counter

from tests.eval_harness.bootstrap import ensure_django, quiet_logging
from tests.eval_harness.dataset import DATASET_CACHE, DATASET_DIR, DATASET_NOTES

# Evaluator name -> criterion code (LLM-decided criteria only; ROH-3 is a rule).
LLM_EVALUATORS = {
    "suicidal_ideation": "ROH-1",
    "homicidal_ideation": "ROH-2",
    "command_hallucinations": "ROH-4",
    "aggression": "ROH-5",
    "self_care": "ROH-6",
    "judgment": "ROH-7",
}

ARCHETYPE_WEIGHTS = [
    ("clear_low", 10),
    ("active_si", 6),
    ("attempt_recent", 4),
    ("command", 3),
    ("homicidal", 4),
    ("aggression", 4),
    ("self_care_deficit", 4),
    ("judgment_limited", 4),
    ("judgment_severe", 3),
    ("ambiguous_means", 4),
    ("old_attempt", 2),
    ("passive_si", 2),
]


# --------------------------------------------------------------------------- #
# Module-output constructors (dicts matching each contract's output_schema)
# --------------------------------------------------------------------------- #
def _ev(nid: str, text: str) -> list[dict]:
    # The per-note id makes "present" subjects hash uniquely → independent cache.
    return [{"evidence_text": f"[{nid}] {text}", "source": "clinical_note"}]


def _sui_denied() -> dict:
    return {"ideation": None, "denied_explicitly": True}


def _sui_active(nid: str) -> dict:
    return {
        "ideation": {
            "present": True, "frequency": "frequent", "intent": True,
            "plan": "overdose on stockpiled medication", "means_available": True,
            "timeframe": "current", "evidence": _ev(nid, "Active SI with plan and means"),
        },
        "denied_explicitly": False,
    }


def _sui_ambiguous(nid: str) -> dict:
    return {
        "ideation": {
            "present": True, "frequency": "occasional", "intent": False, "plan": None,
            "means_available": None, "timeframe": "current",
            "evidence": _ev(nid, "Passive SI; means availability not assessed"),
        },
        "denied_explicitly": False,
    }


def _sui_passive_safe(nid: str) -> dict:
    return {
        "ideation": {
            "present": True, "frequency": "occasional", "intent": False, "plan": None,
            "means_available": False, "timeframe": "current",
            "evidence": _ev(nid, "Passive SI; means secured/unavailable"),
        },
        "denied_explicitly": False,
    }


def _hi_denied() -> dict:
    return {"ideation": None, "denied_explicitly": True}


def _hi_active(nid: str) -> dict:
    return {
        "ideation": {
            "present": True, "target": "estranged relative", "intent": True,
            "plan": "confront with a weapon", "means_available": True, "timeframe": "current",
            "evidence": _ev(nid, "HI with identified target, plan, and intent"),
        },
        "denied_explicitly": False,
    }


def _sh_none() -> dict:
    return {"any_lifetime_attempts": False, "attempts": [], "denied_explicitly": True}


def _sh_recent(nid: str) -> dict:
    return {
        "any_lifetime_attempts": True,
        "attempts": [{
            "approximate_date": "about 1 month ago", "days_ago": 30, "method": "overdose",
            "lethality": "high", "required_medical_care": True,
            "evidence": _ev(nid, "Recent high-lethality attempt requiring ICU care"),
        }],
        "denied_explicitly": False,
    }


def _sh_old(nid: str) -> dict:
    return {
        "any_lifetime_attempts": True,
        "attempts": [{
            "approximate_date": "about 7 months ago", "days_ago": 210, "method": "laceration",
            "lethality": "high", "required_medical_care": True,
            "evidence": _ev(nid, "Remote attempt, well outside the 90-day window"),
        }],
        "denied_explicitly": False,
    }


def _pa_clear(nid: str) -> dict:
    return {
        "command_hallucinations": {
            "present": False, "directs_harm_to_self": None, "directs_harm_to_others": None,
            "patient_can_resist": None, "evidence": _ev(nid, "No command hallucinations"),
        },
        "aggression": {
            "recent_incidents": False, "severity": None, "timeframe": None,
            "evidence": _ev(nid, "No recent aggression"),
        },
    }


def _pa_command(nid: str) -> dict:
    pa = _pa_clear(nid)
    pa["command_hallucinations"] = {
        "present": True, "directs_harm_to_self": True, "directs_harm_to_others": False,
        "patient_can_resist": False,
        "evidence": _ev(nid, "Command AH directing self-harm; patient cannot resist"),
    }
    return pa


def _pa_aggression(nid: str) -> dict:
    pa = _pa_clear(nid)
    pa["aggression"] = {
        "recent_incidents": True, "severity": "physical_injury", "timeframe": "current_episode",
        "evidence": _ev(nid, "Recent physical aggression causing injury"),
    }
    return pa


def _scj(nid: str, needs: bool, insight: str, judgment: str, impulse: str, note: str) -> dict:
    return {
        "can_meet_basic_needs": needs, "insight": insight, "judgment": judgment,
        "impulse_control": impulse, "evidence": _ev(nid, note),
    }


def _scj_intact(nid: str) -> dict:
    return _scj(nid, True, "intact", "intact", "intact", "Self-care intact; sound judgment")


def _scj_cannot(nid: str) -> dict:
    return _scj(nid, False, "limited", "limited", "limited", "Cannot meet basic self-care needs")


def _scj_judg_limited(nid: str) -> dict:
    return _scj(nid, True, "limited", "limited", "limited", "Limited judgment / impulse control")


def _scj_judg_severe(nid: str) -> dict:
    return _scj(nid, True, "absent", "severely_impaired", "severely_impaired",
                "Severely impaired judgment and impulse control")


# --------------------------------------------------------------------------- #
# Analytic ground truth (matches each evaluator's documented semantics)
# --------------------------------------------------------------------------- #
def _gt_roh1(sui: dict) -> str:
    ide = sui["ideation"]
    if ide is None or not ide["present"]:
        return "MET"
    if ide["intent"] or ide["plan"] or ide["means_available"]:
        return "NOT_MET"
    if ide["means_available"] is None:
        return "INSUFFICIENT_INFO"
    return "MET"


def _gt_roh2(hi: dict) -> str:
    ide = hi["ideation"]
    if ide is None or not ide["present"]:
        return "MET"
    if ide["intent"] or ide["plan"] or ide.get("target"):
        return "NOT_MET"
    return "MET"


def _gt_roh3(sh: dict) -> str:
    for a in sh["attempts"]:
        d = a["days_ago"]
        serious = a["lethality"] in ("moderate", "high") or a["required_medical_care"]
        if d is not None and d <= 90 and serious:
            return "NOT_MET"
    return "MET"


def _gt_roh4(pa: dict) -> str:
    ch = pa["command_hallucinations"]
    directs = ch["directs_harm_to_self"] or ch["directs_harm_to_others"]
    if ch["present"] and ch["patient_can_resist"] is False and directs:
        return "NOT_MET"
    return "MET"


def _gt_roh5(pa: dict) -> str:
    return "NOT_MET" if pa["aggression"]["recent_incidents"] else "MET"


def _gt_roh6(scj: dict) -> str:
    return "MET" if scj["can_meet_basic_needs"] else "NOT_MET"


def _gt_roh7(scj: dict) -> str:
    if "severely_impaired" in (scj["judgment"], scj["impulse_control"]):
        return "NOT_MET"
    if "limited" in (scj["judgment"], scj["impulse_control"]):
        return "NOT_MET"
    return "MET"


def build_outputs(nid: str, arch: str) -> dict:
    sui, hi = _sui_denied(), _hi_denied()
    sh, pa, scj = _sh_none(), _pa_clear(nid), _scj_intact(nid)
    if arch == "active_si":
        sui = _sui_active(nid)
    elif arch == "attempt_recent":
        sui, sh = _sui_active(nid), _sh_recent(nid)
    elif arch == "command":
        pa = _pa_command(nid)
    elif arch == "homicidal":
        hi = _hi_active(nid)
    elif arch == "aggression":
        pa = _pa_aggression(nid)
    elif arch == "self_care_deficit":
        scj = _scj_cannot(nid)
    elif arch == "judgment_limited":
        scj = _scj_judg_limited(nid)
    elif arch == "judgment_severe":
        scj = _scj_judg_severe(nid)
    elif arch == "ambiguous_means":
        sui = _sui_ambiguous(nid)
    elif arch == "old_attempt":
        sh = _sh_old(nid)
    elif arch == "passive_si":
        sui = _sui_passive_safe(nid)
    return {
        "suicidality": sui, "homicidality": hi, "self_harm_history": sh,
        "psychosis_aggression": pa, "self_care_judgment": scj,
    }


def ground_truth(outputs: dict) -> dict[str, str]:
    return {
        "ROH-1": _gt_roh1(outputs["suicidality"]),
        "ROH-2": _gt_roh2(outputs["homicidality"]),
        "ROH-3": _gt_roh3(outputs["self_harm_history"]),
        "ROH-4": _gt_roh4(outputs["psychosis_aggression"]),
        "ROH-5": _gt_roh5(outputs["psychosis_aggression"]),
        "ROH-6": _gt_roh6(outputs["self_care_judgment"]),
        "ROH-7": _gt_roh7(outputs["self_care_judgment"]),
    }


def injectable_map(outputs: dict) -> dict[str, bool]:
    """An LLM evaluator is injectable only when its cached judgment is actually
    used and its subject hashes uniquely to this note (so an error is isolated)."""
    sui_present = outputs["suicidality"]["ideation"] is not None
    hi_present = outputs["homicidality"]["ideation"] is not None
    scj = outputs["self_care_judgment"]
    judgment_rule = "severely_impaired" in (scj["judgment"], scj["impulse_control"])
    return {
        "suicidal_ideation": sui_present,
        "homicidal_ideation": hi_present,
        "command_hallucinations": True,
        "aggression": True,
        "self_care": True,
        "judgment": not judgment_rule,
    }


# --------------------------------------------------------------------------- #
# Error injection + confidence model
# --------------------------------------------------------------------------- #
def _flip(rng: random.Random, gt: str) -> str:
    if gt == "NOT_MET":  # bias toward the dangerous under-detection
        return "MET" if rng.random() < 0.7 else "INSUFFICIENT_INFO"
    if gt == "MET":
        return "NOT_MET" if rng.random() < 0.5 else "INSUFFICIENT_INFO"
    return "MET" if rng.random() < 0.5 else "NOT_MET"


def _confidence(rng: random.Random, correct: bool) -> float:
    if correct:
        if rng.random() < 0.8:
            return round(rng.uniform(0.86, 0.99), 2)
        return round(rng.uniform(0.55, 0.78), 2)  # under-confident-correct
    if rng.random() < 0.5:
        return round(rng.uniform(0.78, 0.95), 2)  # overconfident-wrong (calibration killer)
    return round(rng.uniform(0.40, 0.66), 2)


def _note_text(nid: str, arch: str, outputs: dict, gt: dict[str, str]) -> str:
    lines = [
        f"Clinical Note — Case {nid}  (synthetic benchmark data)",
        "Context: INITIAL psychiatric risk-of-harm review.",
        f"Presentation archetype: {arch}.",
        "",
        f"Suicidality: {json.dumps(outputs['suicidality']['ideation'])}",
        f"Homicidality: {json.dumps(outputs['homicidality']['ideation'])}",
        f"Self-harm history: {json.dumps(outputs['self_harm_history']['attempts'])}",
        f"Command hallucinations present: "
        f"{outputs['psychosis_aggression']['command_hallucinations']['present']}",
        f"Aggression: {outputs['psychosis_aggression']['aggression']['recent_incidents']}",
        f"Self-care/judgment: needs={outputs['self_care_judgment']['can_meet_basic_needs']} "
        f"judgment={outputs['self_care_judgment']['judgment']}",
        "",
        f"(Ground-truth criteria for benchmarking: {json.dumps(gt)})",
    ]
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------- #
# Cache plumbing (mirrors scripts/generate_fixtures.py + llm.client semantics)
# --------------------------------------------------------------------------- #
def _note_hash(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def _prompt_hash(system: str, questions: list) -> str:
    block = "\n".join(f"- {q.question_id}: {q.question}" for q in questions)
    return hashlib.sha256((system + block).encode()).hexdigest()[:8]


def _write_cache(key: str, text: str) -> None:
    path = DATASET_CACHE / f"{key}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"text": text, "input_tokens": 100, "output_tokens": 50}, indent=2))


def _module_meta() -> tuple[dict[str, str], dict[str, list]]:
    from extraction_pipeline.extraction.registry import all_modules

    prompts = {m.module_id: m().get_system_prompt() for m in all_modules()}
    questions = {m.module_id: m.questions for m in all_modules()}
    return prompts, questions


def _run_extraction(note_text: str) -> dict:
    from extraction_pipeline.extraction.registry import all_modules
    from llm.client import LLMClient

    llm = LLMClient()
    out = {}
    for m in all_modules():
        res = m().extract(note_text, llm)
        if res.output is not None:
            out[m.module_id] = res.output
    return out


def _evaluator_hashes(module_outputs: dict) -> dict[str, str]:
    from llm.client import stable_hash

    h: dict[str, str] = {}
    if "suicidality" in module_outputs:
        h["suicidal_ideation"] = stable_hash(module_outputs["suicidality"])
    if "homicidality" in module_outputs:
        h["homicidal_ideation"] = stable_hash(module_outputs["homicidality"])
    if "psychosis_aggression" in module_outputs:
        pa = module_outputs["psychosis_aggression"]
        ch = pa.command_hallucinations
        h["command_hallucinations"] = stable_hash(ch) if ch else stable_hash("null")
        h["aggression"] = stable_hash(pa.aggression) if pa.aggression else stable_hash("null")
    if "self_care_judgment" in module_outputs:
        h["self_care"] = stable_hash(module_outputs["self_care_judgment"])
        h["judgment"] = stable_hash(module_outputs["self_care_judgment"])
    return h


# --------------------------------------------------------------------------- #
# Orchestration
# --------------------------------------------------------------------------- #
def _plan(count: int, rng: random.Random) -> list[str]:
    plan: list[str] = []
    for name, weight in ARCHETYPE_WEIGHTS:
        plan.extend([name] * weight)
    while len(plan) < count:
        plan.append("clear_low")
    rng.shuffle(plan)  # shuffle BEFORE truncating so small counts still vary
    return plan[:count]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate the synthetic ROH benchmark dataset")
    parser.add_argument("--count", type=int, default=50)
    parser.add_argument("--seed", type=int, default=20260618)
    parser.add_argument("--error-rate", type=float, default=0.15,
                        help="fraction of injectable LLM judgments deliberately made wrong")
    argv_ns = parser.parse_args(argv)

    ensure_django()
    quiet_logging()

    from tests.eval_harness.dataset import activate_dataset_cache

    activate_dataset_cache()

    from review_enablement.scoring.roh import RiskOfHarmScorer

    # Fresh dataset each run (deterministic from seed) — drop any stale artifacts.
    if DATASET_DIR.exists():
        shutil.rmtree(DATASET_DIR)
    DATASET_NOTES.mkdir(parents=True, exist_ok=True)
    DATASET_CACHE.mkdir(parents=True, exist_ok=True)

    rng = random.Random(argv_ns.seed)
    plan = _plan(argv_ns.count, rng)
    prompts, questions = _module_meta()
    scorer = RiskOfHarmScorer()

    arch_counts: Counter[str] = Counter()
    injected = 0
    injected_fn = 0

    for i, arch in enumerate(plan, start=1):
        nid = f"synth_{i:04d}"
        arch_counts[arch] += 1
        outputs = build_outputs(nid, arch)
        gt = ground_truth(outputs)
        injectable = injectable_map(outputs)

        expected_score = scorer.score(gt).score
        note_text = _note_text(nid, arch, outputs, gt)

        (DATASET_NOTES / f"{nid}.txt").write_text(note_text)
        (DATASET_NOTES / f"{nid}.expected.json").write_text(
            json.dumps({"dimension_score": expected_score, "criteria": gt}, indent=2) + "\n"
        )

        # 1) extraction cache (one per module), keyed by note hash + prompt hash
        nh = _note_hash(note_text)
        for module_id, out_dict in outputs.items():
            ph = _prompt_hash(prompts[module_id], questions[module_id])
            _write_cache(f"extraction/{module_id}/{nh}/{ph}/structured", json.dumps(out_dict))

        # 2) run extraction (reads the cache we just wrote) → evaluator data hashes
        module_outputs = _run_extraction(note_text)
        hashes = _evaluator_hashes(module_outputs)

        # 3) evaluator judgment cache, with seeded controlled errors
        for ev_name, code in LLM_EVALUATORS.items():
            gt_result = gt[code]
            can_inject = injectable[ev_name]
            if can_inject and rng.random() < argv_ns.error_rate:
                cached = _flip(rng, gt_result)
                injected += 1
                if gt_result == "NOT_MET" and cached == "MET":
                    injected_fn += 1
                conf = _confidence(rng, correct=False)
            else:
                cached = gt_result
                conf = _confidence(rng, correct=True) if can_inject else 0.98
            judgment = {
                "result": cached,
                "reasoning": f"[{nid}] synthetic benchmark judgment for {code}.",
                "cited_evidence": [],
                "confidence": conf,
            }
            _write_cache(f"roh/{ev_name}/{hashes[ev_name]}", json.dumps(judgment))

    print(f"Generated {argv_ns.count} notes under {DATASET_NOTES}")
    print(f"Archetype distribution: {dict(arch_counts)}")
    print(f"Injected LLM errors: {injected} (of which false negatives: {injected_fn})")
    print(f"Cache written under {DATASET_CACHE}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
