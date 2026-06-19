"""Top clinical ROH standards/evidence — guidance artifact.

The spec asks the LLM to produce the top practical Risk-of-Harm standards and
evidence used by leading mental-health hospitals and practitioners, to be used as
add-on guidance.

IMPORTANT — clinical safety: generated content is **LLM-suggested and MUST be
verified by a licensed clinician** before any real use. We do not assert that
named hospitals endorse specific claims. The offline placeholder references only
*real, widely recognized* instruments (verify against current editions); the live
generator's output is explicitly flagged `verification_required: true`.

    LLM_MODE=live LLM_PROVIDER=gemini python -m tests.eval_harness.clinical_standards
    python -m tests.eval_harness.clinical_standards            # offline placeholder
"""

from __future__ import annotations

import json
import os
from pathlib import Path

from pydantic import BaseModel

from tests.eval_harness.bootstrap import ensure_django

ARTIFACT_NAME = "clinical_standards.json"

# Real, widely-used MH risk-assessment standards. Pointers, not verbatim claims.
_PLACEHOLDER = {
    "verification_required": True,
    "source": "curated placeholder (NOT LLM-generated, NOT clinician-verified)",
    "disclaimer": (
        "Decision-support reference only. Verify against current official editions "
        "and local policy. Not a substitute for clinical judgment."
    ),
    "standards": [
        {
            "name": "LOCUS — Level of Care Utilization System",
            "summary": "Dimensional level-of-care assessment; Risk of Harm is dimension 1.",
            "evidence_basis": "AACP/Deerfield LOCUS; basis for this codebase's ROH scoring.",
            "typical_source": "American Association of Community Psychiatrists",
        },
        {
            "name": "Columbia-Suicide Severity Rating Scale (C-SSRS)",
            "summary": "Structured ideation/behavior severity scale for suicide risk.",
            "evidence_basis": "Widely validated; used across hospital systems and the FDA.",
            "typical_source": "Columbia University / The Columbia Lighthouse Project",
        },
        {
            "name": "SAFE-T (Suicide Assessment Five-step Evaluation and Triage)",
            "summary": "Five-step risk assessment + triage framework.",
            "evidence_basis": "SAMHSA-disseminated; pairs commonly with C-SSRS.",
            "typical_source": "SAMHSA",
        },
        {
            "name": "Joint Commission NPSG.15.01.01",
            "summary": "National Patient Safety Goal for suicide-risk reduction.",
            "evidence_basis": "Accreditation requirement for behavioral-health settings.",
            "typical_source": "The Joint Commission",
        },
        {
            "name": "VA/DoD Clinical Practice Guideline (suicide risk)",
            "summary": "Evidence-graded assessment/management recommendations.",
            "evidence_basis": "Systematic-review-based national CPG.",
            "typical_source": "U.S. Department of Veterans Affairs / Department of Defense",
        },
    ],
}


class _Standard(BaseModel):
    name: str
    summary: str
    evidence_basis: str
    typical_source: str


class _Standards(BaseModel):
    standards: list[_Standard]


_SYSTEM = (
    "You are a clinical informatics assistant. List the THREE most practically "
    "important, evidence-based standards for assessing psychiatric Risk of Harm "
    "as used by leading mental-health hospitals and practitioners. For each give a "
    "name, a one-line summary, the evidence basis, and a typical source "
    "organization. Be factual and conservative; do not invent citations or "
    "attribute specific claims to specific named hospitals. Respond ONLY with JSON "
    "matching the provided schema."
)


def generate_live() -> dict:
    """Call the LLM for top-3 standards (live/record mode). Flagged unverified."""
    from llm.client import LLMClient
    from llm.schemas import LLMCall

    user = (
        "Return the top 3 ROH assessment standards as JSON. Schema:\n"
        + json.dumps(_Standards.model_json_schema(), indent=2)
    )
    req = LLMCall(
        system=_SYSTEM, user=user, response_format="json",
        cache_key="clinical_standards/top3",
    )
    parsed = LLMClient().call_json(req, _Standards)
    return {
        "verification_required": True,
        "source": "LLM-generated (UNVERIFIED — requires clinician sign-off)",
        "disclaimer": _PLACEHOLDER["disclaimer"],
        "standards": [s.model_dump() for s in parsed.standards],
    }


def write_clinical_standards(out_dir: Path) -> Path:
    ensure_django()
    out_dir.mkdir(parents=True, exist_ok=True)
    mode = os.environ.get("LLM_MODE", "cache")
    try:
        artifact = generate_live() if mode in ("live", "record") else dict(_PLACEHOLDER)
    except Exception as exc:  # network/key/parse failure → fall back, never crash
        artifact = dict(_PLACEHOLDER)
        artifact["generation_error"] = str(exc)
    path = out_dir / ARTIFACT_NAME
    path.write_text(json.dumps(artifact, indent=2) + "\n")
    return path


def load_clinical_standards(out_dir: Path) -> dict | None:
    path = out_dir / ARTIFACT_NAME
    return json.loads(path.read_text()) if path.exists() else None


def main(argv: list[str] | None = None) -> int:
    from tests.eval_harness.dataset import DATASET_DIR

    path = write_clinical_standards(DATASET_DIR)
    artifact = json.loads(path.read_text())
    print(f"Clinical standards ({artifact['source']}):")
    for s in artifact["standards"]:
        print(f"  - {s['name']}: {s['summary']}")
    print(f"  verification_required={artifact['verification_required']}")
    print(f"  -> {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
