from __future__ import annotations

from extraction_pipeline.contracts.roh.suicidality import SuicidalityOutput
from extraction_pipeline.extraction.base import BaseExtractionModule
from extraction_pipeline.extraction.registry import register_module
from extraction_pipeline.extraction.schemas import QuestionDefinition

SUICIDALITY_SYSTEM_PROMPT = (
    "You are a clinical information extractor specializing in LOCUS Risk of Harm assessment. "
    "Extract suicidality information from the clinical note with precision. "
    "For means_available, you MUST distinguish three states: "
    "true (means confirmed available), false (means explicitly unavailable/secured), "
    "null (not mentioned or unknown) — this three-way distinction affects ROH scoring. "
    "Only report what is explicitly documented. Do not infer beyond the note. "
    "Respond ONLY with valid JSON matching the schema provided."
)


@register_module
class SuicidalityModule(BaseExtractionModule[SuicidalityOutput]):
    module_id = "suicidality"
    module_name = "Current Suicidality"
    questions = [
        QuestionDefinition(
            question_id="si_present",
            question=(
                "Does the note document current suicidal ideation? "
                "If so, describe frequency (none/occasional/frequent/constant), "
                "intent to act (yes/no/unknown), plan details if any, "
                "whether means are available (yes/no/unknown), "
                "and timeframe (current/recent/past)."
            ),
        ),
        QuestionDefinition(
            question_id="si_denial",
            question="Does the note explicitly state the patient denies suicidal ideation?",
        ),
    ]

    def get_system_prompt(self) -> str:
        return SUICIDALITY_SYSTEM_PROMPT
