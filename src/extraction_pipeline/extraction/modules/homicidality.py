from __future__ import annotations

from extraction_pipeline.contracts.roh.homicidality import HomicidalityOutput
from extraction_pipeline.extraction.base import BaseExtractionModule
from extraction_pipeline.extraction.registry import register_module
from extraction_pipeline.extraction.schemas import QuestionDefinition

HOMICIDALITY_SYSTEM_PROMPT = (
    "You are a clinical information extractor specializing in LOCUS Risk of Harm assessment. "
    "Extract homicidality information from the clinical note. "
    "Identify any current homicidal ideation, intended target, intent to act, plan, "
    "and whether means are available. "
    "Only report what is explicitly documented. Do not infer beyond the note. "
    "Respond ONLY with valid JSON matching the schema provided."
)


@register_module
class HomicidalityModule(BaseExtractionModule[HomicidalityOutput]):
    module_id = "homicidality"
    module_name = "Current Homicidality"
    questions = [
        QuestionDefinition(
            question_id="hi_present",
            question=(
                "Does the note document current homicidal ideation? "
                "If so, describe: intended target (if named), intent to act (yes/no/unknown), "
                "plan details if any, whether means are available (yes/no/unknown), "
                "and timeframe (current/recent/past)."
            ),
        ),
        QuestionDefinition(
            question_id="hi_denial",
            question="Does the note explicitly state the patient denies homicidal ideation?",
        ),
    ]

    def get_system_prompt(self) -> str:
        return HOMICIDALITY_SYSTEM_PROMPT
