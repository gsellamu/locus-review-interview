from __future__ import annotations

from extraction_pipeline.contracts.roh.self_care_judgment import SelfCareJudgmentOutput
from extraction_pipeline.extraction.base import BaseExtractionModule
from extraction_pipeline.extraction.registry import register_module
from extraction_pipeline.extraction.schemas import QuestionDefinition

SELF_CARE_JUDGMENT_SYSTEM_PROMPT = (
    "You are a clinical information extractor specializing in LOCUS Risk of Harm assessment. "
    "Extract self-care capacity and judgment/impulse control from the clinical note. "
    "For insight: intact (full awareness of illness), limited (partial), absent (no awareness). "
    "For judgment and impulse_control: intact, limited, or severely_impaired. "
    "Only report what is explicitly documented in the mental status exam or clinical narrative. "
    "Respond ONLY with valid JSON matching the schema provided."
)


@register_module
class SelfCareJudgmentModule(BaseExtractionModule[SelfCareJudgmentOutput]):
    module_id = "self_care_judgment"
    module_name = "Self-Care Capacity and Judgment"
    questions = [
        QuestionDefinition(
            question_id="self_care",
            question=(
                "Can the patient meet their own basic self-care needs (hygiene, nutrition, "
                "safety)? Answer yes, no, or unknown based on the note."
            ),
        ),
        QuestionDefinition(
            question_id="insight_judgment",
            question=(
                "Describe the patient's insight (intact/limited/absent), judgment "
                "(intact/limited/severely_impaired), and impulse control "
                "(intact/limited/severely_impaired) based on the mental status exam "
                "or clinical documentation."
            ),
        ),
    ]

    def get_system_prompt(self) -> str:
        return SELF_CARE_JUDGMENT_SYSTEM_PROMPT
