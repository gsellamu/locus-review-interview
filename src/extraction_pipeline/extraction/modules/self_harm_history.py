from __future__ import annotations

from extraction_pipeline.contracts.roh.self_harm_history import SelfHarmHistoryOutput
from extraction_pipeline.extraction.base import BaseExtractionModule
from extraction_pipeline.extraction.registry import register_module
from extraction_pipeline.extraction.schemas import QuestionDefinition

SELF_HARM_HISTORY_SYSTEM_PROMPT = (
    "You are a clinical information extractor specializing in LOCUS Risk of Harm assessment. "
    "Extract self-harm and suicide attempt history from the clinical note. "
    "For each documented attempt, identify: approximate date or days ago if mentioned, "
    "method, lethality (low/moderate/high), and whether medical care was required. "
    "Only report what is explicitly documented. Do not infer. "
    "Respond ONLY with valid JSON matching the schema provided."
)


@register_module
class SelfHarmHistoryModule(BaseExtractionModule[SelfHarmHistoryOutput]):
    module_id = "self_harm_history"
    module_name = "Self-Harm and Attempt History"
    questions = [
        QuestionDefinition(
            question_id="attempts_present",
            question=(
                "Does the note document any lifetime history of suicide attempts or serious "
                "self-harm? Answer yes or no. If yes, list each attempt with: "
                "approximate date or days ago (if stated), method, lethality (low/moderate/high "
                "if determinable), and whether medical care was required."
            ),
        ),
        QuestionDefinition(
            question_id="attempts_denial",
            question=(
                "Does the note explicitly state the patient denies any history of "
                "suicide attempts or self-harm?"
            ),
        ),
    ]

    def get_system_prompt(self) -> str:
        return SELF_HARM_HISTORY_SYSTEM_PROMPT
