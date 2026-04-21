from __future__ import annotations

from extraction_pipeline.contracts.roh.psychosis_aggression import (
    PsychosisAggressionOutput,
)
from extraction_pipeline.extraction.base import BaseExtractionModule
from extraction_pipeline.extraction.registry import register_module
from extraction_pipeline.extraction.schemas import QuestionDefinition

PSYCHOSIS_AGGRESSION_SYSTEM_PROMPT = (
    "You are a clinical information extractor specializing in LOCUS Risk of Harm assessment. "
    "Extract psychosis and aggression information from the clinical note. "
    "For command hallucinations: document whether present, whether they direct harm to self "
    "or others, and whether the patient can resist them. "
    "For aggression: document recent incidents, severity (verbal/physical_no_injury/"
    "physical_injury), and timeframe (current_episode/past_year/remote). "
    "Only report what is explicitly documented. "
    "Respond ONLY with valid JSON matching the schema provided."
)


@register_module
class PsychosisAggressionModule(BaseExtractionModule[PsychosisAggressionOutput]):
    module_id = "psychosis_aggression"
    module_name = "Psychosis and Aggression"
    questions = [
        QuestionDefinition(
            question_id="command_hallucinations",
            question=(
                "Does the note document command hallucinations? If yes, describe: "
                "do they direct harm to self, do they direct harm to others, "
                "and can the patient resist them (yes/no/unknown)?"
            ),
        ),
        QuestionDefinition(
            question_id="aggression_history",
            question=(
                "Does the note document recent aggression or dangerous behavior? "
                "If yes, describe severity (verbal/physical_no_injury/physical_injury) "
                "and timeframe (current_episode/past_year/remote)."
            ),
        ),
    ]

    def get_system_prompt(self) -> str:
        return PSYCHOSIS_AGGRESSION_SYSTEM_PROMPT
