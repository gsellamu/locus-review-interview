from extraction_pipeline.contracts.roh.psychosis_aggression import (
    AggressionHistory,
    CommandHallucinations,
    PsychosisAggressionOutput,
)
from extraction_pipeline.extraction.base import BaseExtractionModule
from extraction_pipeline.extraction.registry import register_module
from extraction_pipeline.extraction.schemas import (
    ExtractionEvidence,
    QuestionDefinition,
    QuestionExtractionResult,
)

PSYCHOSIS_AGGRESSION_SYSTEM_PROMPT = (
    "You are a clinical information extractor specializing in LOCUS Risk of Harm assessment. "
    "Extract psychosis and aggression information from the clinical note. "
    "For command hallucinations: document whether present, whether they direct harm to self "
    "or others, and whether the patient can resist them. "
    "For aggression: document recent incidents, severity, and timeframe. "
    "Only report what is explicitly documented."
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

    def post_process(
        self, question_results: list[QuestionExtractionResult]
    ) -> PsychosisAggressionOutput | None:
        answers = {r.question_id: r.answer for r in question_results if r.answer}

        ch_answer = answers.get("command_hallucinations", "").lower()
        agg_answer = answers.get("aggression_history", "").lower()

        command_hallucinations: CommandHallucinations = CommandHallucinations(present=False)
        ch_present = any(
            phrase in ch_answer for phrase in ["yes", "command", "voices telling", "hallucination"]
        ) and not any(phrase in ch_answer for phrase in ["no ", "none", "denies", "absent"])

        if ch_present:
            directs_self: bool | None = None
            if "self" in ch_answer or "harm himself" in ch_answer or "harm herself" in ch_answer:
                directs_self = True
            elif "not direct" in ch_answer or "no direction" in ch_answer:
                directs_self = False

            directs_others: bool | None = None
            if "others" in ch_answer or "harm someone" in ch_answer:
                directs_others = True

            can_resist: bool | None = None
            if "can resist" in ch_answer or "able to resist" in ch_answer:
                can_resist = True
            elif "cannot resist" in ch_answer or "unable to resist" in ch_answer:
                can_resist = False

            evidence = []
            for r in question_results:
                if r.question_id == "command_hallucinations" and r.answer:
                    evidence.append(
                        ExtractionEvidence(evidence_text=r.answer[:200], source="clinical_note")
                    )
            command_hallucinations = CommandHallucinations(
                present=True,
                directs_harm_to_self=directs_self,
                directs_harm_to_others=directs_others,
                patient_can_resist=can_resist,
                evidence=evidence,
            )

        aggression: AggressionHistory = AggressionHistory(recent_incidents=False)
        agg_present = any(
            phrase in agg_answer
            for phrase in ["yes", "aggression", "assault", "violent", "threatening", "hit"]
        ) and not any(phrase in agg_answer for phrase in ["no ", "none", "denies", "absent"])

        if agg_present:
            from typing import Literal

            severity: Literal["verbal", "physical_no_injury", "physical_injury"] | None = None
            if "physical_injury" in agg_answer or "injury" in agg_answer:
                severity = "physical_injury"
            elif "physical" in agg_answer:
                severity = "physical_no_injury"
            elif "verbal" in agg_answer or "threatening" in agg_answer:
                severity = "verbal"

            timeframe: Literal["current_episode", "past_year", "remote"] | None = None
            if "current" in agg_answer:
                timeframe = "current_episode"
            elif "past year" in agg_answer or "recent" in agg_answer:
                timeframe = "past_year"
            elif "remote" in agg_answer or "history" in agg_answer:
                timeframe = "remote"

            evidence = []
            for r in question_results:
                if r.question_id == "aggression_history" and r.answer:
                    evidence.append(
                        ExtractionEvidence(evidence_text=r.answer[:200], source="clinical_note")
                    )
            aggression = AggressionHistory(
                recent_incidents=True,
                severity=severity,
                timeframe=timeframe,
                evidence=evidence,
            )

        return PsychosisAggressionOutput(
            command_hallucinations=command_hallucinations,
            aggression=aggression,
        )
