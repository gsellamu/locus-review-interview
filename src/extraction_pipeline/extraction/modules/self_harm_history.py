from extraction_pipeline.contracts.roh.self_harm_history import PastAttempt, SelfHarmHistoryOutput
from extraction_pipeline.extraction.base import BaseExtractionModule
from extraction_pipeline.extraction.registry import register_module
from extraction_pipeline.extraction.schemas import (
    ExtractionEvidence,
    QuestionDefinition,
    QuestionExtractionResult,
)

SELF_HARM_HISTORY_SYSTEM_PROMPT = (
    "You are a clinical information extractor specializing in LOCUS Risk of Harm assessment. "
    "Extract self-harm and suicide attempt history from the clinical note. "
    "For each documented attempt, identify: approximate date or days ago if mentioned, "
    "method, lethality (low/moderate/high), and whether medical care was required. "
    "Only report what is explicitly documented. Do not infer."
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
            required=False,
        ),
    ]

    def get_system_prompt(self) -> str:
        return SELF_HARM_HISTORY_SYSTEM_PROMPT

    def post_process(
        self, question_results: list[QuestionExtractionResult]
    ) -> SelfHarmHistoryOutput | None:
        answers = {r.question_id: r.answer for r in question_results if r.answer}

        attempts_answer = answers.get("attempts_present", "").lower()
        denial_answer = answers.get("attempts_denial", "").lower()

        denied_explicitly = any(
            phrase in denial_answer for phrase in ["yes", "denies", "denied", "no history"]
        )

        # Denial takes precedence — if patient explicitly denies, trust that over keyword scan
        if denied_explicitly:
            return SelfHarmHistoryOutput(
                any_lifetime_attempts=False,
                denied_explicitly=True,
            )

        any_attempts = any(
            phrase in attempts_answer
            for phrase in ["yes", "attempt", "overdose", "cutting", "self-harm", "self harm"]
        ) and not any(phrase in attempts_answer for phrase in ["no attempt", "denies", "none"])

        if not any_attempts:
            return SelfHarmHistoryOutput(
                any_lifetime_attempts=None,
                denied_explicitly=False,
            )

        evidence = []
        for r in question_results:
            if r.question_id == "attempts_present" and r.answer:
                evidence.append(
                    ExtractionEvidence(evidence_text=r.answer[:200], source="clinical_note")
                )

        attempt = PastAttempt(evidence=evidence)
        return SelfHarmHistoryOutput(
            any_lifetime_attempts=True,
            attempts=[attempt],
            denied_explicitly=False,
        )
