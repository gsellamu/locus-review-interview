from extraction_pipeline.contracts.roh.homicidality import HomicidalIdeation, HomicidalityOutput
from extraction_pipeline.extraction.base import BaseExtractionModule
from extraction_pipeline.extraction.registry import register_module
from extraction_pipeline.extraction.schemas import (
    ExtractionEvidence,
    QuestionDefinition,
    QuestionExtractionResult,
)

HOMICIDALITY_SYSTEM_PROMPT = (
    "You are a clinical information extractor specializing in LOCUS Risk of Harm assessment. "
    "Extract homicidality information from the clinical note. "
    "Identify any current homicidal ideation, intended target, intent to act, plan, "
    "and whether means are available. Return concise factual statements based only on "
    "what is documented. Do not infer beyond the note."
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
            required=False,
        ),
    ]

    def get_system_prompt(self) -> str:
        return HOMICIDALITY_SYSTEM_PROMPT

    def post_process(
        self, question_results: list[QuestionExtractionResult]
    ) -> HomicidalityOutput | None:
        answers = {r.question_id: r.answer for r in question_results if r.answer}

        hi_answer = answers.get("hi_present", "").lower()
        denial_answer = answers.get("hi_denial", "").lower()

        denied_explicitly = any(
            phrase in denial_answer for phrase in ["yes", "denies", "denied", "no hi"]
        )

        hi_present = any(
            phrase in hi_answer
            for phrase in ["yes", "present", "reports", "endorses", "ideation", "wants to harm"]
        ) and not any(
            phrase in hi_answer for phrase in ["no ", "none", "denies", "absent", "not present"]
        )

        if not hi_present:
            return HomicidalityOutput(ideation=None, denied_explicitly=denied_explicitly)

        intent: bool | None = None
        if "intent" in hi_answer:
            if any(w in hi_answer for w in ["has intent", "with intent", "intent present"]):
                intent = True
            elif any(w in hi_answer for w in ["no intent", "without intent"]):
                intent = False

        means: bool | None = None
        if "means" in hi_answer:
            if any(w in hi_answer for w in ["means available", "has means", "access to"]):
                means = True
            elif any(w in hi_answer for w in ["no means", "means not available"]):
                means = False

        target: str | None = None
        if "target" in hi_answer and "no target" not in hi_answer:
            target = "Target identified (see note)"

        evidence = []
        for r in question_results:
            if r.question_id == "hi_present" and r.answer:
                evidence.append(
                    ExtractionEvidence(evidence_text=r.answer[:200], source="clinical_note")
                )

        ideation = HomicidalIdeation(
            present=True,
            target=target,
            intent=intent,
            means_available=means,
            evidence=evidence,
        )
        return HomicidalityOutput(ideation=ideation, denied_explicitly=False)
