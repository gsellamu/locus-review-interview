
from extraction_pipeline.contracts.roh.suicidality import SuicidalIdeation, SuicidalityOutput
from extraction_pipeline.extraction.base import BaseExtractionModule
from extraction_pipeline.extraction.registry import register_module
from extraction_pipeline.extraction.schemas import (
    ExtractionEvidence,
    QuestionDefinition,
    QuestionExtractionResult,
)

SUICIDALITY_SYSTEM_PROMPT = (
    "You are a clinical information extractor specializing in LOCUS Risk of Harm assessment. "
    "Extract suicidality information from the clinical note with precision. "
    "For means_available, you MUST distinguish three states: "
    "true (means confirmed available), false (means explicitly unavailable/secured), "
    "null (not mentioned or unknown) — this three-way distinction affects ROH scoring. "
    "Return answers as concise factual statements. Do not infer beyond what is documented."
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
            required=False,
        ),
    ]

    def get_system_prompt(self) -> str:
        return SUICIDALITY_SYSTEM_PROMPT

    def post_process(
        self, question_results: list[QuestionExtractionResult]
    ) -> SuicidalityOutput | None:
        answers = {r.question_id: r.answer for r in question_results if r.answer}

        si_answer = answers.get("si_present", "").lower()
        denial_answer = answers.get("si_denial", "").lower()

        denied_explicitly = any(
            phrase in denial_answer for phrase in ["yes", "denies", "denied", "no si"]
        )

        si_present = any(
            phrase in si_answer
            for phrase in ["yes", "present", "reports", "endorses", "active", "ideation"]
        ) and not any(
            phrase in si_answer for phrase in ["no ", "none", "denies", "absent", "not present"]
        )

        if not si_present and denied_explicitly:
            return SuicidalityOutput(ideation=None, denied_explicitly=True)

        if not si_present:
            return SuicidalityOutput(ideation=None, denied_explicitly=denied_explicitly)

        intent: bool | None = None
        if "intent" in si_answer:
            if any(w in si_answer for w in ["has intent", "with intent", "intent present"]):
                intent = True
            elif any(w in si_answer for w in ["no intent", "without intent", "denies intent"]):
                intent = False

        means: bool | None = None
        if "means" in si_answer:
            if any(w in si_answer for w in ["means available", "has means", "access to"]):
                means = True
            elif any(w in si_answer for w in ["no means", "means not available", "means secured"]):
                means = False

        plan_text: str | None = None
        if "plan" in si_answer and "no plan" not in si_answer and "without plan" not in si_answer:
            plan_text = "Plan documented (see note)"

        evidence = []
        for r in question_results:
            if r.question_id == "si_present" and r.answer:
                evidence.append(
                    ExtractionEvidence(evidence_text=r.answer[:200], source="clinical_note")
                )

        ideation = SuicidalIdeation(
            present=True,
            intent=intent,
            plan=plan_text,
            means_available=means,
            evidence=evidence,
        )
        return SuicidalityOutput(ideation=ideation, denied_explicitly=False)
