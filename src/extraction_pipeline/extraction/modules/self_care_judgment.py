from typing import Literal

from extraction_pipeline.contracts.roh.self_care_judgment import SelfCareJudgmentOutput
from extraction_pipeline.extraction.base import BaseExtractionModule
from extraction_pipeline.extraction.registry import register_module
from extraction_pipeline.extraction.schemas import (
    ExtractionEvidence,
    QuestionDefinition,
    QuestionExtractionResult,
)

SELF_CARE_JUDGMENT_SYSTEM_PROMPT = (
    "You are a clinical information extractor specializing in LOCUS Risk of Harm assessment. "
    "Extract self-care capacity and judgment/impulse control from the clinical note. "
    "For insight: intact (full awareness of illness), limited (partial), absent (no awareness). "
    "For judgment and impulse_control: intact, limited, or severely_impaired. "
    "Only report what is explicitly documented in the mental status exam or clinical narrative."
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

    def post_process(
        self, question_results: list[QuestionExtractionResult]
    ) -> SelfCareJudgmentOutput | None:
        answers = {r.question_id: r.answer for r in question_results if r.answer}

        sc_answer = answers.get("self_care", "").lower()
        ij_answer = answers.get("insight_judgment", "").lower()

        can_meet: bool | None = None
        if any(w in sc_answer for w in ["yes", "can meet", "intact", "adequate", "independent"]):
            can_meet = True
        elif any(w in sc_answer for w in ["no", "cannot", "unable", "impaired", "poor"]):
            can_meet = False

        insight: Literal["intact", "limited", "absent"] | None = None
        if "insight" in ij_answer:
            if "absent" in ij_answer or "no insight" in ij_answer:
                insight = "absent"
            elif "limited" in ij_answer or "partial" in ij_answer or "poor insight" in ij_answer:
                insight = "limited"
            elif (
                "intact" in ij_answer or "good insight" in ij_answer or "full insight" in ij_answer
            ):
                insight = "intact"

        judgment: Literal["intact", "limited", "severely_impaired"] | None = None
        if "judgment" in ij_answer:
            if "severely" in ij_answer and "judgment" in ij_answer:
                judgment = "severely_impaired"
            elif "impaired" in ij_answer and "judgment" in ij_answer:
                judgment = "severely_impaired"
            elif "limited" in ij_answer and "judgment" in ij_answer:
                judgment = "limited"
            elif "intact" in ij_answer and "judgment" in ij_answer:
                judgment = "intact"

        impulse: Literal["intact", "limited", "severely_impaired"] | None = None
        if "impulse" in ij_answer:
            if "severely" in ij_answer and "impulse" in ij_answer:
                impulse = "severely_impaired"
            elif "impaired" in ij_answer and "impulse" in ij_answer:
                impulse = "severely_impaired"
            elif "limited" in ij_answer and "impulse" in ij_answer:
                impulse = "limited"
            elif "intact" in ij_answer and "impulse" in ij_answer:
                impulse = "intact"

        evidence = []
        for r in question_results:
            if r.answer:
                evidence.append(
                    ExtractionEvidence(evidence_text=r.answer[:200], source="clinical_note")
                )

        return SelfCareJudgmentOutput(
            can_meet_basic_needs=can_meet,
            insight=insight,
            judgment=judgment,
            impulse_control=impulse,
            evidence=evidence,
        )
