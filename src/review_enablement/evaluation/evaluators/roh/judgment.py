from review_enablement.evaluation.base import BaseLLMEvaluator, EvaluatorResult
from review_enablement.evaluation.registry import register_evaluator
from review_enablement.schemas.dimensions.roh import LocusROHReviewData, SelfCareJudgment

JUDGMENT_SYSTEM_PROMPT = """\
You are a clinical decision-support tool evaluating LOCUS Risk of Harm criterion ROH-7.

ROH-7 is MET when: judgment and impulse control are sufficient to maintain safety without
intensive external structure.

ROH-7 is NOT_MET when: judgment or impulse control are impaired to a degree that
requires intensive external structure to maintain safety.

Return INSUFFICIENT_INFO if the extracted data is insufficient to make a determination.

Respond ONLY with valid JSON matching the schema provided.
"""


@register_evaluator("ROH-7")
class ROHJudgmentImpulseControlEvaluator(BaseLLMEvaluator[LocusROHReviewData]):
    evaluator_id = "roh.judgment_impulse"
    version = 1
    input_type = LocusROHReviewData
    required_fields = ["self_care_judgment"]
    system_prompt = JUDGMENT_SYSTEM_PROMPT
    cache_key_prefix = "roh/judgment"

    def _subject(self, data: LocusROHReviewData) -> SelfCareJudgment:
        return data.self_care_judgment

    def evaluate(
        self, criterion_code: str, criterion_text: str, data: LocusROHReviewData
    ) -> EvaluatorResult:
        scj = data.self_care_judgment
        # Rule short-circuit for the unambiguous case — avoids LLM call.
        if scj.judgment == "severely_impaired" or scj.impulse_control == "severely_impaired":
            return EvaluatorResult(
                result="NOT_MET",
                reasoning="Documented severe impairment in judgment or impulse control.",
                confidence=1.0,
            )
        return super().evaluate(criterion_code, criterion_text, data)
