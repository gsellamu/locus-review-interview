from review_enablement.evaluation.base import BaseLLMEvaluator
from review_enablement.evaluation.registry import register_evaluator
from review_enablement.schemas.dimensions.roh import LocusROHReviewData, SelfCareJudgment

SELF_CARE_SYSTEM_PROMPT = """\
You are a clinical decision-support tool evaluating LOCUS Risk of Harm criterion ROH-6.

ROH-6 is MET when: the patient can meet basic self-care needs including safety, nutrition,
and medication management.

ROH-6 is NOT_MET when: the patient cannot meet basic self-care needs independently.

Return INSUFFICIENT_INFO if the extracted data is insufficient to make a determination.

Respond ONLY with valid JSON matching the schema provided.
"""


@register_evaluator("ROH-6")
class ROHSelfCareCapacityEvaluator(BaseLLMEvaluator[LocusROHReviewData]):
    evaluator_id = "roh.self_care_capacity"
    version = 1
    input_type = LocusROHReviewData
    required_fields = ["self_care_judgment"]
    system_prompt = SELF_CARE_SYSTEM_PROMPT
    cache_key_prefix = "roh/self_care"

    def _subject(self, data: LocusROHReviewData) -> SelfCareJudgment:
        return data.self_care_judgment
