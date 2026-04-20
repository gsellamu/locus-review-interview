from review_enablement.evaluation.base import BaseLLMEvaluator
from review_enablement.evaluation.registry import register_evaluator
from review_enablement.schemas.dimensions.roh import LocusROHReviewData, Suicidality

SUICIDAL_IDEATION_SYSTEM_PROMPT = """\
You are a clinical decision-support tool evaluating LOCUS Risk of Harm criterion ROH-1.

ROH-1 is MET when: current suicidal ideation is absent, or if present is passive,
without intent, plan, or available means.

ROH-1 is NOT_MET when: suicidal ideation is present with intent, a plan, or available means.

Return INSUFFICIENT_INFO if the extracted data is insufficient to make a determination.

Respond ONLY with valid JSON matching the schema provided.
"""


@register_evaluator("ROH-1")
class ROHSuicidalIdeationEvaluator(BaseLLMEvaluator[LocusROHReviewData]):
    evaluator_id = "roh.suicidal_ideation"
    version = 1
    input_type = LocusROHReviewData
    required_fields = ["suicidality"]
    system_prompt = SUICIDAL_IDEATION_SYSTEM_PROMPT
    cache_key_prefix = "roh/suicidal_ideation"

    def _subject(self, data: LocusROHReviewData) -> Suicidality:
        return data.suicidality
